"""Train A, B or C on identical examples with an epoch-level resume checkpoint."""

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from vqa.experiments import BatchData, VARIANTS, load_checkpoint, predict_batches, run_identity, save_checkpoint
from vqa.files import log, parser, prepared_path, read_json, write_json
from vqa.model import (
    TextTower, autocast, device_for_run, load_clip, new_head, parameter_count, peak_memory, runtime_details,
)


def train_epoch(data, head, text, optimizer, scaler, config, epoch, variant):
    settings = config["train"]
    seed = settings["seed"] + epoch
    torch.manual_seed(seed)
    head.train()
    if text is not None:
        text.eval()
        text.last_block.train()
    order = np.random.default_rng(seed).permutation(len(data))
    samples = torch.as_tensor(order, device=data.device)
    effective = settings["batch_size"]
    micro = settings["text_micro_batch"] if variant == "C" else effective
    loss_sum = torch.zeros((), device=data.device)
    torch.cuda.synchronize(data.device)
    torch.cuda.reset_peak_memory_stats(data.device)
    start = perf_counter()
    for step, group in enumerate(samples.split(effective), 1):
        optimizer.zero_grad(set_to_none=True)
        for indices in group.split(micro):
            with autocast():
                logits = data.logits(indices, head, text)
                targets = data.targets[indices].float().mul_(0.1)
                loss = F.binary_cross_entropy_with_logits(logits, targets)
            scaler.scale(loss * (len(indices) / len(group))).backward()
            loss_sum += loss.detach() * len(indices)
        scaler.step(optimizer)
        scaler.update()
        if variant == "C" and step % 300 == 0:
            torch.cuda.synchronize(data.device)
            seen = min(step * effective, len(data))
            log(f"C epoch {epoch:02d}: {seen:,}/{len(data):,} questions, {seen / (perf_counter() - start):,.0f}/s")
    memory = peak_memory(data.device)
    train_seconds = perf_counter() - start
    mean_loss = float(loss_sum) / len(data)
    if not np.isfinite(mean_loss):
        raise RuntimeError(f"Nonfinite loss in {variant} epoch {epoch}")
    return mean_loss, train_seconds, memory


def seed_continuation(root, config, previous_config, variant, output, identity):
    previous_epochs = previous_config["train"]["epochs"]
    target_epochs = config["train"]["epochs"]
    extended = {**previous_config, "train": {**previous_config["train"], "epochs": target_epochs}}
    if config != extended or target_epochs <= previous_epochs:
        raise ValueError("Continuation must increase the epoch budget with all other settings held fixed.")

    source_id, source_run = run_identity(root, previous_config)
    source = source_run / variant
    state = load_checkpoint(source / "latest.pt")
    best = load_checkpoint(source / "best.pt")
    if any(item["run_id"] != source_id or item["variant"] != variant for item in (state, best)):
        raise ValueError(f"Source checkpoint identity mismatch: {source}")
    if state["epoch"] != previous_epochs or [row["epoch"] for row in state["history"]] != list(range(1, previous_epochs + 1)):
        raise ValueError(f"Source run has not completed its epoch budget: {source}")
    selected = max(state["history"], key=lambda row: row["dev_vqa_accuracy"])
    if best["epoch"] != selected["epoch"] or best["dev_vqa_accuracy"] != selected["dev_vqa_accuracy"]:
        raise ValueError(f"Source best checkpoint does not match its validation history: {source}")
    continuation = {"run_id": source_id, "epochs": previous_epochs}
    save_checkpoint(output / "best.pt", {**best, "run_id": identity})
    save_checkpoint(output / "latest.pt", {**state, "run_id": identity, "continued_from": continuation})
    log(f"Continuing {variant} from {source_id} epoch {previous_epochs} to epoch {target_epochs}")


def train(root, config, variant, previous_config=None):
    identity, output = run_identity(root, config)
    output = output / variant
    if not (prepared_path(root, config) / "preflight.json").is_file():
        raise FileNotFoundError("Run extract_features.py preflight before formal training.")
    settings = config["train"]
    effective, micro = settings["batch_size"], settings["text_micro_batch"]
    if effective <= 0 or micro <= 0 or effective % micro:
        raise ValueError("The configured text micro-batch must divide the effective batch.")

    latest = output / "latest.pt"
    if previous_config is not None and not latest.exists():
        seed_continuation(root, config, previous_config, variant, output, identity)
    state = load_checkpoint(latest) if latest.exists() else None
    if state is not None and (state["run_id"] != identity or state["variant"] != variant):
        raise ValueError(f"Checkpoint does not match the current experiment: {latest}")
    history = state["history"] if state is not None else []
    continued_from = state.get("continued_from") if state is not None else None
    if len(history) == settings["epochs"]:
        if not (output / "best.pt").is_file():
            raise FileNotFoundError(f"Missing best checkpoint for {variant}: {output}")
        write_json(output / "history.json", history)
        log(f"{variant} already completed {len(history)} epochs: {output}")
        return

    device = device_for_run()
    training = BatchData(root, config, "train", variant, device)
    validation = BatchData(root, config, "dev", variant, device)
    head = new_head(config, device)
    init_digest = hashlib.sha256()
    for param in head.parameters():
        init_digest.update(param.detach().cpu().numpy().tobytes())
    text = None
    groups = [{"params": head.parameters(), "lr": settings["head_lr"]}]
    if variant == "C":
        text = TextTower(load_clip(root, config)).to(device)
        text.last_block.requires_grad_(True)
        groups.append({"params": text.last_block.parameters(), "lr": settings["text_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"], fused=True)
    scaler = torch.amp.GradScaler("cuda")
    best = float("-inf")
    if state is not None:
        head.load_state_dict(state["head"])
        if text is not None:
            text.last_block.load_state_dict(state["last_block"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        best = max(row["dev_vqa_accuracy"] for row in history)
        del state

    trainable = parameter_count(head) + (parameter_count(text, trainable=True) if text is not None else 0)
    metadata = {
        "run_id": identity,
        "variant": variant,
        "settings": config,
        "runtime": runtime_details(device),
        "training_questions": len(training),
        "validation_questions": len(validation),
        "head_initialization_sha256": init_digest.hexdigest(),
        "optimizer": "AdamW(fused=True)",
        "trainable_parameters": trainable,
        "physical_batch": micro if variant == "C" else effective,
    }
    if continued_from is not None:
        metadata["continued_from"] = continued_from
    write_json(output / "run.json", metadata)
    log(f"Training {variant} ({VARIANTS[variant]}), {len(training):,} train and {len(validation):,} dev questions, "
        f"{trainable:,} trainable parameters, output={output}")
    for epoch in range(len(history) + 1, settings["epochs"] + 1):
        loss, seconds, memory = train_epoch(training, head, text, optimizer, scaler, config, epoch, variant)
        start = perf_counter()
        accuracy = predict_batches(validation, head, text, effective)
        dev_seconds = perf_counter() - start
        epoch_record = {
            "epoch": epoch, "train_bce": loss, "dev_vqa_accuracy": accuracy,
            "train_seconds": seconds, "dev_seconds": dev_seconds, **memory,
        }
        history.append(epoch_record)
        checkpoint = {
            "head": head.state_dict(),
            "last_block": text.last_block.state_dict() if text is not None else None,
            "epoch": epoch,
            "dev_vqa_accuracy": accuracy,
            "variant": variant,
            "run_id": identity,
            "trainable_parameters": trainable,
        }
        if accuracy > best:
            save_checkpoint(output / "best.pt", checkpoint)
            best = accuracy
        save_checkpoint(latest, {
            **checkpoint, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history,
            "continued_from": continued_from,
        })
        write_json(output / "history.json", history)
        log(f"{variant} epoch {epoch:02d}/{settings['epochs']}: BCE {loss:.6f}, dev {accuracy:.3f}%, "
            f"{seconds:.1f}s train, peak {memory['peak_allocated_mib']:.0f} MiB")


def main():
    cli = parser(__doc__)
    cli.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    cli.add_argument("--continue-from", type=Path, metavar="CONFIG",
                     help="Continue a completed run by increasing only its epoch budget")
    args = cli.parse_args()
    previous = read_json(args.continue_from) if args.continue_from is not None else None
    train(args.data_root, read_json(args.config), args.variant, previous)


if __name__ == "__main__":
    main()
