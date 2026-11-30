"""Fetch CLIP, verify it on this GPU, and cache frozen features by sample ID."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep

import numpy as np
import torch
from torch.nn import functional as F

from vqa.files import (
    SPLIT_SOURCES, atomic_path, features_path, image_path, log, parser, prepared_path,
    read_json, read_rows, write_json,
)
from vqa.model import (
    TextTower, VisionTower, autocast, device_for_run, download_model, load_clip,
    load_processor, new_head, parameter_count, peak_memory, pixels_for, read_image,
    runtime_details, token_inputs,
)


def save_arrays(path, **arrays):
    with atomic_path(path) as temporary, temporary.open("wb") as file:
        np.savez(file, **arrays)


def batched(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def encode_text(root, config, splits, batch_size, processor, tower, device):
    output = features_path(root, config)
    for split in splits:
        target = output / f"{split}_text.npz"
        if target.exists():
            log(f"Text cache already present: {target.name}")
            continue
        rows = read_rows(prepared_path(root, config) / f"{split}.jsonl")
        questions = [row["question"] for row in rows]
        question_ids = np.array([row["question_id"] for row in rows], dtype=np.int64)
        del rows
        truncated = 0
        embeddings, input_ids, attention_masks = [], [], []
        with torch.inference_mode(), autocast():
            for index, batch in enumerate(batched(questions, batch_size), 1):
                lengths = processor.tokenizer(batch, truncation=False, padding=False, return_length=True, verbose=False)["length"]
                truncated += sum(length > config["model"]["token_length"] for length in lengths)
                tokens = token_inputs(processor, batch, config)
                input_ids.append(tokens["input_ids"].numpy().astype(np.int32))
                attention_masks.append(tokens["attention_mask"].numpy().astype(np.uint8))
                tokens = tokens.to(device)
                embedding = tower(tokens["input_ids"], tokens["attention_mask"]).half()
                embeddings.append(embedding.cpu().numpy())
                if index % 200 == 0:
                    log(f"Text {split}: {min(index * batch_size, len(questions)):,}/{len(questions):,}")
        save_arrays(target, ids=question_ids, features=np.concatenate(embeddings),
                    input_ids=np.concatenate(input_ids), attention_mask=np.concatenate(attention_masks),
                    truncated=np.array(truncated))
        log(f"Saved text {split}: {len(questions):,} questions, {truncated} truncated")


def encode_images(root, config, splits, batch_size, processor, tower, device, wait_seconds):
    output = features_path(root, config)
    manifest = read_json(prepared_path(root, config) / "image_ids.json")
    with ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode(), autocast():
        for split in splits:
            target = output / f"{split}_images.npz"
            if target.exists():
                log(f"Image cache already present: {target.name}")
                continue
            ids = manifest[split]
            vectors = []
            paths = [image_path(root, SPLIT_SOURCES[split], image_id) for image_id in ids]
            for index, batch in enumerate(batched(paths, batch_size), 1):
                deadline = perf_counter() + wait_seconds
                while missing := next((path for path in batch if not path.is_file()), None):
                    if perf_counter() >= deadline:
                        raise FileNotFoundError(f"Image missing or download timed out: {missing}")
                    sleep(2)
                images = list(pool.map(read_image, batch))
                output_batch = tower(pixels_for(processor, images, device)).half().cpu().numpy()
                vectors.append(output_batch)
                if index % 50 == 0:
                    log(f"Images encoded {split}: {min(index * batch_size, len(ids)):,}/{len(ids):,}")
            save_arrays(target, ids=np.array(ids, dtype=np.int64), features=np.concatenate(vectors))
            log(f"Saved visual embeddings for {split}: {len(ids):,} images")


def preflight(root, config, processor, clip, device):
    prepared = prepared_path(root, config)
    manifest = read_json(prepared / "image_ids.json")
    ready = {
        image_id for image_id in manifest["train"][:512]
        if image_path(root, "train2014", image_id).is_file()
    }
    rows = [row for row in read_rows(prepared / "train.jsonl") if row["image_id"] in ready and row["labels"]][:64]
    if len(rows) < 64:
        raise RuntimeError("Preflight needs 64 supervised questions from the downloaded training images.")
    first = rows[0]
    image = read_image(image_path(root, "train2014", first["image_id"]))
    vision = VisionTower(clip).to(device).eval()
    text = TextTower(clip).to(device).eval()
    prompts = ["a photograph of an indoor scene", "a photograph of an outdoor scene"]
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode(), autocast():
        torch.cuda.synchronize(device)
        start = perf_counter()
        tokens = token_inputs(processor, prompts, config).to(device)
        first_vector = vision(pixels_for(processor, [image], device))
        similarities = (first_vector @ text(tokens["input_ids"], tokens["attention_mask"]).T)[0].float().cpu().tolist()
        elapsed = (perf_counter() - start) * 1000
    assert np.isfinite(similarities).all()
    inference = {"image_id": first["image_id"], "question_id": first["question_id"],
                 "prompts": prompts, "cosine_similarities": similarities, "first_inference_ms": elapsed,
                 **peak_memory(device)}
    log(f"CLIP preflight: {inference}")

    distinct = list(dict.fromkeys(row["image_id"] for row in rows))
    tokens = token_inputs(processor, [row["question"] for row in rows], config).to(device)
    targets = torch.zeros((len(rows), config["data"]["vocab_size"]), device=device)
    for row_index, row in enumerate(rows):
        for label_index, tenths in row["labels"]:
            targets[row_index, label_index] = tenths / 10
    with torch.inference_mode(), autocast():
        all_images = [read_image(image_path(root, "train2014", image_id)) for image_id in distinct]
        image_features = vision(pixels_for(processor, all_images, device)).half().float()
        image_index = {image_id: index for index, image_id in enumerate(distinct)}
        visual = image_features[[image_index[row["image_id"]] for row in rows]]
        questions = text(tokens["input_ids"], tokens["attention_mask"]).half().float()
    visual, questions = visual.clone(), questions.clone()
    head_losses = {}
    for variant in ("A", "B"):
        head = new_head(config, device).train()
        optimizer = torch.optim.AdamW(head.parameters(), lr=config["train"]["head_lr"])
        losses = []
        for _ in range(32):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(questions, visual if variant == "B" else None), targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if not np.isfinite(losses).all() or losses[-1] >= losses[0]:
            raise RuntimeError(f"Smoke test failed to decrease loss in variant {variant}.")
        head_losses[variant] = {"start_loss": losses[0], "final_loss": losses[-1]}

    vision.cpu()
    original = {name: value.clone() for name, value in text.last_block.state_dict().items()}
    text.last_block.requires_grad_(True).train()
    trials = []
    sizes = sorted({8, 32, config["train"]["text_micro_batch"], config["train"]["batch_size"]})
    for batch_size in sizes:
        text.last_block.load_state_dict(original)
        head = new_head(config, device).train()
        optimizer = torch.optim.AdamW([
            {"params": head.parameters(), "lr": config["train"]["head_lr"]},
            {"params": text.last_block.parameters(), "lr": config["train"]["text_lr"]},
        ])
        scaler = torch.amp.GradScaler("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        timed_steps = 10
        try:
            for step in range(4 + timed_steps):
                if step == 4:
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with autocast():
                    embeddings = text(tokens["input_ids"][:batch_size], tokens["attention_mask"][:batch_size]).half().float()
                    logits = head(embeddings, visual[:batch_size])
                    loss = F.binary_cross_entropy_with_logits(logits, targets[:batch_size])
                scaler.scale(loss).backward()
                if step == 0:
                    trainable = [p for p in text.parameters() if p.requires_grad]
                    if not any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in trainable):
                        raise RuntimeError("The unfrozen text block received no gradient.")
                    if any(p.grad is not None for p in text.parameters() if not p.requires_grad):
                        raise RuntimeError("A frozen text parameter received a gradient.")
                    if not any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in head.parameters()):
                        raise RuntimeError("The head received no gradient.")
                scaler.step(optimizer)
                scaler.update()
            torch.cuda.synchronize(device)
            duration = perf_counter() - start
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite loss in the optimizer step check.")
            updated = any(
                not torch.equal(value, original[name]) for name, value in text.last_block.state_dict().items()
            )
            if not updated:
                raise RuntimeError("The unfrozen text parameters did not change.")
            record = {"micro_batch": batch_size, "samples_per_second": timed_steps * batch_size / duration,
                      "loss": float(loss.detach()), "unfrozen_block_updated": updated, **peak_memory(device)}
        except torch.OutOfMemoryError:
            record = {"micro_batch": batch_size, "out_of_memory": True}
        trials.append(record)
        log(f"C micro-batch preflight: {record}")
        del optimizer, scaler, head
        text.zero_grad(set_to_none=True)

    report = {
        "runtime": runtime_details(device), "inference": inference, "head_smoke": head_losses,
        "text_training_trials": trials, "last_block_parameters": parameter_count(text.last_block),
    }
    write_json(prepared / "preflight.json", report)
    log(f"Verified data, CLIP inference and trainable gradients. Head losses: {head_losses}")


def main():
    cli = parser(__doc__)
    cli.add_argument("phase", choices=("model", "preflight", "text", "images", "all"))
    cli.add_argument("--splits", nargs="+", choices=tuple(SPLIT_SOURCES), default=list(SPLIT_SOURCES))
    cli.add_argument("--batch-size", type=int)
    cli.add_argument("--wait-images", type=float, default=0, metavar="SECONDS")
    args = cli.parse_args()
    config = read_json(args.config)
    if args.phase == "model":
        log(download_model(args.data_root, config))
        return
    device = device_for_run()
    processor = load_processor(args.data_root, config)
    clip = load_clip(args.data_root, config)
    if args.phase == "preflight":
        preflight(args.data_root, config, processor, clip, device)
        return
    if args.phase in ("text", "all"):
        tower = TextTower(clip).to(device).eval()
        encode_text(args.data_root, config, args.splits, args.batch_size or 128, processor, tower, device)
        tower.cpu()
    if args.phase in ("images", "all"):
        tower = VisionTower(clip).to(device).eval()
        encode_images(args.data_root, config, args.splits, args.batch_size or 32, processor, tower, device, args.wait_images)


if __name__ == "__main__":
    main()
