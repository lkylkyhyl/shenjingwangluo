"""Train controlled VQA models A, B, C (baselines) and D, E, E_v3000 (improved variants)."""

import argparse
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import CACHE_DIR, EXPERIMENTS, RUNS_DIR, SEED, VARIANT_ORDER
from models import VQATrainingModel, head_sha256, init_prior_bias, load_clip_offline


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_sparse_targets_tensor(vocab_size: int, split: str) -> tuple[torch.Tensor, np.ndarray]:
    with (CACHE_DIR / f"targets_{vocab_size}_{split}.json").open("r", encoding="utf-8") as f:
        sparse = json.load(f)
    n = len(sparse)
    arr = np.zeros((n, vocab_size), dtype=np.uint8)
    has_label = np.zeros(n, dtype=bool)
    for i, entries in enumerate(sparse):
        if entries:
            has_label[i] = True
            for idx, tenths in entries:
                arr[i, idx] = tenths
    return torch.from_numpy(arr), has_label


class CachedSplitData:
    """Fast memory-efficient feature store for training and validation."""

    def __init__(self, split: str, cfg: dict, device: torch.device):
        self.split = split
        self.cfg = cfg
        self.device = device
        self.use_vision = cfg["use_vision"]
        self.use_spatial = cfg["use_spatial"]
        self.needs_text_h10 = cfg["unfreeze_text_blocks"] > 0 or self.use_spatial

        targets_cpu, has_label = load_sparse_targets_tensor(cfg["vocab_size"], split)
        if split == "train":
            keep = np.flatnonzero(has_label)
        else:
            keep = np.arange(len(has_label), dtype=np.int64)
        self.keep = keep
        self.targets = targets_cpu[keep].to(device)  # uint8 [N, C]

        img_slots_all = np.load(CACHE_DIR / f"img_slots_{split}.npy")
        self.img_slots = torch.as_tensor(img_slots_all[keep], device=device, dtype=torch.long)

        # Visual cache
        self.vis_unique = None
        if self.use_vision:
            if self.use_spatial:
                # [N_img, 50, 768] fp16 -> ~505 MiB for train, fits directly on GPU
                vis_arr = np.load(CACHE_DIR / f"vis_h10_{split}.npy")
            else:
                vis_arr = np.load(CACHE_DIR / f"vis_global_{split}.npy")
            self.vis_unique = torch.as_tensor(vis_arr, device=device)

        # Text cache
        self.txt_global = None
        self.txt_h10_cpu = None
        self.eos_idx = None
        if self.needs_text_h10:
            # Keep [N_qa, 32, 512] fp16 in CPU RAM (~1.1 GB for train) and stream 2 MB/batch to GPU
            txt_h10 = np.load(CACHE_DIR / f"txt_h10_{split}.npy")[keep]
            self.txt_h10_cpu = torch.from_numpy(np.ascontiguousarray(txt_h10))
            eos = np.load(CACHE_DIR / f"txt_eos_{split}.npy")[keep]
            self.eos_idx = torch.as_tensor(eos, device=device, dtype=torch.long)
        else:
            txt_g = np.load(CACHE_DIR / f"txt_global_{split}.npy")[keep]
            self.txt_global = torch.as_tensor(txt_g, device=device)

    def __len__(self) -> int:
        return len(self.keep)

    def get_batch(self, indices_cpu: torch.Tensor, indices_gpu: torch.Tensor):
        v_in = self.vis_unique[self.img_slots[indices_gpu]] if self.vis_unique is not None else None
        if self.needs_text_h10:
            t_in = self.txt_h10_cpu[indices_cpu].to(self.device, non_blocking=True)
            eos = self.eos_idx[indices_gpu]
        else:
            t_in = self.txt_global[indices_gpu]
            eos = None
        targets = self.targets[indices_gpu].float().mul_(0.1)
        return v_in, t_in, eos, targets


def build_optimizer_and_scheduler(model: VQATrainingModel, cfg: dict, steps_per_epoch: int):
    wd = cfg["weight_decay"]

    if cfg["arch"] in ("baseline_A", "baseline_B", "baseline_C"):
        groups = [{"params": list(model.head.parameters()), "lr": cfg["head_lr"], "weight_decay": wd}]
        if model.text_suffix is not None:
            t_params = [p for p in model.text_suffix.parameters() if p.requires_grad]
            if t_params:
                groups.append({"params": t_params, "lr": cfg["backbone_lr"], "weight_decay": wd})
        optimizer = torch.optim.AdamW(groups)
        return optimizer, None

    # Improved variants: no weight decay on bias / LayerNorm / 1D params, differential LR
    def split_decay(named_params, lr):
        decay, no_decay = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "ln" in name.lower() or "norm" in name.lower():
                no_decay.append(p)
            else:
                decay.append(p)
        out = []
        if decay:
            out.append({"params": decay, "lr": lr, "weight_decay": wd})
        if no_decay:
            out.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
        return out

    groups = []
    groups.extend(split_decay(model.head.named_parameters(), cfg["head_lr"]))
    if model.cross_attn is not None:
        groups.extend(split_decay(model.cross_attn.named_parameters(), cfg["cross_lr"]))
    if model.text_suffix is not None:
        groups.extend(split_decay(model.text_suffix.named_parameters(), cfg["backbone_lr"]))
    if model.vision_suffix is not None:
        groups.extend(split_decay(model.vision_suffix.named_parameters(), cfg["backbone_lr"]))

    optimizer = torch.optim.AdamW(groups)

    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = steps_per_epoch  # 1 epoch linear warmup

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


@torch.inference_mode()
def evaluate_cached(model: VQATrainingModel, data: CachedSplitData, batch_size: int = 128) -> float:
    model.eval()
    n = len(data)
    all_cpu = torch.arange(n, dtype=torch.long)
    all_gpu = all_cpu.to(data.device)
    total_tenths = 0
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx_c = all_cpu[start:end]
            idx_g = all_gpu[start:end]
            v_in, t_in, eos, _ = data.get_batch(idx_c, idx_g)
            logits = model(v_in, t_in, eos)
            preds = logits.argmax(dim=-1)
            total_tenths += int(data.targets[idx_g, preds].sum().item())
    return 10.0 * total_tenths / n


def train_one_variant(variant: str, clip_model, device: torch.device):
    cfg = EXPERIMENTS[variant]
    out_dir = RUNS_DIR / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    train_data = CachedSplitData("train", cfg, device)
    val_data = CachedSplitData("val", cfg, device)

    model = VQATrainingModel(cfg, clip_model=clip_model).to(device)
    init_sha = head_sha256(model.head)

    if cfg["prior_bias_init"]:
        init_prior_bias(model.head.out_linear, train_data.targets)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    batch_size = cfg["batch_size"]
    steps_per_epoch = math.ceil(len(train_data) / batch_size)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda")

    print(
        f"\n{'=' * 78}\n"
        f"[{variant}] {cfg['name']} | vocab={cfg['vocab_size']} | epochs={cfg['epochs']} | "
        f"train={len(train_data):,} | val={len(val_data):,} | trainable={trainable_params:,} | "
        f"head_sha={init_sha[:12]}\n"
        f"{'=' * 78}",
        flush=True,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    history = []
    best_val = -1.0
    best_epoch = -1
    t_total_start = time.perf_counter()

    for epoch in range(1, cfg["epochs"] + 1):
        ep_t0 = time.perf_counter()
        ep_seed = SEED + epoch
        torch.manual_seed(ep_seed)
        order = np.random.default_rng(ep_seed).permutation(len(train_data))
        order_cpu = torch.from_numpy(order.astype(np.int64))
        order_gpu = order_cpu.to(device)

        model.train()
        # Keep frozen suffix layers in eval mode
        if model.text_suffix is not None:
            model.text_suffix.eval()
            if cfg["unfreeze_text_blocks"] > 0:
                for blk in model.text_suffix.blocks[-cfg["unfreeze_text_blocks"]:]:
                    blk.train()
        if model.vision_suffix is not None:
            model.vision_suffix.eval()
            if cfg["unfreeze_vision_blocks"] > 0:
                for blk in model.vision_suffix.blocks[-cfg["unfreeze_vision_blocks"]:]:
                    blk.train()
                model.vision_suffix.feat_drop.train()

        loss_sum = 0.0
        for start in range(0, len(train_data), batch_size):
            end = min(start + batch_size, len(train_data))
            idx_c = order_cpu[start:end]
            idx_g = order_gpu[start:end]
            v_in, t_in, eos, targets = train_data.get_batch(idx_c, idx_g)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(v_in, t_in, eos)
                if cfg["loss"] == "mean_bce":
                    loss = F.binary_cross_entropy_with_logits(logits, targets)
                elif cfg["loss"] == "sum_bce":
                    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").sum(dim=-1).mean()
                else:
                    raise ValueError(cfg["loss"])

            scaler.scale(loss).backward()
            if cfg["loss"] == "sum_bce":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None and scaler.get_scale() >= scale_before:
                scheduler.step()

            loss_sum += float(loss.detach().item()) * (end - start)

        train_loss = loss_sum / len(train_data)
        train_sec = time.perf_counter() - ep_t0

        val_t0 = time.perf_counter()
        val_acc = evaluate_cached(model, val_data)
        val_sec = time.perf_counter() - val_t0
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        is_best = val_acc > best_val
        if is_best:
            best_val = val_acc
            best_epoch = epoch
            trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
            # Also save frozen buffers/params inside suffixes only if needed; easiest: save full VQATrainingModel state_dict
            torch.save(
                {
                    "variant": variant,
                    "config": cfg,
                    "epoch": epoch,
                    "val_vqa_accuracy": val_acc,
                    "trainable_params": trainable_params,
                    "head_init_sha256": init_sha,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                },
                out_dir / "best.pt",
            )

        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_vqa_accuracy": val_acc,
            "train_seconds": train_sec,
            "val_seconds": val_sec,
            "peak_allocated_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
        }
        history.append(rec)
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg["epochs"] or is_best:
            mark = " *BEST*" if is_best else ""
            print(
                f"  [{variant}] Ep {epoch:02d}/{cfg['epochs']} | loss={train_loss:.5f} | "
                f"val VQA={val_acc:.2f}% | {train_sec:.1f}s | peak={peak_alloc_mib:.0f} MiB{mark}",
                flush=True,
            )

    total_sec = time.perf_counter() - t_total_start
    peak_alloc = max(r["peak_allocated_mib"] for r in history)
    peak_res = max(r["peak_reserved_mib"] for r in history)

    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    meta = {
        "variant": variant,
        "config": cfg,
        "train_questions": len(train_data),
        "val_questions": len(val_data),
        "trainable_params": trainable_params,
        "head_init_sha256": init_sha,
        "best_epoch": best_epoch,
        "best_val_vqa_accuracy": best_val,
        "total_train_seconds": sum(r["train_seconds"] for r in history),
        "wall_seconds": total_sec,
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_res,
    }
    with (out_dir / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"==> [{variant}] Finished | Best Ep={best_epoch} | Best Val VQA={best_val:.2f}% | "
        f"Train={meta['total_train_seconds']:.1f}s | Peak VRAM={peak_alloc:.0f} MiB",
        flush=True,
    )
    del model, train_data, val_data, optimizer, scaler
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=VARIANT_ORDER, default=VARIANT_ORDER)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."
    torch.set_float32_matmul_precision("high")

    clip_model = load_clip_offline()
    for variant in args.variants:
        train_one_variant(variant, clip_model, device)


if __name__ == "__main__":
    main()
