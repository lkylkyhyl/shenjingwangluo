"""
Memory-safe, resumable full VQA v2 trainer (~422k train QA, 78,783 imgs):
- Chunked GPU loading for vis_h10 (~378 MiB/chunk -> < 400 MB CPU RAM, < 2.2 GiB VRAM)
- Online frozen CLIP text prefix (saves 14.5 GB disk/RAM cache)
- Compact [N, 10] sparse targets scattered via scatter_add_ (12 MB vs 1.3 GB dense)
- Automatic per-epoch checkpointing & resume (latest.pt + best.pt)
"""

import argparse
import copy
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from full_config import (
    CHUNK_IMAGES,
    FULL_CACHE_DIR,
    FULL_EXPERIMENTS,
    FULL_RUNS_DIR,
    MAX_TEXT_LEN,
    SEED,
    SPLIT_LAYER,
    VARIANT_ORDER,
)
from models import VQATrainingModel, head_sha256, load_clip_offline


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FrozenTextPrefix(nn.Module):
    """Frozen first SPLIT_LAYER blocks of CLIP text tower (runs online in FP16 with no_grad)."""

    def __init__(self, clip_model):
        super().__init__()
        self.token_embedding = copy.deepcopy(clip_model.token_embedding)
        self.positional_embedding = nn.Parameter(
            clip_model.positional_embedding[:MAX_TEXT_LEN].detach().clone(), requires_grad=False
        )
        self.blocks = copy.deepcopy(clip_model.transformer.resblocks[:SPLIT_LAYER])
        self.register_buffer("attn_mask", clip_model.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].clone())
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, tokens_32: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(tokens_32) + self.positional_embedding.to(self.token_embedding.weight.dtype)
        for blk in self.blocks:
            x = blk(x, attn_mask=self.attn_mask)
        return x


def init_prior_bias_from_compact(linear: nn.Linear, target_idx: np.ndarray, target_val: np.ndarray, num_classes: int):
    """Compute exact per-class empirical soft-target mean from compact [N, 10] arrays."""
    valid = target_idx >= 0
    flat_idx = target_idx[valid].astype(np.int64)
    flat_val = target_val[valid].astype(np.float64) * 0.1
    sums = np.bincount(flat_idx, weights=flat_val, minlength=num_classes)
    probs = np.clip(sums / float(len(target_idx)), 1e-4, 0.99)
    bias = np.log(probs / (1.0 - probs)).astype(np.float32)
    with torch.no_grad():
        linear.bias.copy_(torch.from_numpy(bias).to(linear.bias.device, dtype=linear.bias.dtype))


def scatter_batch_targets(idx_b: torch.Tensor, val_b: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Safely build [B, C] float32 soft targets via scatter_add_ (padding -1 adds 0.0 safely)."""
    targets = torch.zeros((idx_b.size(0), num_classes), device=idx_b.device, dtype=torch.float32)
    valid = (idx_b >= 0).float()
    targets.scatter_add_(1, idx_b.clamp_min(0).long(), val_b.float().mul_(0.1) * valid)
    return targets


def score_batch_preds(pred_cls: torch.Tensor, idx_b: torch.Tensor, val_b: torch.Tensor) -> torch.Tensor:
    """Exact official VQA score in tenths (0..10) per sample from compact [B, 10] targets."""
    match = idx_b.long() == pred_cls.unsqueeze(1)
    return (val_b.long() * match).sum(dim=1)


class FullSplitStore:
    """Memory-efficient full-dataset split container supporting chunked GPU vis_h10 loading."""

    def __init__(self, split: str, cfg: dict, device: torch.device):
        self.split = split
        self.cfg = cfg
        self.device = device
        self.vocab_size = cfg["vocab_size"]
        self.use_vision = cfg["use_vision"]
        self.use_spatial = cfg["use_spatial"]
        self.needs_text_online = cfg["unfreeze_text_blocks"] > 0 or self.use_spatial

        t_idx = np.load(FULL_CACHE_DIR / f"targets_{self.vocab_size}_{split}_idx.npy")  # [N, 10] int16
        t_val = np.load(FULL_CACHE_DIR / f"targets_{self.vocab_size}_{split}_val.npy")  # [N, 10] uint8

        if split == "train":
            keep = np.flatnonzero(t_idx[:, 0] >= 0)
        else:
            keep = np.arange(len(t_idx), dtype=np.int64)
        self.keep = keep

        self.target_idx_np = np.ascontiguousarray(t_idx[keep])
        self.target_val_np = np.ascontiguousarray(t_val[keep])
        self.target_idx = torch.as_tensor(self.target_idx_np, device=device)  # ~8 MB on GPU
        self.target_val = torch.as_tensor(self.target_val_np, device=device)  # ~4 MB on GPU

        img_slots_np = np.load(FULL_CACHE_DIR / f"img_slots_{split}.npy")[keep]
        self.img_slots_np = np.ascontiguousarray(img_slots_np)
        self.img_slots = torch.as_tensor(self.img_slots_np, device=device, dtype=torch.long)

        # Visual data
        self.vis_global = None
        self.vis_h10_mm = None
        self.chunks = None
        if self.use_vision:
            if self.use_spatial:
                self.vis_h10_mm = np.load(FULL_CACHE_DIR / f"vis_h10_{split}.npy", mmap_mode="r")
                n_img = self.vis_h10_mm.shape[0]
                n_chunks = (n_img + CHUNK_IMAGES - 1) // CHUNK_IMAGES
                chunk_ids = self.img_slots_np // CHUNK_IMAGES
                self.chunks = []
                for c in range(n_chunks):
                    c_start = c * CHUNK_IMAGES
                    c_end = min(c_start + CHUNK_IMAGES, n_img)
                    q_positions = np.flatnonzero(chunk_ids == c)
                    if len(q_positions) > 0:
                        self.chunks.append((c, c_start, c_end, q_positions))
            else:
                vg = np.load(FULL_CACHE_DIR / f"vis_global_{split}.npy")
                self.vis_global = torch.as_tensor(vg, device=device)  # ~77 MiB

        # Text data
        self.txt_global = None
        self.tokens_32 = None
        self.eos_idx = None
        if self.needs_text_online:
            tok = np.load(FULL_CACHE_DIR / f"txt_tokens_{split}.npy")[keep]  # [N, 32] int32 (~50 MB)
            eos = np.load(FULL_CACHE_DIR / f"txt_eos_{split}.npy")[keep]
            self.tokens_32 = torch.as_tensor(np.ascontiguousarray(tok), device=device, dtype=torch.long)
            self.eos_idx = torch.as_tensor(np.ascontiguousarray(eos), device=device, dtype=torch.long)
        else:
            tg = np.load(FULL_CACHE_DIR / f"txt_global_{split}.npy")[keep]  # [N, 512] fp16 (~430 MB)
            self.txt_global = torch.as_tensor(np.ascontiguousarray(tg), device=device)

    def __len__(self) -> int:
        return len(self.keep)


def build_optimizer_and_scheduler(model: VQATrainingModel, cfg: dict, steps_per_epoch: int):
    wd = cfg["weight_decay"]

    if cfg["arch"] in ("baseline_A", "baseline_B", "baseline_C"):
        groups = [{"params": list(model.head.parameters()), "lr": cfg["head_lr"], "weight_decay": wd}]
        if model.text_suffix is not None:
            t_params = [p for p in model.text_suffix.parameters() if p.requires_grad]
            if t_params:
                groups.append({"params": t_params, "lr": cfg["backbone_lr"], "weight_decay": wd})
        return torch.optim.AdamW(groups), None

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
    warmup_steps = max(1, int(0.5 * steps_per_epoch))  # 0.5 epoch linear warmup on 422k full data

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


@torch.inference_mode()
def evaluate_store(
    model: VQATrainingModel,
    text_prefix: FrozenTextPrefix | None,
    store: FullSplitStore,
    batch_size: int = 256,
) -> float:
    model.eval()
    device = store.device
    total_tenths = 0
    n = len(store)

    if store.use_spatial:
        for _, c_start, c_end, q_pos_np in store.chunks:
            vis_chunk = torch.as_tensor(np.array(store.vis_h10_mm[c_start:c_end], copy=True), device=device)
            q_pos_gpu = torch.as_tensor(q_pos_np, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                for start in range(0, len(q_pos_gpu), batch_size):
                    idx_g = q_pos_gpu[start : start + batch_size]
                    v_in = vis_chunk[store.img_slots[idx_g] - c_start]
                    t_h10 = text_prefix(store.tokens_32[idx_g])
                    eos = store.eos_idx[idx_g]
                    logits = model(v_in, t_h10, eos)
                    preds = logits.argmax(dim=-1)
                    total_tenths += int(score_batch_preds(preds, store.target_idx[idx_g], store.target_val[idx_g]).sum().item())
            del vis_chunk
    else:
        all_idx = torch.arange(n, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for start in range(0, n, batch_size):
                idx_g = all_idx[start : start + batch_size]
                v_in = store.vis_global[store.img_slots[idx_g]] if store.use_vision else None
                if store.needs_text_online:
                    t_in = text_prefix(store.tokens_32[idx_g])
                    eos = store.eos_idx[idx_g]
                else:
                    t_in = store.txt_global[idx_g]
                    eos = None
                logits = model(v_in, t_in, eos)
                preds = logits.argmax(dim=-1)
                total_tenths += int(score_batch_preds(preds, store.target_idx[idx_g], store.target_val[idx_g]).sum().item())

    return 10.0 * total_tenths / n


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_variant(variant: str, clip_model, text_prefix: FrozenTextPrefix, device: torch.device):
    cfg = FULL_EXPERIMENTS[variant]
    out_dir = FULL_RUNS_DIR / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    meta_path = out_dir / "run_meta.json"
    hist_path = out_dir / "history.json"

    if hist_path.exists() and best_path.exists() and meta_path.exists():
        hist_existing = json.loads(hist_path.read_text(encoding="utf-8"))
        if len(hist_existing) >= cfg["epochs"]:
            print(f"[Skip] [{variant}] Already completed {len(hist_existing)}/{cfg['epochs']} epochs.", flush=True)
            return

    set_seed(SEED)
    train_store = FullSplitStore("train", cfg, device)
    dev_store = FullSplitStore("dev", cfg, device)

    model = VQATrainingModel(cfg, clip_model=clip_model).to(device)
    init_sha = head_sha256(model.head)

    if cfg["prior_bias_init"]:
        init_prior_bias_from_compact(model.head.out_linear, train_store.target_idx_np, train_store.target_val_np, cfg["vocab_size"])

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    batch_size = cfg["batch_size"]
    if train_store.use_spatial:
        steps_per_epoch = sum(math.ceil(len(q_pos) / batch_size) for _, _, _, q_pos in train_store.chunks)
    else:
        steps_per_epoch = math.ceil(len(train_store) / batch_size)

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda")

    history = []
    best_dev = -1.0
    best_epoch = -1
    start_epoch = 1

    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        history = ckpt["history"]
        best_dev = max(r["dev_vqa_accuracy"] for r in history)
        best_epoch = max(history, key=lambda r: r["dev_vqa_accuracy"])["epoch"]
        start_epoch = len(history) + 1
        print(f"[Resume] [{variant}] Resuming from epoch {start_epoch}/{cfg['epochs']} (best dev={best_dev:.2f}% @ ep {best_epoch})", flush=True)

    print(
        f"\n{'=' * 82}\n"
        f"[FULL {variant}] {cfg['name']} | vocab={cfg['vocab_size']} | epochs={cfg['epochs']} | bs={batch_size} | "
        f"train={len(train_store):,} | dev={len(dev_store):,} | trainable={trainable_params:,} | head_sha={init_sha[:12]}\n"
        f"{'=' * 82}",
        flush=True,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    active_prefix = text_prefix if train_store.needs_text_online else None

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        ep_t0 = time.perf_counter()
        ep_seed = SEED + epoch
        torch.manual_seed(ep_seed)
        rng = np.random.default_rng(ep_seed)

        model.train()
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
        seen = 0
        step_i = 0

        def train_step(v_in, t_in, eos, idx_g):
            nonlocal loss_sum, seen, step_i
            targets = scatter_batch_targets(train_store.target_idx[idx_g], train_store.target_val[idx_g], cfg["vocab_size"])
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(v_in, t_in, eos)
                if cfg["loss"] == "mean_bce":
                    loss = F.binary_cross_entropy_with_logits(logits, targets)
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").sum(dim=-1).mean()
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

            bs_cur = len(idx_g)
            loss_sum += float(loss.detach().item()) * bs_cur
            seen += bs_cur
            step_i += 1

        if train_store.use_spatial:
            chunk_order = rng.permutation(len(train_store.chunks))
            for ci, c_idx in enumerate(chunk_order, 1):
                _, c_start, c_end, q_pos_np = train_store.chunks[c_idx]
                vis_chunk = torch.as_tensor(np.array(train_store.vis_h10_mm[c_start:c_end], copy=True), device=device)
                perm_q = rng.permutation(q_pos_np)
                perm_gpu = torch.as_tensor(perm_q, device=device, dtype=torch.long)
                for start in range(0, len(perm_gpu), batch_size):
                    idx_g = perm_gpu[start : start + batch_size]
                    v_in = vis_chunk[train_store.img_slots[idx_g] - c_start]
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        t_in = active_prefix(train_store.tokens_32[idx_g])
                    eos = train_store.eos_idx[idx_g]
                    train_step(v_in, t_in, eos, idx_g)
                del vis_chunk
                if ci in (4, 8, 12, len(chunk_order)):
                    elapsed = time.perf_counter() - ep_t0
                    print(
                        f"    [{variant}] Ep {epoch:02d} chunk {ci:02d}/{len(chunk_order)} | "
                        f"{seen:,}/{len(train_store):,} QA | {seen/max(elapsed,1e-3):,.0f} QA/s | {elapsed:.0f}s",
                        flush=True,
                    )
        else:
            order = rng.permutation(len(train_store))
            order_gpu = torch.as_tensor(order, device=device, dtype=torch.long)
            for start in range(0, len(train_store), batch_size):
                idx_g = order_gpu[start : start + batch_size]
                v_in = train_store.vis_global[train_store.img_slots[idx_g]] if train_store.use_vision else None
                if train_store.needs_text_online:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        t_in = active_prefix(train_store.tokens_32[idx_g])
                    eos = train_store.eos_idx[idx_g]
                else:
                    t_in = train_store.txt_global[idx_g]
                    eos = None
                train_step(v_in, t_in, eos, idx_g)

        train_loss = loss_sum / len(train_store)
        train_sec = time.perf_counter() - ep_t0

        dev_t0 = time.perf_counter()
        dev_acc = evaluate_store(model, active_prefix, dev_store, batch_size=256)
        dev_sec = time.perf_counter() - dev_t0
        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_vqa_accuracy": dev_acc,
            "train_seconds": train_sec,
            "dev_seconds": dev_sec,
            "peak_allocated_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
        }
        history.append(rec)

        state_cpu = {k: v.cpu() for k, v in model.state_dict().items()}
        is_best = dev_acc > best_dev
        if is_best:
            best_dev = dev_acc
            best_epoch = epoch
            atomic_save(
                {
                    "variant": variant,
                    "config": cfg,
                    "epoch": epoch,
                    "dev_vqa_accuracy": dev_acc,
                    "trainable_params": trainable_params,
                    "head_init_sha256": init_sha,
                    "state_dict": state_cpu,
                },
                best_path,
            )

        atomic_save(
            {
                "variant": variant,
                "epoch": epoch,
                "state_dict": state_cpu,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "scaler": scaler.state_dict(),
                "history": history,
            },
            latest_path,
        )
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        mark = " *BEST*" if is_best else ""
        print(
            f"  [FULL {variant}] Ep {epoch:02d}/{cfg['epochs']} | loss={train_loss:.5f} | "
            f"dev VQA={dev_acc:.2f}% | train={train_sec:.1f}s | dev={dev_sec:.1f}s | "
            f"peak={peak_alloc_mib:.0f} MiB{mark}",
            flush=True,
        )

    meta = {
        "variant": variant,
        "config": cfg,
        "train_questions": len(train_store),
        "dev_questions": len(dev_store),
        "trainable_params": trainable_params,
        "head_init_sha256": init_sha,
        "best_epoch": best_epoch,
        "best_dev_vqa_accuracy": best_dev,
        "total_train_seconds": sum(r["train_seconds"] for r in history),
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in history),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in history),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    # Clean up heavy optimizer latest.pt after full completion to save disk space
    latest_path.unlink(missing_ok=True)
    print(
        f"==> [FULL {variant}] Finished | Best Ep={best_epoch} | Best Dev VQA={best_dev:.2f}% | "
        f"Train={meta['total_train_seconds']/60:.2f} min | Peak VRAM={meta['peak_allocated_mib']:.0f} MiB",
        flush=True,
    )
    del model, train_store, dev_store, optimizer, scaler
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=VARIANT_ORDER, default=VARIANT_ORDER)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."
    torch.set_float32_matmul_precision("high")

    clip_model = load_clip_offline()
    text_prefix = FrozenTextPrefix(clip_model).to(device)
    for variant in args.variants:
        train_variant(variant, clip_model, text_prefix, device)


if __name__ == "__main__":
    main()
