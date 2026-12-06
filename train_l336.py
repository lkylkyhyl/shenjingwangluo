"""
Memory-safe, resumable Full VQA v2 trainer for CLIP ViT-L/14@336 models (D_L336 & E_L336):
  - D_L336: Preloads only global [CLS] token (121 MB VRAM) -> trains 8 epochs in ~3 min
  - E_L336: Streams chunked 12x12 MaskCLIP + [CLS] (~891 MB/chunk) onto GPU -> < 1 GB CPU RAM, < 5 GB VRAM
  - Uses native RTX 4060 BF16 TensorCores + online frozen TextPrefixFrozenL336 (0 GB text disk cache!)
  - Strictly selects best.pt on image-disjoint dev split (4,000 imgs / 21,462 QA)
"""

import argparse
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from l336_config import (
    BASE_CACHE_DIR,
    CHUNK_IMAGES_L336,
    L336_CACHE_DIR,
    L336_EXPERIMENTS,
    L336_RUNS_DIR,
    L336_VARIANT_ORDER,
    SEED,
)
from l336_models import (
    TextPrefixFrozenL336,
    VQATrainingModelL336,
    load_clip_l336_offline,
)
from train_full import (
    init_prior_bias_from_compact,
    scatter_batch_targets,
    score_batch_preds,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class L336SplitStore:
    """Chunked GPU-friendly store reusing exact targets/slots/tokens from base cache + L336 visual chunks."""

    def __init__(self, split: str, cfg: dict, device: torch.device):
        self.split = split
        self.cfg = cfg
        self.device = device
        self.vocab_size = cfg["vocab_size"]
        self.use_spatial = cfg["use_spatial"]

        t_idx = np.load(BASE_CACHE_DIR / f"targets_{self.vocab_size}_{split}_idx.npy")
        t_val = np.load(BASE_CACHE_DIR / f"targets_{self.vocab_size}_{split}_val.npy")
        keep = np.flatnonzero(t_idx[:, 0] >= 0) if split == "train" else np.arange(len(t_idx), dtype=np.int64)
        self.keep = keep

        self.target_idx_np = np.ascontiguousarray(t_idx[keep])
        self.target_val_np = np.ascontiguousarray(t_val[keep])
        self.target_idx = torch.as_tensor(self.target_idx_np, device=device)
        self.target_val = torch.as_tensor(self.target_val_np, device=device)

        img_slots_np = np.load(BASE_CACHE_DIR / f"img_slots_{split}.npy")[keep]
        self.img_slots_np = np.ascontiguousarray(img_slots_np)
        self.img_slots = torch.as_tensor(self.img_slots_np, device=device, dtype=torch.long)

        tok = np.load(BASE_CACHE_DIR / f"txt_tokens_{split}.npy")[keep]
        eos = np.load(BASE_CACHE_DIR / f"txt_eos_{split}.npy")[keep]
        self.tokens_32 = torch.as_tensor(np.ascontiguousarray(tok), device=device, dtype=torch.long)
        self.eos_idx = torch.as_tensor(np.ascontiguousarray(eos), device=device, dtype=torch.long)

        split_ids = json.loads((L336_CACHE_DIR / "split_image_ids.json").read_text(encoding="utf-8"))
        self.n_img = len(split_ids[split])
        self.n_chunks = (self.n_img + CHUNK_IMAGES_L336 - 1) // CHUNK_IMAGES_L336

        self.vis_cls_all = None
        self.chunks = None
        if self.use_spatial:
            chunk_ids = self.img_slots_np // CHUNK_IMAGES_L336
            self.chunks = []
            for c in range(self.n_chunks):
                c_start = c * CHUNK_IMAGES_L336
                c_end = min(c_start + CHUNK_IMAGES_L336, self.n_img)
                q_positions = np.flatnonzero(chunk_ids == c)
                if len(q_positions) > 0:
                    c_path = L336_CACHE_DIR / f"vis_l336_{split}_c{c:02d}.npy"
                    assert c_path.exists(), f"Missing visual chunk: {c_path}"
                    self.chunks.append((c, c_start, c_end, c_path, q_positions))
        else:
            # Global-only D_L336: load ONLY Token 0 ([CLS]) from each chunk -> ~121 MB total on GPU!
            cls_parts = []
            for c in range(self.n_chunks):
                c_path = L336_CACHE_DIR / f"vis_l336_{split}_c{c:02d}.npy"
                arr = np.load(c_path, mmap_mode="r")
                cls_parts.append(np.array(arr[:, 0:1, :], copy=True))  # [N_c, 1, 768] fp16
                del arr
            self.vis_cls_all = torch.as_tensor(np.concatenate(cls_parts, axis=0), device=device)

    def __len__(self) -> int:
        return len(self.keep)


def build_optimizer_and_scheduler(model: VQATrainingModelL336, cfg: dict, steps_per_epoch: int):
    wd = cfg["weight_decay"]

    def split_decay(named_params, lr):
        decay, no_decay = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "ln" in name.lower() or "norm" in name.lower() or "temp" in name.lower():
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
    groups.extend(split_decay(model.text_suffix.named_parameters(), cfg["backbone_lr"]))

    optimizer = torch.optim.AdamW(groups)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = max(1, int(0.5 * steps_per_epoch))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


@torch.inference_mode()
def evaluate_dev(
    model: VQATrainingModelL336,
    text_prefix: TextPrefixFrozenL336,
    dev_store: L336SplitStore,
    batch_size: int = 256,
) -> tuple[float, float]:
    model.eval()
    device = dev_store.device
    total_loss = 0.0
    total_tenths = 0
    total_n = 0

    if dev_store.use_spatial:
        for _, c_start, _, c_path, q_pos_np in dev_store.chunks:
            vis_chunk = torch.as_tensor(np.load(c_path), device=device, dtype=torch.bfloat16)
            q_pos_gpu = torch.as_tensor(q_pos_np, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(q_pos_gpu), batch_size):
                    idx_g = q_pos_gpu[start : start + batch_size]
                    v_in = vis_chunk[dev_store.img_slots[idx_g] - c_start]
                    t_h10, q_clip = text_prefix(dev_store.tokens_32[idx_g], dev_store.eos_idx[idx_g])
                    logits = model(v_in, t_h10, q_clip, dev_store.eos_idx[idx_g]).float()
                    targets = scatter_batch_targets(dev_store.target_idx[idx_g], dev_store.target_val[idx_g], dev_store.vocab_size)
                    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / logits.size(0)
                    pred_cls = logits.argmax(dim=-1)
                    sc = score_batch_preds(pred_cls, dev_store.target_idx[idx_g], dev_store.target_val[idx_g])
                    total_loss += float(loss.item()) * logits.size(0)
                    total_tenths += int(sc.sum().item())
                    total_n += logits.size(0)
            del vis_chunk
    else:
        all_idx = torch.arange(len(dev_store), device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(dev_store), batch_size):
                idx_g = all_idx[start : start + batch_size]
                v_in = dev_store.vis_cls_all[dev_store.img_slots[idx_g]]
                t_h10, q_clip = text_prefix(dev_store.tokens_32[idx_g], dev_store.eos_idx[idx_g])
                logits = model(v_in, t_h10, q_clip, dev_store.eos_idx[idx_g]).float()
                targets = scatter_batch_targets(dev_store.target_idx[idx_g], dev_store.target_val[idx_g], dev_store.vocab_size)
                loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / logits.size(0)
                pred_cls = logits.argmax(dim=-1)
                sc = score_batch_preds(pred_cls, dev_store.target_idx[idx_g], dev_store.target_val[idx_g])
                total_loss += float(loss.item()) * logits.size(0)
                total_tenths += int(sc.sum().item())
                total_n += logits.size(0)

    return total_loss / max(1, total_n), (total_tenths / max(1, total_n)) * 10.0


def train_one_variant(variant: str, clip_l336, text_prefix: TextPrefixFrozenL336, device: torch.device, force: bool = False):
    cfg = L336_EXPERIMENTS[variant]
    run_dir = L336_RUNS_DIR / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    hist_path = run_dir / "history.json"

    if best_path.exists() and hist_path.exists() and not force:
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if len(hist) >= cfg["epochs"]:
            best_acc = max(h["dev_vqa_accuracy"] for h in hist)
            print(f"[Skip] {variant} already complete ({len(hist)} epochs, best dev={best_acc:.2f}%)", flush=True)
            return

    print(f"\n{'='*78}\n[Train {variant}] {cfg['name']}\n{'='*78}", flush=True)
    set_seed(SEED)
    train_store = L336SplitStore("train", cfg, device)
    dev_store = L336SplitStore("dev", cfg, device)
    print(f"  Train QA (covered): {len(train_store):,} | Dev QA: {len(dev_store):,}", flush=True)

    model = VQATrainingModelL336(cfg, clip_l336).to(device)
    if cfg["prior_bias_init"]:
        init_prior_bias_from_compact(
            model.head.out_linear, train_store.target_idx_np, train_store.target_val_np, cfg["vocab_size"]
        )

    bs = cfg["batch_size"]
    if train_store.use_spatial:
        steps_per_epoch = sum((len(q_pos) + bs - 1) // bs for *_, q_pos in train_store.chunks)
    else:
        steps_per_epoch = (len(train_store) + bs - 1) // bs

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, steps_per_epoch)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_trainable:,} | Steps/epoch: {steps_per_epoch:,} | bs={bs} | AMP=bf16", flush=True)

    start_epoch = 1
    best_dev_acc = -1.0
    history = []
    if latest_path.exists() and not force:
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        if ck.get("scheduler") is not None:
            scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_dev_acc = ck["best_dev_acc"]
        history = ck["history"]
        print(f"  [Resumed] from epoch {ck['epoch']} (best dev={best_dev_acc:.2f}%)", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t_total0 = time.perf_counter()

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        t_ep0 = time.perf_counter()
        model.train()
        rng = np.random.default_rng(SEED + epoch * 1009)
        ep_loss_sum = 0.0
        ep_n = 0

        if train_store.use_spatial:
            chunk_order = rng.permutation(len(train_store.chunks))
            for ci_idx, ci in enumerate(chunk_order, 1):
                _, c_start, _, c_path, q_pos_np = train_store.chunks[int(ci)]
                vis_chunk = torch.as_tensor(np.load(c_path), device=device, dtype=torch.bfloat16)
                perm_q = rng.permutation(q_pos_np)
                q_pos_gpu = torch.as_tensor(perm_q, device=device, dtype=torch.long)

                for start in range(0, len(q_pos_gpu), bs):
                    idx_g = q_pos_gpu[start : start + bs]
                    v_in = vis_chunk[train_store.img_slots[idx_g] - c_start]
                    t_h10, q_clip = text_prefix(train_store.tokens_32[idx_g], train_store.eos_idx[idx_g])
                    targets = scatter_batch_targets(train_store.target_idx[idx_g], train_store.target_val[idx_g], cfg["vocab_size"])

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(v_in, t_h10, q_clip, train_store.eos_idx[idx_g]).float()
                        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / logits.size(0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    optimizer.step()
                    scheduler.step()

                    ep_loss_sum += float(loss.item()) * logits.size(0)
                    ep_n += logits.size(0)
                del vis_chunk
                if ci_idx in (5, 10, 15, len(chunk_order)):
                    print(
                        f"    [Ep {epoch}/{cfg['epochs']}] chunk {ci_idx:2d}/{len(chunk_order)} | "
                        f"loss={ep_loss_sum/max(1,ep_n):.4f} | elapsed={time.perf_counter()-t_ep0:.0f}s",
                        flush=True,
                    )
        else:
            perm = torch.as_tensor(rng.permutation(len(train_store)), device=device, dtype=torch.long)
            for start in range(0, len(perm), bs):
                idx_g = perm[start : start + bs]
                v_in = train_store.vis_cls_all[train_store.img_slots[idx_g]]
                t_h10, q_clip = text_prefix(train_store.tokens_32[idx_g], train_store.eos_idx[idx_g])
                targets = scatter_batch_targets(train_store.target_idx[idx_g], train_store.target_val[idx_g], cfg["vocab_size"])

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(v_in, t_h10, q_clip, train_store.eos_idx[idx_g]).float()
                    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / logits.size(0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()

                ep_loss_sum += float(loss.item()) * logits.size(0)
                ep_n += logits.size(0)

        train_loss = ep_loss_sum / max(1, ep_n)
        dev_loss, dev_acc = evaluate_dev(model, text_prefix, dev_store, batch_size=256)
        ep_sec = time.perf_counter() - t_ep0
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        g_temp = float(model.cross_attn.log_ground_temp.exp().clamp(10.0, 60.0).item()) if model.cross_attn is not None else 0.0

        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_loss,
            "dev_vqa_accuracy": dev_acc,
            "epoch_sec": ep_sec,
            "peak_vram_gib": peak_gib,
            "ground_temp": g_temp,
        }
        history.append(rec)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        is_best = dev_acc > best_dev_acc
        if is_best:
            best_dev_acc = dev_acc
            torch.save(
                {
                    "variant": variant,
                    "cfg": cfg,
                    "epoch": epoch,
                    "dev_vqa_accuracy": dev_acc,
                    "trainable_params": n_trainable,
                    "peak_vram_gib": peak_gib,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                best_path,
            )

        torch.save(
            {
                "epoch": epoch,
                "best_dev_acc": best_dev_acc,
                "history": history,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            latest_path,
        )
        star = " ★ BEST" if is_best else ""
        t_str = f" | temp={g_temp:.1f}" if g_temp > 0 else ""
        print(
            f"  [Epoch {epoch}/{cfg['epochs']}] train_loss={train_loss:.4f} | dev_loss={dev_loss:.4f} | "
            f"dev_VQA={dev_acc:.2f}% | {ep_sec:.1f}s | peak={peak_gib:.2f}GiB{t_str}{star}",
            flush=True,
        )

    tot_min = (time.perf_counter() - t_total0) / 60.0
    print(f"[Done {variant}] Best dev VQA Accuracy = {best_dev_acc:.2f}% in {tot_min:.1f} min", flush=True)
    del model, optimizer, scheduler, train_store, dev_store
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=L336_VARIANT_ORDER)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    clip_l336 = load_clip_l336_offline()  # Keep base weights on CPU; only move TextPrefix to GPU in bf16!
    text_prefix = TextPrefixFrozenL336(clip_l336).to(device, dtype=torch.bfloat16).eval()

    for v in args.variants:
        train_one_variant(v, clip_l336, text_prefix, device, force=args.force)


if __name__ == "__main__":
    main()
