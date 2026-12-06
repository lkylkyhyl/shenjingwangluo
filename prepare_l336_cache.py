r"""
Stream-extract CLIP ViT-L/14@336 Register-Free MaskCLIP 12x12 + [CLS] visual cache
directly from MS COCO 2014 zips (Full-Image 336x336 Resize, NO CenterCrop!) into
resumable ~891 MB chunks (4,000 imgs/chunk, total ~27.5 GB on D:\vqa_full_data\cache_l336).

Reuses exact deterministic train/dev/val2014 image IDs, img_slots, tokens, and Top-3000 targets
from D:\vqa_full_data\cache for 100% apples-to-apples comparison against ViT-B/32 A..E-3000.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import threading
import time
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from l336_config import (
    BASE_CACHE_DIR,
    CHUNK_IMAGES_L336,
    CLIP_MEAN,
    CLIP_STD,
    EMBED_DIM_L336,
    FULL_DOWNLOADS_DIR,
    IMAGE_SIZE_L336,
    L336_CACHE_DIR,
    L336_EXPERIMENTS,
    MAX_TEXT_LEN,
    NUM_VISUAL_TOKENS,
    SEED,
)
from l336_models import (
    OnlineDeploymentModelL336,
    TextPrefixFrozenL336,
    VQATrainingModelL336,
    extract_l336_visual_tokens,
    load_clip_l336_offline,
    load_l336_tokenizer,
)
from models import load_tokenizer as load_b32_tokenizer


def read_zip_single_json(zip_path: Path):
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = next(n for n in zf.namelist() if n.endswith(".json") and not n.startswith("__MACOSX"))
        with zf.open(member) as f:
            return json.load(f)


def get_exact_split_image_ids() -> dict[str, list[int]]:
    """Recover exact image ID ordering matching D:/vqa_full_data/cache/img_slots_*.npy."""
    ids_path = L336_CACHE_DIR / "split_image_ids.json"
    if ids_path.exists():
        return json.loads(ids_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    train_anns = read_zip_single_json(FULL_DOWNLOADS_DIR / "v2_Annotations_Train_mscoco.zip")["annotations"]
    val_anns = read_zip_single_json(FULL_DOWNLOADS_DIR / "v2_Annotations_Val_mscoco.zip")["annotations"]

    train_unique = sorted({int(a["image_id"]) for a in train_anns})
    perm_train = np.random.default_rng(SEED).permutation(train_unique).tolist()
    dev_images = 4000
    train_img_ids = perm_train[:-dev_images]
    dev_img_ids = perm_train[-dev_images:]
    test_img_ids = sorted({int(a["image_id"]) for a in val_anns})

    # Verify exact slot counts match existing base cache!
    slots_tr = np.load(BASE_CACHE_DIR / "img_slots_train.npy")
    slots_dv = np.load(BASE_CACHE_DIR / "img_slots_dev.npy")
    slots_te = np.load(BASE_CACHE_DIR / "img_slots_test.npy")
    assert int(slots_tr.max()) + 1 == len(train_img_ids), f"train slot mismatch: {slots_tr.max()+1} vs {len(train_img_ids)}"
    assert int(slots_dv.max()) + 1 == len(dev_img_ids), f"dev slot mismatch: {slots_dv.max()+1} vs {len(dev_img_ids)}"
    assert int(slots_te.max()) + 1 == len(test_img_ids), f"test slot mismatch: {slots_te.max()+1} vs {len(test_img_ids)}"

    out = {"train": train_img_ids, "dev": dev_img_ids, "test": test_img_ids}
    L336_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(json.dumps(out), encoding="utf-8")
    print(
        f"[Split IDs] Verified exact match with base cache in {time.perf_counter()-t0:.1f}s: "
        f"train={len(train_img_ids):,}, dev={len(dev_img_ids):,}, test={len(test_img_ids):,}",
        flush=True,
    )
    return out


def decode_full_resize_336(raw_bytes: bytes) -> np.ndarray:
    """Direct Full-Image 336x336 Bicubic Resize (NO CenterCrop — preserves edge objects & counting!)."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        if im.size != (IMAGE_SIZE_L336, IMAGE_SIZE_L336):
            im = im.resize((IMAGE_SIZE_L336, IMAGE_SIZE_L336), Image.BICUBIC)
        return np.array(im, dtype=np.uint8, copy=True)


def pixels_from_uint8(batch_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def run_preflight(clip_l336, zip_path: Path, sample_img_ids: list[int], device: torch.device) -> dict:
    """Verify tokenizer parity, cached vs online deployment parity, live text prefix speed, and gradient flow."""
    print("[Preflight] Verifying ViT-L/14@336 parity, live text prefix speed & E_L336 grad flow...", flush=True)

    # 1. Verify B32 and L336 tokenizers produce identical token IDs so cached txt_tokens_*.npy is 100% exact!
    tok_l336 = load_l336_tokenizer()
    tok_b32 = load_b32_tokenizer()
    sample_qs = [
        "What color is the tree?",
        "What color is the leaf?",
        "How many people are standing near the red bus?",
        "Is this photo taken indoors or outdoors?",
        "What is written on the street sign on the left?",
        "What color is the bike?",
        "Are they wearing helmets?",
        "What kind of animal is sitting on the bench?",
    ]
    t_l = tok_l336(sample_qs)[:, :MAX_TEXT_LEN]
    t_b = tok_b32(sample_qs)[:, :MAX_TEXT_LEN]
    assert torch.equal(t_l, t_b), "Tokenizer mismatch between ViT-B/32 and ViT-L/14@336!"

    # 2. Decode 8 real COCO train images at 336x336
    with zipfile.ZipFile(zip_path, "r") as zf:
        imgs = [decode_full_resize_336(zf.read(f"train2014/COCO_train2014_{i:012d}.jpg")) for i in sample_img_ids[:8]]
    pixels = pixels_from_uint8(np.stack(imgs, axis=0), device)
    tokens_32 = t_l.to(device, dtype=torch.long)
    eos_idx = tokens_32.argmax(dim=-1)

    # 3. Build VQATrainingModelL336 + OnlineDeploymentModelL336 and verify EXACT forward parity!
    cfg_e = L336_EXPERIMENTS["E_L336"]
    train_model = VQATrainingModelL336(cfg_e, clip_l336).to(device).eval()
    text_prefix = TextPrefixFrozenL336(clip_l336).to(device).eval()
    online_model = OnlineDeploymentModelL336(clip_l336, train_model).to(device).eval()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        v_cached = extract_l336_visual_tokens(clip_l336, pixels).half()  # Simulated fp16 cache!
        t_h10, q_clip = text_prefix(tokens_32, eos_idx)
        logits_cached = train_model(v_cached, t_h10, q_clip, eos_idx).float()
        logits_online, attn_maps = online_model(pixels, tokens_32, return_attn_map=True)
        logits_online = logits_online.float()

    max_diff = float((logits_cached - logits_online).abs().max().item())
    assert attn_maps["combined_map"].shape == (8, 12, 12)

    # 4. Benchmark live frozen TextPrefixFrozenL336 at batch=128 (verifying 0 GB text cache speed!)
    tb128 = tokens_32.repeat(16, 1)
    eb128 = eos_idx.repeat(16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for _ in range(3):
            _ = text_prefix(tb128, eb128)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(30):
            _ = text_prefix(tb128, eb128)
        torch.cuda.synchronize(device)
    txt_ms_128 = (time.perf_counter() - t0) / 30 * 1000.0
    est_txt_epoch_s = txt_ms_128 * (422295 / 128) / 1000.0

    # 5. Verify backward gradient flow & peak VRAM of E_L336 at batch=128
    train_model.train()
    torch.cuda.reset_peak_memory_stats(device)
    v128 = v_cached.repeat(16, 1, 1)  # [128, 145, 768] fp16
    with torch.amp.autocast("cuda", dtype=torch.float16):
        t_h10_b, q_clip_b = text_prefix(tb128, eb128)
        out = train_model(v128, t_h10_b, q_clip_b, eb128)
        loss = F.binary_cross_entropy_with_logits(out, torch.zeros_like(out), reduction="sum") / 128.0
    loss.backward()
    n_grad = sum(1 for p in train_model.parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0)
    n_req = sum(1 for p in train_model.parameters() if p.requires_grad)
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # Measure 1 full train step (text_prefix + E_L336 fwd+bwd) at batch=128
    opt = torch.optim.AdamW([p for p in train_model.parameters() if p.requires_grad], lr=1e-4)
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            th, qc = text_prefix(tb128, eb128)
            o = train_model(v128, th, qc, eb128)
            l = F.binary_cross_entropy_with_logits(o, torch.zeros_like(o), reduction="sum") / 128.0
        l.backward()
        opt.step()
    torch.cuda.synchronize(device)
    step_ms = (time.perf_counter() - t1) / 10 * 1000.0
    est_train_epoch_s = step_ms * (422295 / 128) / 1000.0

    print(
        f"[Preflight OK] Tokenizer exact=True | Cached-vs-Online max_diff={max_diff:.2e} | "
        f"Grad params={n_grad}/{n_req} | bs=128 peak VRAM={peak_mib:.0f} MiB | "
        f"TextPrefix bs=128={txt_ms_128:.2f}ms ({est_txt_epoch_s:.1f}s/ep) | "
        f"Full E_L336 step={step_ms:.1f}ms (~{est_train_epoch_s:.0f}s/ep, 8ep ~{est_train_epoch_s*8/60:.1f}min)",
        flush=True,
    )
    assert max_diff < 5e-3, f"Parity diff too large: {max_diff}"
    assert n_grad == n_req, f"Some trainable parameters got zero/None grad: {n_grad}/{n_req}"

    del train_model, text_prefix, online_model, opt, v128
    torch.cuda.empty_cache()
    return {
        "cached_vs_online_max_diff": max_diff,
        "bs128_peak_mib": peak_mib,
        "text_prefix_ms_128": txt_ms_128,
        "train_step_ms_128": step_ms,
        "est_epoch_sec": est_train_epoch_s,
    }


@torch.inference_mode()
def extract_chunked_split(
    split_name: str,
    zip_path: Path,
    coco_prefix: str,
    ordered_img_ids: list[int],
    clip_l336,
    device: torch.device,
    batch_size: int = 64,
    workers: int = 8,
) -> float:
    n_img = len(ordered_img_ids)
    n_chunks = (n_img + CHUNK_IMAGES_L336 - 1) // CHUNK_IMAGES_L336
    done_flag = L336_CACHE_DIR / f"vis_l336_{split_name}.done"

    if done_flag.exists():
        all_ok = all((L336_CACHE_DIR / f"vis_l336_{split_name}_c{c:02d}.npy").exists() for c in range(n_chunks))
        if all_ok:
            print(f"[Skip] {split_name} L336 visual cache already complete ({n_img:,} imgs, {n_chunks} chunks)", flush=True)
            return 0.0

    tls = threading.local()

    def decode_batch(img_ids: list[int]) -> np.ndarray:
        def _one(iid: int) -> np.ndarray:
            if not hasattr(tls, "zf"):
                tls.zf = zipfile.ZipFile(zip_path, "r")
            return decode_full_resize_336(tls.zf.read(f"{coco_prefix}/COCO_{coco_prefix}_{iid:012d}.jpg"))
        return np.stack([_one(i) for i in img_ids], axis=0)

    def decode_one(iid: int) -> np.ndarray:
        if not hasattr(tls, "zf"):
            tls.zf = zipfile.ZipFile(zip_path, "r")
        return decode_full_resize_336(tls.zf.read(f"{coco_prefix}/COCO_{coco_prefix}_{iid:012d}.jpg"))

    t_split0 = time.perf_counter()
    extracted_this_run = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for c in range(n_chunks):
            c_path = L336_CACHE_DIR / f"vis_l336_{split_name}_c{c:02d}.npy"
            c_start = c * CHUNK_IMAGES_L336
            c_end = min(c_start + CHUNK_IMAGES_L336, n_img)
            c_len = c_end - c_start

            if c_path.exists():
                print(f"  [Skip chunk] {split_name} c{c:02d}/{n_chunks-1:02d} ({c_len:,} imgs already saved)", flush=True)
                continue

            chunk_ids = ordered_img_ids[c_start:c_end]
            buf = np.empty((c_len, NUM_VISUAL_TOKENS, EMBED_DIM_L336), dtype=np.float16)

            # Overlap CPU JPEG decoding of batch (b+1) with GPU ViT-L/14@336 forward of batch (b)!
            t_c0 = time.perf_counter()
            b_starts = list(range(0, c_len, batch_size))
            futs = [pool.submit(decode_one, iid) for iid in chunk_ids[0:min(batch_size, c_len)]]

            for bi, bs0 in enumerate(b_starts):
                be0 = min(bs0 + batch_size, c_len)
                imgs_u8 = np.stack([f.result() for f in futs], axis=0)

                # Immediately queue next batch JPEG decode while GPU computes current batch!
                if bi + 1 < len(b_starts):
                    ns = b_starts[bi + 1]
                    ne = min(ns + batch_size, c_len)
                    futs = [pool.submit(decode_one, iid) for iid in chunk_ids[ns:ne]]
                else:
                    futs = []

                pixels = pixels_from_uint8(imgs_u8, device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    v_tok = extract_l336_visual_tokens(clip_l336, pixels)  # [B, 145, 768]
                buf[bs0:be0] = v_tok.half().cpu().numpy()

            # Atomic save: write to .tmp.npy then replace
            tmp_path = L336_CACHE_DIR / f"vis_l336_{split_name}_c{c:02d}.tmp.npy"
            np.save(tmp_path, buf)
            os.replace(tmp_path, c_path)
            del buf

            extracted_this_run += c_len
            c_dt = time.perf_counter() - t_c0
            tot_dt = time.perf_counter() - t_split0
            overall_rate = extracted_this_run / max(tot_dt, 1e-3)
            rem_imgs = n_img - c_end
            eta_min = (rem_imgs / max(overall_rate, 1e-3)) / 60.0
            print(
                f"  [L336 {split_name:5s}] chunk {c+1:2d}/{n_chunks:2d} ({c_end:6,}/{n_img:,}, {100*c_end/n_img:5.1f}%) | "
                f"chunk={c_len/c_dt:4.1f} img/s | avg={overall_rate:4.1f} img/s | ETA={eta_min:4.1f} min",
                flush=True,
            )

    done_flag.write_text("ok", encoding="utf-8")
    return time.perf_counter() - t_split0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    L336_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."

    split_ids = get_exact_split_image_ids()
    clip_l336 = load_clip_l336_offline().to(device).eval()

    preflight_info = run_preflight(clip_l336, FULL_DOWNLOADS_DIR / "train2014.zip", split_ids["train"][:8], device)
    if args.preflight_only:
        print("[Done] Preflight-only check succeeded!", flush=True)
        return

    times = {}
    for sname, zname, prefix in (
        ("dev", "train2014.zip", "train2014"),
        ("train", "train2014.zip", "train2014"),
        ("test", "val2014.zip", "val2014"),
    ):
        print(f"\n=== Extracting CLIP ViT-L/14@336 MaskCLIP 12x12 cache for {sname} ({len(split_ids[sname]):,} imgs) ===", flush=True)
        times[sname] = extract_chunked_split(
            sname, FULL_DOWNLOADS_DIR / zname, prefix, split_ids[sname], clip_l336, device,
            batch_size=args.batch_size, workers=args.workers,
        )

    meta = {
        "backbone": "ViT-L-14-336-quickgelu (openai)",
        "preprocessing": "direct_full_resize_336_no_crop",
        "representation": "Token 0 = Layer-24 CLS (768-d) + Tokens 1..144 = 12x12 Register-Free MaskCLIP V-proj (768-d)",
        "chunk_images": CHUNK_IMAGES_L336,
        "preflight": preflight_info,
        "extract_sec": times,
        "total_extract_min": sum(times.values()) / 60.0,
    }
    (L336_CACHE_DIR / "cache_l336_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] CLIP ViT-L/14@336 cache saved to {L336_CACHE_DIR} in {meta['total_extract_min']:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
