"""Preflight verification + one-time frozen prefix feature extraction for fast, exact training."""

import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import (
    CACHE_DIR,
    CLIP_MEAN,
    CLIP_STD,
    DATA_DIR,
    MAX_TEXT_LEN,
    SPLIT_LAYER,
)
from models import TextSuffix, VisionSuffix, load_clip_offline, load_tokenizer
from vqa_scoring import (
    build_same_question_pairs,
    build_vocabulary_from_train,
    normalize_vqa_answer,
    prepare_soft_targets,
)


def preprocess_center_crop_batch(arr_batch: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert uint8 [B, 240, 240, 3] -> center 224x224 normalized float32 [B, 3, 224, 224]."""
    crop = arr_batch[:, 8:232, 8:232, :]
    x = torch.from_numpy(np.ascontiguousarray(crop)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def run_preflight(clip, mm, id_to_row, df_train, tokenizer, device):
    """Verify split-prefix parity (layer-10 cache + suffix == full CLIP forward) & GPU memory."""
    print("[Preflight] Checking exact numerical parity of split-at-layer-10 CLIP towers...", flush=True)
    sample_rows = df_train.iloc[:8]
    img_rows = [id_to_row[int(i)] for i in sample_rows["id_image"].tolist()]
    pixels = preprocess_center_crop_batch(mm[img_rows], device)
    tokens_77 = tokenizer(sample_rows["question"].tolist()).to(device)
    tokens_32 = tokens_77[:, :MAX_TEXT_LEN]
    eos_idx = tokens_32.argmax(dim=-1)

    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        full_v = F.normalize(clip.encode_image(pixels).float(), dim=-1)
        full_t = F.normalize(clip.encode_text(tokens_77).float(), dim=-1)
        torch.cuda.synchronize(device)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # Vision split check
        vx = clip.visual._embeds(pixels)
        for blk in clip.visual.transformer.resblocks[:SPLIT_LAYER]:
            vx = blk(vx)
        vis_suffix = VisionSuffix(clip, unfreeze_blocks=0, unfreeze_norm_proj=False, feat_drop=0.0).to(device).eval()
        split_v, split_v_tokens = vis_suffix(vx)

        # Text split check
        tx = clip.token_embedding(tokens_32) + clip.positional_embedding[:MAX_TEXT_LEN]
        mask_32 = clip.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].to(device)
        for blk in clip.transformer.resblocks[:SPLIT_LAYER]:
            tx = blk(tx, attn_mask=mask_32)
        txt_suffix = TextSuffix(clip, unfreeze_blocks=0, unfreeze_norm_proj=False).to(device).eval()
        split_t, split_t_tokens = txt_suffix(tx, eos_idx, return_tokens=True)

        v_diff = float((full_v - split_v).abs().max().item())
        t_diff = float((full_t - split_t).abs().max().item())
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    print(
        f"[Preflight] Vision max_abs_diff={v_diff:.2e} | Text max_abs_diff={t_diff:.2e} | "
        f"v_tokens={tuple(split_v_tokens.shape)} | t_tokens={tuple(split_t_tokens.shape)} | "
        f"8-sample infer={infer_ms:.1f}ms | peak={peak_mib:.1f} MiB",
        flush=True,
    )
    assert v_diff < 1e-4, f"Vision split mismatch: {v_diff}"
    assert t_diff < 1e-4, f"Text split mismatch: {t_diff}"

    # Verify gradient flow on unfrozen Vision & Text suffixes
    vis_train = VisionSuffix(clip, unfreeze_blocks=2, unfreeze_norm_proj=True).to(device).train()
    txt_train = TextSuffix(clip, unfreeze_blocks=2, unfreeze_norm_proj=True).to(device).train()
    vg, vt = vis_train(vx.detach().clone())
    qg, tt = txt_train(tx.detach().clone(), eos_idx, return_tokens=True)
    loss = (vg * qg).sum() + vt.mean() + tt.mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in vis_train.parameters() if p.requires_grad)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in txt_train.parameters() if p.requires_grad)

    return {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "vision_split_max_abs_diff": v_diff,
        "text_split_max_abs_diff": t_diff,
        "preflight_infer_8_ms": infer_ms,
        "preflight_peak_mib": peak_mib,
        "gradient_flow_verified": True,
    }


@torch.inference_mode()
def extract_split_features(split_name: str, df: pd.DataFrame, clip, mm, id_to_row, tokenizer, device):
    t0 = time.perf_counter()
    unique_imgs = sorted(df["id_image"].unique().tolist())
    img_id_to_slot = {int(img_id): slot for slot, img_id in enumerate(unique_imgs)}
    img_slots = np.array([img_id_to_slot[int(i)] for i in df["id_image"].tolist()], dtype=np.int32)

    # 1. Visual features (unique images only!)
    vis_h10_list = []
    vis_global_list = []
    bs_img = 64
    for start in range(0, len(unique_imgs), bs_img):
        batch_ids = unique_imgs[start : start + bs_img]
        mm_rows = [id_to_row[int(i)] for i in batch_ids]
        pixels = preprocess_center_crop_batch(mm[mm_rows], device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            x = clip.visual._embeds(pixels)
            for blk in clip.visual.transformer.resblocks[:SPLIT_LAYER]:
                x = blk(x)
            vis_h10_list.append(x.half().cpu().numpy())

            y = x
            for blk in clip.visual.transformer.resblocks[SPLIT_LAYER:]:
                y = blk(y)
            y = clip.visual.ln_post(y)
            pooled = (y[:, 0] @ clip.visual.proj).float()
            vis_global_list.append(F.normalize(pooled, dim=-1).half().cpu().numpy())

    vis_h10 = np.concatenate(vis_h10_list, axis=0)      # [N_img, 50, 768] fp16
    vis_global = np.concatenate(vis_global_list, axis=0)  # [N_img, 512] fp16

    # 2. Text features (length-32 exact causal prefix)
    tokens_77 = tokenizer(df["question"].tolist())
    tokens_32 = tokens_77[:, :MAX_TEXT_LEN].contiguous()
    eos_all = tokens_32.argmax(dim=-1).numpy().astype(np.int64)
    assert int(eos_all.max()) < MAX_TEXT_LEN, f"Truncation detected in {split_name}: max_eos={eos_all.max()}"

    mask_32 = clip.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].to(device)
    pos_32 = clip.positional_embedding[:MAX_TEXT_LEN].to(device)
    txt_h10_list = []
    txt_global_list = []
    bs_txt = 256
    for start in range(0, len(df), bs_txt):
        tok_b = tokens_32[start : start + bs_txt].to(device)
        eos_b = torch.as_tensor(eos_all[start : start + bs_txt], device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            x = clip.token_embedding(tok_b) + pos_32.to(clip.token_embedding.weight.dtype)
            for blk in clip.transformer.resblocks[:SPLIT_LAYER]:
                x = blk(x, attn_mask=mask_32)
            txt_h10_list.append(x.half().cpu().numpy())

            y = x
            for blk in clip.transformer.resblocks[SPLIT_LAYER:]:
                y = blk(y, attn_mask=mask_32)
            y = clip.ln_final(y)
            pooled = (y[torch.arange(y.size(0), device=device), eos_b] @ clip.text_projection).float()
            txt_global_list.append(F.normalize(pooled, dim=-1).half().cpu().numpy())

    txt_h10 = np.concatenate(txt_h10_list, axis=0)      # [N_qa, 32, 512] fp16
    txt_global = np.concatenate(txt_global_list, axis=0)  # [N_qa, 512] fp16

    np.save(CACHE_DIR / f"vis_h10_{split_name}.npy", vis_h10)
    np.save(CACHE_DIR / f"vis_global_{split_name}.npy", vis_global)
    np.save(CACHE_DIR / f"img_slots_{split_name}.npy", img_slots)
    np.save(CACHE_DIR / f"txt_h10_{split_name}.npy", txt_h10)
    np.save(CACHE_DIR / f"txt_global_{split_name}.npy", txt_global)
    np.save(CACHE_DIR / f"txt_eos_{split_name}.npy", eos_all)
    np.save(CACHE_DIR / f"txt_tokens_{split_name}.npy", tokens_32.numpy().astype(np.int32))

    elapsed = time.perf_counter() - t0
    print(
        f"[Cache] {split_name:5s}: {len(unique_imgs):,} imgs, {len(df):,} QA | "
        f"vis_h10={vis_h10.nbytes/1e6:.1f}MB, txt_h10={txt_h10.nbytes/1e6:.1f}MB | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "images": len(unique_imgs),
        "questions": len(df),
        "max_eos_idx": int(eos_all.max()),
        "truncated": 0,
        "extract_seconds": elapsed,
    }


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."

    df_train = pd.read_parquet(DATA_DIR / "train.parquet")
    df_val = pd.read_parquet(DATA_DIR / "val.parquet")
    df_test = pd.read_parquet(DATA_DIR / "test.parquet")

    # Strict image-disjointness assertion
    s_tr = set(df_train["id_image"].unique())
    s_va = set(df_val["id_image"].unique())
    s_te = set(df_test["id_image"].unique())
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0, "Image overlap detected!"
    print(f"[Data] Strictly image-disjoint splits verified: train={len(s_tr)}, val={len(s_va)}, test={len(s_te)} images.", flush=True)

    with (DATA_DIR / "image_memmap_index.json").open("r", encoding="utf-8") as f:
        mm_meta = json.load(f)
    id_to_row = {int(k): int(v) for k, v in mm_meta["id_to_row"].items()}
    mm = np.memmap(DATA_DIR / "images_240.npy", dtype=np.uint8, mode="r", shape=tuple(mm_meta["shape"]))

    clip = load_clip_offline().to(device)
    tokenizer = load_tokenizer()

    preflight_report = run_preflight(clip, mm, id_to_row, df_train, tokenizer, device)

    split_stats = {}
    for split_name, df in (("train", df_train), ("val", df_val), ("test", df_test)):
        split_stats[split_name] = extract_split_features(split_name, df, clip, mm, id_to_row, tokenizer, device)

    # Build official Top-1000 & Top-3000 vocabularies (strictly from train split all-10 votes)
    vocab_stats = {}
    for vocab_size in (1000, 3000):
        vocab = build_vocabulary_from_train(df_train["answers"], vocab_size)
        with (CACHE_DIR / f"vocab_{vocab_size}.json").open("w", encoding="utf-8") as f:
            json.dump(vocab, f, indent=2, ensure_ascii=False)

        v_info = {"vocab_size": vocab_size}
        for split_name, df in (("train", df_train), ("val", df_val), ("test", df_test)):
            sparse, oracle_any = prepare_soft_targets(df["answers"], vocab, training=split_name == "train")
            covered = sum(1 for entries in sparse if entries)
            fixed_oracle = np.mean([max((t for _, t in entries), default=0) for entries in sparse]) * 10.0
            any_oracle = float(oracle_any.mean()) * 10.0
            v_info[split_name] = {
                "questions": len(df),
                "covered_questions": covered,
                "coverage_pct": 100.0 * covered / len(df),
                "fixed_vocab_oracle_pct": float(fixed_oracle),
                "all_human_oracle_pct": any_oracle,
                "vocab_cost_pp": any_oracle - float(fixed_oracle),
            }
            # Save sparse targets for fast loading during training
            with (CACHE_DIR / f"targets_{vocab_size}_{split_name}.json").open("w", encoding="utf-8") as f:
                json.dump(sparse, f, separators=(",", ":"))
        vocab_stats[str(vocab_size)] = v_info
        print(
            f"[Vocab {vocab_size}] train cov={v_info['train']['coverage_pct']:.2f}% ({v_info['train']['covered_questions']:,}) | "
            f"test oracle={v_info['test']['fixed_vocab_oracle_pct']:.2f}% / {v_info['test']['all_human_oracle_pct']:.2f}% "
            f"(cost={v_info['test']['vocab_cost_pp']:.2f} pp)",
            flush=True,
        )

    # Save test same-question-different-image pairs
    test_records = df_test.to_dict(orient="records")
    test_pairs = build_same_question_pairs(test_records)
    with (CACHE_DIR / "test_pairs.json").open("w", encoding="utf-8") as f:
        json.dump(test_pairs, f)
    print(f"[Pairs] Built {len(test_pairs)} canonical same-question different-image opposite-answer test pairs.", flush=True)

    meta = {
        "preflight": preflight_report,
        "splits": split_stats,
        "vocabularies": vocab_stats,
        "test_pairs": len(test_pairs),
    }
    with (CACHE_DIR / "cache_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("[Done] Cache and preflight saved to", CACHE_DIR, flush=True)


if __name__ == "__main__":
    main()
