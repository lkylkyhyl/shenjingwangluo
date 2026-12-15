"""
Build full VQA v2 splits, official vocabularies (1000 & 3000), compact sparse targets,
and stream-extract CLIP layer-10 visual features directly from COCO 2014 zips without unzipping.
"""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import threading
import time
import zipfile

import numpy as np
from numpy.lib.format import open_memmap
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from full_config import (
    CHUNK_IMAGES,
    CLIP_MEAN,
    CLIP_STD,
    DEV_IMAGES,
    FULL_CACHE_DIR,
    FULL_DOWNLOADS_DIR,
    MAX_TEXT_LEN,
    SEED,
    SMALL_TEST_IDS,
    ASSETS_DIR,
    SPLIT_LAYER,
)
from models import TextSuffix, VisionSuffix, load_clip_offline, load_tokenizer
from vqa_io import read_zip_single_json
from vqa_scoring import (
    SCORE_TENTHS,
    build_vocabulary_from_train,
    normalize_vqa_answer,
    training_answer_counts,
    evaluation_answer_counts,
)


def load_vqa_split_records(q_zip: Path, a_zip: Path) -> list[dict]:
    t0 = time.perf_counter()
    q_data = read_zip_single_json(q_zip)["questions"]
    a_data = read_zip_single_json(a_zip)["annotations"]
    q_map = {int(q["question_id"]): q for q in q_data}
    records = []
    for ann in a_data:
        qid = int(ann["question_id"])
        q = q_map[qid]
        assert int(q["image_id"]) == int(ann["image_id"])
        ans_list = [item["answer"] for item in ann["answers"]]
        assert len(ans_list) == 10
        records.append({
            "question_id": qid,
            "image_id": int(ann["image_id"]),
            "question": q["question"],
            "question_type": ann["question_type"],
            "answer_type": ann["answer_type"],
            "reference": ann["multiple_choice_answer"],
            "answers": ans_list,
        })
    records.sort(key=lambda r: r["question_id"])
    print(f"[Parsed] {q_zip.name}: {len(records):,} QA pairs in {time.perf_counter()-t0:.1f}s", flush=True)
    return records


def build_compact_targets(records: list[dict], vocab: list[str], out_prefix: Path, *, training: bool) -> dict:
    """
    Store sparse soft targets as compact [N, 10] int16 indices + [N, 10] uint8 tenths (0..10).
    Uses only ~12 MB for 422k questions instead of 1.27 GB dense!
    """
    ans2idx = {a: i for i, a in enumerate(vocab)}
    if any(normalize_vqa_answer(a) != a for a in vocab):
        raise ValueError("Compact scores require a canonical vocabulary")
    n = len(records)
    idx_arr = np.full((n, 10), -1, dtype=np.int16)
    val_arr = np.zeros((n, 10), dtype=np.uint8)
    oracle_fixed = np.zeros(n, dtype=np.uint8)
    oracle_any = np.zeros(n, dtype=np.uint8)
    covered = 0

    for i, rec in enumerate(records):
        counts = (training_answer_counts if training else evaluation_answer_counts)(rec["answers"])
        if counts:
            oracle_any[i] = SCORE_TENTHS[min(max(counts.values()), 10)]
        col = 0
        best_fixed = 0
        for ans, cnt in counts.items():
            cid = ans2idx.get(ans)
            if cid is not None and col < 10:
                score = SCORE_TENTHS[min(cnt, 10)]
                idx_arr[i, col] = cid
                val_arr[i, col] = score
                if score > best_fixed:
                    best_fixed = score
                col += 1
        if col > 0:
            covered += 1
            oracle_fixed[i] = best_fixed

    np.save(out_prefix.with_name(out_prefix.name + "_idx.npy"), idx_arr)
    np.save(out_prefix.with_name(out_prefix.name + "_val.npy"), val_arr)
    fixed_pct = float(oracle_fixed.mean()) * 10.0
    any_pct = float(oracle_any.mean()) * 10.0
    return {
        "questions": n,
        "covered_questions": covered,
        "coverage_pct": 100.0 * covered / n,
        "fixed_vocab_oracle_pct": fixed_pct,
        "all_human_oracle_pct": any_pct,
        "vocab_cost_pp": any_pct - fixed_pct,
    }


def decode_center_crop_224(raw_bytes: bytes) -> np.ndarray:
    """CLIP official-style resize shortest side to 224 + center crop 224x224 RGB uint8."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w < h:
            new_w = 224
            new_h = max(224, int(round(h * 224.0 / w)))
        else:
            new_h = 224
            new_w = max(224, int(round(w * 224.0 / h)))
        if (w, h) != (new_w, new_h):
            im = im.resize((new_w, new_h), Image.BICUBIC)
        left = (new_w - 224) // 2
        top = (new_h - 224) // 2
        im = im.crop((left, top, left + 224, top + 224))
        return np.asarray(im, dtype=np.uint8)


def pixels_from_uint8(batch_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def run_preflight(clip, zip_path: Path, sample_img_ids: list[int], sample_questions: list[str], tokenizer, device):
    print("[Preflight] Checking split-at-layer-10 CLIP numerical parity on raw COCO zip images...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        imgs = [decode_center_crop_224(zf.read(f"train2014/COCO_train2014_{i:012d}.jpg")) for i in sample_img_ids]
    pixels = pixels_from_uint8(np.stack(imgs, axis=0), device)
    tokens_77 = tokenizer(sample_questions).to(device)
    tokens_32 = tokens_77[:, :MAX_TEXT_LEN]
    eos_idx = tokens_32.argmax(dim=-1)

    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        full_v = F.normalize(clip.encode_image(pixels).float(), dim=-1)
        full_t = F.normalize(clip.encode_text(tokens_77).float(), dim=-1)
        torch.cuda.synchronize(device)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        vx = clip.visual._embeds(pixels)
        for blk in clip.visual.transformer.resblocks[:SPLIT_LAYER]:
            vx = blk(vx)
        vis_suf = VisionSuffix(clip, unfreeze_blocks=0, unfreeze_norm_proj=False, feat_drop=0.0).to(device).eval()
        split_v, _ = vis_suf(vx)

        tx = clip.token_embedding(tokens_32) + clip.positional_embedding[:MAX_TEXT_LEN]
        mask_32 = clip.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].to(device)
        for blk in clip.transformer.resblocks[:SPLIT_LAYER]:
            tx = blk(tx, attn_mask=mask_32)
        txt_suf = TextSuffix(clip, unfreeze_blocks=0, unfreeze_norm_proj=False).to(device).eval()
        split_t = txt_suf(tx, eos_idx, return_tokens=False)

        v_diff = float((full_v - split_v).abs().max().item())
        t_diff = float((full_t - split_t).abs().max().item())
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    print(
        f"[Preflight] Vision diff={v_diff:.2e} | Text diff={t_diff:.2e} | 8-img infer={infer_ms:.1f}ms | peak={peak_mib:.1f} MiB",
        flush=True,
    )
    assert v_diff < 1e-4 and t_diff < 1e-4
    return {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "vision_split_max_abs_diff": v_diff,
        "text_split_max_abs_diff": t_diff,
        "preflight_infer_8_ms": infer_ms,
        "preflight_peak_mib": peak_mib,
    }


@torch.inference_mode()
def extract_visual_split_from_zip(
    split_name: str,
    zip_path: Path,
    coco_prefix: str,
    ordered_img_ids: list[int],
    clip,
    device: torch.device,
    batch_size: int = 128,
    workers: int = 6,
):
    h10_path = FULL_CACHE_DIR / f"vis_h10_{split_name}.npy"
    glob_path = FULL_CACHE_DIR / f"vis_global_{split_name}.npy"
    done_flag = FULL_CACHE_DIR / f"vis_{split_name}.done"

    if done_flag.exists() and h10_path.exists() and glob_path.exists():
        print(f"[Skip] Visual cache already complete for {split_name} ({len(ordered_img_ids):,} imgs)", flush=True)
        return 0.0

    n_img = len(ordered_img_ids)
    # Write directly to memmap .npy files so CPU RAM stays < 300 MB!
    h10_mm = open_memmap(h10_path, mode="w+", dtype=np.float16, shape=(n_img, 50, 768))
    glob_mm = open_memmap(glob_path, mode="w+", dtype=np.float16, shape=(n_img, 512))

    tls = threading.local()

    def decode_one(img_id: int) -> np.ndarray:
        if not hasattr(tls, "zf"):
            tls.zf = zipfile.ZipFile(zip_path, "r")
        member = f"{coco_prefix}/COCO_{coco_prefix}_{img_id:012d}.jpg"
        return decode_center_crop_224(tls.zf.read(member))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n_img, batch_size):
            end = min(start + batch_size, n_img)
            batch_ids = ordered_img_ids[start:end]
            imgs = list(pool.map(decode_one, batch_ids))
            pixels = pixels_from_uint8(np.stack(imgs, axis=0), device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x = clip.visual._embeds(pixels)
                for blk in clip.visual.transformer.resblocks[:SPLIT_LAYER]:
                    x = blk(x)
                h10_mm[start:end] = x.half().cpu().numpy()

                y = x
                for blk in clip.visual.transformer.resblocks[SPLIT_LAYER:]:
                    y = blk(y)
                y = clip.visual.ln_post(y)
                pooled = (y[:, 0] @ clip.visual.proj).float()
                glob_mm[start:end] = F.normalize(pooled, dim=-1).half().cpu().numpy()

            if (start // batch_size + 1) % 80 == 0 or end == n_img:
                elapsed = time.perf_counter() - t0
                rate = end / max(elapsed, 1e-3)
                print(
                    f"  [Vis {split_name:5s}] {end:6,}/{n_img:,} imgs ({100*end/n_img:5.1f}%) | "
                    f"{rate:.0f} img/s | {elapsed:.1f}s",
                    flush=True,
                )

    h10_mm.flush()
    glob_mm.flush()
    del h10_mm, glob_mm
    done_flag.write_text("ok", encoding="utf-8")
    return time.perf_counter() - t0


@torch.inference_mode()
def extract_text_split(split_name: str, records: list[dict], clip, tokenizer, device: torch.device, batch_size: int = 512):
    glob_path = FULL_CACHE_DIR / f"txt_global_{split_name}.npy"
    tok_path = FULL_CACHE_DIR / f"txt_tokens_{split_name}.npy"
    eos_path = FULL_CACHE_DIR / f"txt_eos_{split_name}.npy"
    done_flag = FULL_CACHE_DIR / f"txt_{split_name}.done"

    if done_flag.exists() and glob_path.exists() and tok_path.exists() and eos_path.exists():
        print(f"[Skip] Text cache already complete for {split_name} ({len(records):,} QA)", flush=True)
        return 0.0, 0

    t0 = time.perf_counter()
    questions = [r["question"] for r in records]
    n = len(questions)

    # Tokenize in chunks to keep RAM modest
    tokens_32 = np.zeros((n, MAX_TEXT_LEN), dtype=np.int32)
    eos_arr = np.zeros(n, dtype=np.int64)
    truncated = 0
    for start in range(0, n, 10000):
        end = min(start + 10000, n)
        t77 = tokenizer(questions[start:end])
        full_eos = t77.argmax(dim=-1)
        truncated += int((full_eos >= MAX_TEXT_LEN).sum().item())
        t32 = t77[:, :MAX_TEXT_LEN].clone()
        # If any rare question >= 32 tokens, put EOT (49407) at last slot so argmax is valid
        over = full_eos >= MAX_TEXT_LEN
        if over.any():
            t32[over, MAX_TEXT_LEN - 1] = 49407
        tokens_32[start:end] = t32.numpy().astype(np.int32)
        eos_arr[start:end] = t32.argmax(dim=-1).numpy().astype(np.int64)

    mask_32 = clip.attn_mask[:MAX_TEXT_LEN, :MAX_TEXT_LEN].to(device)
    pos_32 = clip.positional_embedding[:MAX_TEXT_LEN].to(device)
    txt_glob = np.zeros((n, 512), dtype=np.float16)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        tb = torch.as_tensor(tokens_32[start:end], device=device, dtype=torch.long)
        eb = torch.as_tensor(eos_arr[start:end], device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            x = clip.token_embedding(tb) + pos_32.to(clip.token_embedding.weight.dtype)
            for blk in clip.transformer.resblocks:
                x = blk(x, attn_mask=mask_32)
            x = clip.ln_final(x)
            pooled = (x[torch.arange(x.size(0), device=device), eb] @ clip.text_projection).float()
            txt_glob[start:end] = F.normalize(pooled, dim=-1).half().cpu().numpy()

    np.save(glob_path, txt_glob)
    np.save(tok_path, tokens_32)
    np.save(eos_path, eos_arr)
    done_flag.write_text("ok", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"  [Txt {split_name:5s}] {n:,} QA encoded in {elapsed:.1f}s (truncated={truncated})", flush=True)
    return elapsed, truncated


def main():
    FULL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."

    # 1. Load official train2014 & val2014 QA pairs
    train_all = load_vqa_split_records(
        FULL_DOWNLOADS_DIR / "v2_Questions_Train_mscoco.zip",
        FULL_DOWNLOADS_DIR / "v2_Annotations_Train_mscoco.zip",
    )
    val_all = load_vqa_split_records(
        FULL_DOWNLOADS_DIR / "v2_Questions_Val_mscoco.zip",
        FULL_DOWNLOADS_DIR / "v2_Annotations_Val_mscoco.zip",
    )

    # 2. Strictly image-disjoint split:
    #    train2014 shuffled by seed=42 -> first 78,783 images = train (shuffled so every 5000-img chunk is i.i.d.!),
    #    last 4,000 images = dev. All 40,504 val2014 images = held-out test!
    train_unique = sorted({r["image_id"] for r in train_all})
    perm_train = np.random.default_rng(SEED).permutation(train_unique).tolist()
    train_img_ids = perm_train[:-DEV_IMAGES]
    dev_img_ids = perm_train[-DEV_IMAGES:]
    test_img_ids = sorted({r["image_id"] for r in val_all})

    s_tr, s_dv, s_te = set(train_img_ids), set(dev_img_ids), set(test_img_ids)
    assert len(s_tr & s_dv) == 0 and len(s_tr & s_te) == 0 and len(s_dv & s_te) == 0
    print(f"[Splits] train={len(train_img_ids):,} imgs, dev={len(dev_img_ids):,} imgs, test(val2014)={len(test_img_ids):,} imgs", flush=True)

    train_records = [r for r in train_all if r["image_id"] in s_tr]
    dev_records = [r for r in train_all if r["image_id"] in s_dv]
    test_records = val_all
    del train_all

    # Save image slot indices for each QA record
    split_records_map = {"train": train_records, "dev": dev_records, "test": test_records}
    split_imgs_map = {"train": train_img_ids, "dev": dev_img_ids, "test": test_img_ids}
    for sname in ("train", "dev", "test"):
        id2slot = {img_id: slot for slot, img_id in enumerate(split_imgs_map[sname])}
        slots = np.array([id2slot[r["image_id"]] for r in split_records_map[sname]], dtype=np.int32)
        np.save(FULL_CACHE_DIR / f"img_slots_{sname}.npy", slots)

    # Save test metadata (lightweight parquet for fast evaluation) & official val2014 complementary pairs
    df_test_meta = pd.DataFrame(test_records)
    df_test_meta.to_parquet(FULL_CACHE_DIR / "test_records.parquet", index=False)

    # Check exact overlap with previous small-sample test set (4,504 QA)
    small_test_qids = set(json.loads(SMALL_TEST_IDS.read_text(encoding="utf-8")))
    small_slice_mask = np.array([r["question_id"] in small_test_qids for r in test_records], dtype=bool)
    if len(small_test_qids) != 4504 or int(small_slice_mask.sum()) != 4504:
        raise ValueError("The published comparison requires 4,504 unique val2014 questions")
    np.save(FULL_CACHE_DIR / "small_test_slice_mask.npy", small_slice_mask)
    print(f"[Slice] Matched {int(small_slice_mask.sum()):,}/{len(small_test_qids):,} small-sample test questions inside official val2014.", flush=True)

    # Official val2014 complementary pairs
    qid_to_test_idx = {r["question_id"]: idx for idx, r in enumerate(test_records)}
    raw_pairs = read_zip_single_json(FULL_DOWNLOADS_DIR / "v2_Complementary_Pairs_Val_mscoco.zip")
    pair_set = set()
    for a, b in raw_pairs:
        a, b = int(a), int(b)
        if a in qid_to_test_idx and b in qid_to_test_idx:
            ia, ib = qid_to_test_idx[a], qid_to_test_idx[b]
            if ia != ib:
                pair_set.add((min(ia, ib), max(ia, ib)))
    official_pairs = sorted(pair_set)
    with (FULL_CACHE_DIR / "official_val_pairs.json").open("w", encoding="utf-8") as f:
        json.dump(official_pairs, f)
    print(f"[Pairs] Loaded {len(official_pairs):,} official VQA v2 val2014 complementary pairs.", flush=True)

    # 3. Build Top-1000 & Top-3000 vocabularies strictly from train (all 10 normalized votes) + compact targets
    train_answers_list = [r["answers"] for r in train_records]
    vocab_stats = {}
    for vocab_size in (1000, 3000):
        vocab = build_vocabulary_from_train(train_answers_list, vocab_size)
        if vocab != json.loads((ASSETS_DIR / f"vocab_{vocab_size}.json").read_text(encoding="utf-8")):
            raise ValueError("Class indices differ from the released models. Check split and normalization.")
        with (FULL_CACHE_DIR / f"vocab_{vocab_size}.json").open("w", encoding="utf-8") as f:
            json.dump(vocab, f, indent=2, ensure_ascii=False)
        v_info = {"vocab_size": vocab_size}
        for sname in ("train", "dev", "test"):
            v_info[sname] = build_compact_targets(
                split_records_map[sname],
                vocab,
                FULL_CACHE_DIR / f"targets_{vocab_size}_{sname}",
                training=sname == "train",
            )
        vocab_stats[str(vocab_size)] = v_info
        print(
            f"[Vocab {vocab_size}] train cov={v_info['train']['coverage_pct']:.2f}% ({v_info['train']['covered_questions']:,}) | "
            f"test(val2014) oracle={v_info['test']['fixed_vocab_oracle_pct']:.2f}% / {v_info['test']['all_human_oracle_pct']:.2f}% "
            f"(cost={v_info['test']['vocab_cost_pp']:.2f} pp)",
            flush=True,
        )

    # Free heavy train/dev record lists after saving targets (keep only question strings for text extraction!)
    split_questions = {s: [{"question": r["question"]} for r in split_records_map[s]] for s in ("train", "dev", "test")}
    sample_preflight_imgs = train_img_ids[:8]
    sample_preflight_qs = [r["question"] for r in train_records[:8]]
    del train_records, dev_records, test_records, split_records_map, train_answers_list

    # 4. Load CLIP offline + Preflight + Extract visual & text caches
    clip = load_clip_offline().to(device)
    tokenizer = load_tokenizer()

    preflight_report = run_preflight(
        clip,
        FULL_DOWNLOADS_DIR / "train2014.zip",
        sample_preflight_imgs,
        sample_preflight_qs,
        tokenizer,
        device,
    )

    vis_times, txt_times, txt_trunc = {}, {}, {}
    for sname, zname, prefix in (
        ("train", "train2014.zip", "train2014"),
        ("dev", "train2014.zip", "train2014"),
        ("test", "val2014.zip", "val2014"),
    ):
        vis_times[sname] = extract_visual_split_from_zip(
            sname, FULL_DOWNLOADS_DIR / zname, prefix, split_imgs_map[sname], clip, device, batch_size=128, workers=6
        )
        t_sec, t_tr = extract_text_split(sname, split_questions[sname], clip, tokenizer, device, batch_size=512)
        txt_times[sname] = t_sec
        txt_trunc[sname] = t_tr

    meta = {
        "evaluation": "reference_unanimous_v1",
        "preflight": preflight_report,
        "chunk_images": CHUNK_IMAGES,
        "splits": {
            s: {
                "images": len(split_imgs_map[s]),
                "questions": len(split_questions[s]),
                "vis_extract_sec": vis_times[s],
                "txt_extract_sec": txt_times[s],
                "txt_truncated": txt_trunc[s],
            }
            for s in ("train", "dev", "test")
        },
        "vocabularies": vocab_stats,
        "official_val_pairs": len(official_pairs),
        "small_test_slice_matched": int(small_slice_mask.sum()),
    }
    with (FULL_CACHE_DIR / "cache_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Full VQA v2 cache prepared in {FULL_CACHE_DIR}", flush=True)


if __name__ == "__main__":
    main()
