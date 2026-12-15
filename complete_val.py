"""Extend an existing dev-locked P1 blend to every val2014 question without rerunning the pilot.

The original checkpoints and pilot predictions are inputs. Only the remaining images are
encoded. Completed image batches are resumable and their IDs are checked before aggregation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import struct
import time
import zipfile
import zlib

import numpy as np
import pandas as pd
import torch

from blend_l336 import BASE, GLOBAL, load_models, read, report, save
from full_config import ASSETS_DIR, FULL_DOWNLOADS_DIR, P1_RESULTS_DIR
from l336_config import L336_RUNS_DIR
from download_backbones import digest
from l336_models import extract_l336_visual_tokens, load_l336_tokenizer
from p1_data import P1_ROOT, array_items, read_ids
from prepare_l336_cache import decode_full_resize_336, pixels_from_uint8
from vqa_scoring import score_prediction_tenths

PILOT = P1_RESULTS_DIR / "pilot" / "blend"
OUTPUT = P1_RESULTS_DIR / "val2014" / "blend"
ARCHIVE = FULL_DOWNLOADS_DIR / "val2014.zip"
NAMES = (BASE, GLOBAL, "blend")
WORK = P1_ROOT / "remaining_val"
HEADER = struct.Struct("<4s5H3I2H")


def contiguous_size():
    # Optional overlap with download_full_vqa.py. Read only parts marked complete by the downloader.
    if ARCHIVE.is_file():
        return ARCHIVE.stat().st_size
    state = ARCHIVE.with_suffix(".state.json")
    try:
        data = read(state)
    except (FileNotFoundError, json.JSONDecodeError):
        return 0
    done = set(data["done"])
    index = 0
    while index in done:
        index += 1
    return min(index * data["part_bytes"], data["total_size"])


def remaining_images(skip, stream):
    """Yield CRC-checked JPEG bytes in the official archive order, without extracting files."""
    if ARCHIVE.is_file() or not stream:
        with zipfile.ZipFile(ARCHIVE) as z:
            for name in z.namelist():
                if not name.endswith(".jpg"):
                    continue
                iid = int(name.rsplit("_", 1)[-1][:-4])
                if iid not in skip:
                    yield iid, z.read(name)
        return
    offset = 0
    deadline = time.monotonic() + 900
    while True:
        limit = contiguous_size()
        if offset + HEADER.size > limit:
            if time.monotonic() > deadline:
                raise TimeoutError("Archive stalled. Resume download, then rerun to continue.")
            time.sleep(4)
            continue
        path = ARCHIVE if ARCHIVE.is_file() else ARCHIVE.with_suffix(".part")
        records = []
        try:
            with path.open("rb") as f:
                f.seek(offset)
                while offset + HEADER.size <= limit and len(records) < 64:
                    sig, _, flags, method, _, _, crc, size, orig, n, extra = HEADER.unpack(f.read(HEADER.size))
                    if sig == b"PK\x01\x02":
                        yield from records
                        return
                    if sig != b"PK\x03\x04" or flags & 9 or method != 0 or size != orig:
                        raise ValueError("Streaming expects the official stored COCO archive. Use the completed ZIP.")
                    end = offset + HEADER.size + n + extra + size
                    if end > limit:
                        break
                    name = f.read(n).decode("ascii")
                    f.seek(extra, 1)
                    raw = f.read(size)
                    if zlib.crc32(raw) != crc:
                        raise ValueError(f"Corrupt image {name}")
                    if name.endswith(".jpg"):
                        iid = int(name.rsplit("_", 1)[-1][:-4])
                        if iid not in skip:
                            records.append((iid, raw))
                    offset = end
                    deadline = time.monotonic() + 900
        except FileNotFoundError:
            if ARCHIVE.exists():
                continue
            raise
        yield from records
        if not records:
            if time.monotonic() > deadline:
                raise TimeoutError("Archive stalled. Rerun after download completes.")
            time.sleep(3)


def get_questions():
    rows = [(r["question_id"], r["image_id"], r["question"])
            for r in array_items("v2_Questions_Val_mscoco.zip", "questions")]
    frame = pd.DataFrame(rows, columns=["question_id", "image_id", "question"]).sort_values("question_id", ignore_index=True)
    if len(frame) != 214354 or not frame.question_id.is_unique or frame.image_id.nunique() != 40504:
        raise ValueError("Unexpected val2014 question set")
    return frame


@torch.inference_mode()
def infer_batch(batch, frame, by_image, visual, prefix, models, tokenizer, weight, pool, device):
    selected = []
    features = []
    slots = []
    for start in range(0, len(batch), 32):
        block = batch[start:start+32]
        pixels = pixels_from_uint8(np.stack(list(pool.map(decode_full_resize_336, (b for _, b in block)))), device)
        with torch.autocast("cuda", dtype=torch.float16):
            features.append(extract_l336_visual_tokens(visual, pixels).half().bfloat16())
        for k, (iid, _) in enumerate(block):
            rows = by_image[iid]
            selected.extend(rows)
            slots.extend([start+k]*len(rows))
    v = torch.cat(features)
    del features
    tokens = tokenizer(frame.question.iloc[selected].tolist())
    cropped = tokens[:, :32].clone()
    cropped[tokens.argmax(1) >= 32, -1] = 49407
    tokens = cropped.to(device)
    slots = torch.tensor(slots, device=device)
    output = []
    for start in range(0, len(tokens), 128):
        ids = tokens[start:start+128]
        eos = ids.argmax(1)
        pics = v[slots[start:start+128]]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, anchor = prefix(ids, eos)
            e = models[BASE](pics, hidden, anchor, eos).float()
            d = models[GLOBAL](pics[:, :1], hidden, anchor, eos).float()
        logits = torch.stack((e, d, torch.lerp(d, e, weight)), dim=1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits")
        output.append(logits.argmax(2).short().cpu().numpy())
    return np.asarray(selected), np.concatenate(output)


def complete(frame, pilot_ids, weight, stream):
    from l336_models import load_clip_l336_offline
    by_image = frame.groupby("image_id").indices
    completed = set(pilot_ids)
    for p in sorted(WORK.glob("batch_*.npz")):
        with np.load(p) as saved:
            ids = set(frame.image_id.iloc[saved["rows"]])
            if not ids.isdisjoint(completed):
                raise ValueError("Overlapping cached batches")
            completed.update(ids)
    count = len(completed)
    if count == len(by_image):
        return
    print(f"Reusing {count} images. Remaining {len(by_image)-count}.", flush=True)
    device = torch.device("cuda")
    clip = load_clip_l336_offline()
    prefix, models, _ = load_models(device, [BASE, GLOBAL], clip=clip)
    clip.visual.to(device).eval()
    tokenizer = load_l336_tokenizer()
    batch = []
    with ThreadPoolExecutor(6) as pool:
        for iid, raw in remaining_images(completed, stream):
            batch.append((iid,raw))
            if len(batch) < 768 and count + len(batch) < len(by_image):
                continue
            rows, pred = infer_batch(batch, frame, by_image, clip, prefix, models, tokenizer, weight, pool, device)
            name = WORK / f"batch_{count:05d}.npz"
            tmp = name.with_suffix(".partial")
            with tmp.open("wb") as fp:
                np.savez_compressed(fp, rows=rows, pred=pred)
            os.replace(tmp, name)
            count += len(batch)
            print(f"val2014 {count}/40504 images, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
            batch.clear()
            if count == len(by_image):
                break
    if count != len(by_image):
        raise ValueError("Archive ended before all val2014 images were processed")


def aggregate(frame, pilot, selection, vocab):
    rows_by_id = dict(zip(frame.question_id, frame.index))
    rows = np.array([rows_by_id[q] for q in pilot.question_id])
    if not np.array_equal(frame.image_id.to_numpy()[rows], pilot.image_id.to_numpy()):
        raise ValueError("Pilot question-to-image mapping differs")
    index = {a:i for i,a in enumerate(vocab)}
    answer = np.full((len(frame), len(NAMES)), -1, dtype=np.int16)
    for k, name in enumerate(NAMES):
        answer[rows,k] = [index[a] for a in pilot[name+"_answer"]]
    for p in sorted(WORK.glob("batch_*.npz")):
        with np.load(p) as saved:
            if (answer[saved["rows"]] != -1).any():
                raise ValueError("Overlapping predictions")
            answer[saved["rows"]] = saved["pred"]
    if (answer < 0).any() or (answer >= len(vocab)).any():
        raise ValueError("Missing or invalid prediction")
    scores = np.full_like(answer, -1)
    types = np.empty(len(frame), dtype=object)
    for ann in array_items("v2_Annotations_Val_mscoco.zip", "annotations"):
        i = rows_by_id[ann["question_id"]]
        types[i] = ann["answer_type"]
        gt = [a["answer"] for a in ann["answers"]]
        scores[i] = [score_prediction_tenths(vocab[a], gt) for a in answer[i]]
    if (scores < 0).any():
        raise ValueError("Missing annotations")
    for k, name in enumerate(NAMES):
        if not np.array_equal(scores[rows,k], pilot[name+"_tenths"].to_numpy()):
            raise ValueError(f"Inconsistent pilot scores for {name}")
    frame["answer_type"] = types
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {"selection": selection, "reused_pilot_questions": len(rows), "new_questions": len(frame)-len(rows),
              "images": frame.image_id.nunique(), "val2014": report(frame, dict(zip(NAMES,scores.T)),
              dict(zip(NAMES,answer.T)),vocab,OUTPUT)}
    more = np.ones(len(frame), dtype=bool)
    more[rows] = False
    result["remaining_questions"] = dict(zip(NAMES, (10*scores[more].mean(axis=0)).tolist()))
    save(OUTPUT / "comparison.json", result)
    print(json.dumps(result["val2014"],indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", action="store_true", help="Also read verified local entries during the ZIP download.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    selection = read(PILOT / "dev.json")
    weight = selection["selected_E_weight"]
    vocab = read(ASSETS_DIR / "vocab_3000.json")
    pilot = pd.read_csv(PILOT / "predictions.csv.gz", keep_default_na=False)
    ids = set(read_ids()["test"])
    if set(pilot.image_id) != ids or len(pilot) != 32016 or not pilot.question_id.is_unique:
        raise ValueError("Expected all predictions for the fixed pilot set")
    WORK.mkdir(parents=True, exist_ok=True)
    meta = {"weight": weight, "vocab": hashlib.sha256("\n".join(vocab).encode()).hexdigest(),
            "pilot": hashlib.sha256((PILOT/"predictions.csv.gz").read_bytes()).hexdigest()}
    if (WORK / "meta.json").exists() and read(WORK / "meta.json") != meta:
        raise ValueError("Use a fresh cache when the pilot inputs change.")
    # Old caches used the two released checkpoints. Verify those explicitly when
    # adding a fingerprint to a previously completed or interrupted run.
    hashes = {k: digest(L336_RUNS_DIR / k / "best.pt") for k in (BASE, GLOBAL)}
    fingerprints = WORK / "checkpoints.json"
    archive = read(ASSETS_DIR / "checkpoints.json")["weights"]
    released = {k: archive[f"full_runs_l336/{k}/best.pt"]["sha256"] for k in hashes}
    if hashes != selection.get("checkpoint_sha256", released):
        raise ValueError("Development selection and evaluation checkpoints differ.")
    if fingerprints.exists():
        expected = read(fingerprints)
    elif any(WORK.glob("batch_*.npz")):
        expected = released
    else:
        expected = hashes
    if hashes != expected:
        raise ValueError("Cached batches use different weights. Choose a fresh VQA_DATA_DIR.")
    save(fingerprints, hashes)
    save(WORK / "meta.json", meta)
    f = get_questions()
    complete(f, ids, weight, args.stream)
    aggregate(f, pilot, selection, vocab)
