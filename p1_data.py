"""Reproducible local P1 cohort. Select by official IDs, never by the order of files on disk."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from vqa_io import iter_zip_array
from full_config import ASSETS_DIR, DEV_IMAGES, FULL_DATA_DIR, FULL_DOWNLOADS_DIR, SEED
from l336_config import CHUNK_IMAGES_L336, MAX_TEXT_LEN, NUM_VISUAL_TOKENS, EMBED_DIM_L336
from l336_models import extract_l336_visual_tokens, load_clip_l336_offline, load_l336_tokenizer
from prepare_full_cache import build_compact_targets
from prepare_l336_cache import pixels_from_uint8, decode_full_resize_336

P1_ROOT = FULL_DATA_DIR / "p1_l336_v1"
N_TRAIN, N_TEST = 8000, 6000
VAL_SEED = 43


def array_items(file, key):
    return iter_zip_array(FULL_DOWNLOADS_DIR / file, key)


def read_ids():
    return json.loads((P1_ROOT / "split_image_ids.json").read_text(encoding="utf-8"))


def save_meta(split, ids, rows, vocab, tokenizer):
    rows.sort(key=lambda r: r["question_id"])
    indices = {im: slot for slot, im in enumerate(ids)}
    slots = np.array([indices[r["image_id"]] for r in rows], dtype=np.int32)
    np.save(P1_ROOT / f"img_slots_{split}.npy", slots)
    frame = pd.DataFrame(rows)
    frame.to_parquet(P1_ROOT / f"{split}_records.parquet", index=False)
    counts = build_compact_targets(rows, vocab, P1_ROOT / f"targets_3000_{split}", training=split == "train")
    tokens = np.empty((len(rows), MAX_TEXT_LEN), dtype=np.int32)
    for start in range(0, len(rows), 2048):
        batch = tokenizer(frame.question.iloc[start:start+2048].tolist())
        cropped = batch[:, :MAX_TEXT_LEN].clone()
        cropped[batch.argmax(1) >= MAX_TEXT_LEN, -1] = 49407
        tokens[start:start+len(batch)] = cropped.numpy()
    np.save(P1_ROOT / f"txt_tokens_{split}.npy", tokens)
    np.save(P1_ROOT / f"txt_eos_{split}.npy", tokens.argmax(1))
    print(split, len(ids), counts, flush=True)
    return counts


def prepare_metadata():
    P1_ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    vocab = json.loads((ASSETS_DIR / "vocab_3000.json").read_text(encoding="utf-8"))
    tokenizer = load_l336_tokenizer()
    allids, metrics = {}, {}
    for part in ("Train", "Val"):
        questions = {q["question_id"]: (q["image_id"], q["question"])
                     for q in array_items(f"v2_Questions_{part}_mscoco.zip", "questions")}
        unique = sorted({im for im, _ in questions.values()})
        if len(unique) != (82783 if part == "Train" else 40504):
            raise ValueError("Expected complete VQA v2 question metadata")
        if part == "Train":
            perm = np.random.default_rng(SEED).permutation(unique).tolist()
            groups = {"train": perm[:N_TRAIN], "dev": perm[-DEV_IMAGES:]}
        else:
            groups = {"test": np.random.default_rng(VAL_SEED).permutation(unique)[:N_TEST].tolist()}
        allids.update(groups)
        lookup = {im: split for split, ids in groups.items() for im in ids}
        records = {f: [] for f in groups}
        for a in array_items(f"v2_Annotations_{part}_mscoco.zip", "annotations"):
            split = lookup.get(a["image_id"])
            if split is None:
                continue
            im, question = questions[a["question_id"]]
            if im != a["image_id"] or len(a["answers"]) != 10:
                raise ValueError("Unmatched VQA annotation")
            records[split].append(dict(image_id=im, question_id=a["question_id"], question=question,
                                       question_type=a["question_type"], answer_type=a["answer_type"],
                                       reference=a["multiple_choice_answer"], answers=[x["answer"] for x in a["answers"]]))
        for split, ids in groups.items():
            metrics[split] = save_meta(split, ids, records[split], vocab, tokenizer)
        del records, questions
    if sum(map(len, allids.values())) != len(set().union(*allids.values())):
        raise ValueError("Overlapping image splits")
    if metrics["dev"]["questions"] != 21462:
        raise ValueError("Development cohort differs from the original split")
    ids_path = P1_ROOT / "split_image_ids.json"
    if ids_path.exists() and read_ids() != allids:
        raise ValueError("Use a separate cache directory after changing IDs")
    ids_path.write_text(json.dumps(allids), encoding="utf-8")
    (P1_ROOT / "vocab_3000.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    manifest = {"split_counts": metrics, "seed_train": SEED, "seed_val": VAL_SEED,
                "scoring": "reference_unanimous_v1", "id_sha256": hashlib.sha256(ids_path.read_bytes()).hexdigest(),
                "vocab_sha256": hashlib.sha256("\n".join(vocab).encode()).hexdigest()}
    (P1_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def image_path(split, image_id):
    part = "val2014" if split == "test" else "train2014"
    return FULL_DATA_DIR / "images" / part / f"COCO_{part}_{image_id:012d}.jpg"


def read_pixels(path):
    return decode_full_resize_336(path.read_bytes())


@torch.inference_mode()
def extract(splits, batch_size):
    ids = read_ids()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    model = load_clip_l336_offline().eval().to(device)
    with ThreadPoolExecutor(6) as io_pool:
        for split in splits:
            paths = [image_path(split, i) for i in ids[split]]
            missing = [p for p in paths if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} missing images, first is {missing[0]}. Run fetch_dev_images.py --splits {split}")
            for c, start in enumerate(range(0, len(paths), CHUNK_IMAGES_L336)):
                chunk = paths[start:start+CHUNK_IMAGES_L336]
                target = P1_ROOT / f"vis_l336_{split}_c{c:02d}.npy"
                shape = (len(chunk), NUM_VISUAL_TOKENS, EMBED_DIM_L336)
                if target.is_file() and np.load(target, mmap_mode="r").shape == shape:
                    continue
                partial = target.with_suffix(".partial")
                values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=shape)
                then = time.monotonic()
                for j in range(0, len(chunk), batch_size):
                    batch = chunk[j:j+batch_size]
                    pixels = pixels_from_uint8(np.stack(list(io_pool.map(read_pixels, batch))), device)
                    with torch.autocast("cuda", dtype=torch.float16):
                        features = extract_l336_visual_tokens(model, pixels)
                    values[j:j+len(batch)] = features.half().cpu().numpy()
                    if j % (batch_size*16) == 0 or j + len(batch) == len(chunk):
                        print(f"{split} {start+j+len(batch)}/{len(paths)} images, chunk {c} {time.monotonic()-then:.1f}s", flush=True)
                values.flush()
                del values
                os.replace(partial, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", action="store_true")
    parser.add_argument("--extract", nargs="+", choices=("train", "dev", "test"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.metadata:
        prepare_metadata()
    if args.extract:
        extract(args.extract, args.batch_size)
    if not args.extract and not args.metadata:
        parser.error("Specify --metadata or --extract")
