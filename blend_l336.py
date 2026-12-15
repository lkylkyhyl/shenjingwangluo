"""Dev-only selection of a D/E logit blend and paired evaluation of L336 experiments."""

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch

from full_config import ASSETS_DIR, FULL_DOWNLOADS_DIR, P1_RESULTS_DIR
from l336_config import ABLATION_ORDER, BASE_CACHE_DIR, L336_EXPERIMENTS, L336_RUNS_DIR
from l336_models import TextPrefixFrozenL336, VQATrainingModelL336, load_clip_l336_offline
from p1_data import P1_ROOT
from vqa_io import read_zip_single_json
from download_backbones import digest
from train_full import score_batch_preds
from train_l336 import L336SplitStore
from vqa_scoring import paired_image_bootstrap

E_WEIGHTS = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50)
BASE = "E_L336"
GLOBAL = "D_L336"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_models(device, names, runs=L336_RUNS_DIR, clip=None):
    if clip is None:
        clip = load_clip_l336_offline()
    prefix = TextPrefixFrozenL336(clip).to(device, dtype=torch.bfloat16).eval()
    models, checkpoints = {}, {}
    for name in names:
        path = runs / name / "best.pt"
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError(f"Missing weights {path}. Pull Git LFS weights or finish training first.")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["variant"] != name or ck["cfg"]["vocab_size"] != 3000:
            raise ValueError(f"Unexpected checkpoint for {name}")
        model = VQATrainingModelL336(L336_EXPERIMENTS[name], clip)
        model.load_state_dict(ck["state_dict"])
        models[name] = model.to(device).eval()
        checkpoints[name] = {k: ck[k] for k in ("epoch", "dev_vqa_accuracy", "trainable_params")}
    return prefix, models, checkpoints


@torch.inference_mode()
def run_split(prefix, models, device, split, candidates, batch_size, caches):
    """One text prefix forward and one visual chunk per batch for every head."""
    store = L336SplitStore(split, L336_EXPERIMENTS[BASE], device, **caches)
    scores = torch.full((len(candidates), len(store)), -1, dtype=torch.int16, device=device)
    answers = torch.full_like(scores, -1)
    names = list(candidates)
    torch.cuda.reset_peak_memory_stats(device)
    then = time.perf_counter()
    timings = {name: [] for name in ["prefix", *models]}
    events = []
    for chunk, start, _, path, rows in store.chunks:
        features = torch.as_tensor(np.load(path, allow_pickle=False), device=device, dtype=torch.bfloat16)
        for offset in range(0, len(rows), batch_size):
            idx = torch.as_tensor(rows[offset:offset + batch_size], device=device, dtype=torch.long)
            visual = features[store.img_slots[idx] - start]
            eos = store.eos_idx[idx]
            stamps = [torch.cuda.Event(enable_timing=True) for _ in range(2 + len(models))]
            stamps[0].record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hidden, anchor = prefix(store.tokens_32[idx], eos)
                stamps[1].record()
                raw = {}
                for k, (key, model) in enumerate(models.items(), 2):
                    raw[key] = model(visual[:, :1] if key == GLOBAL else visual, hidden, anchor, eos).float()
                    stamps[k].record()
            if offset > 0 and len(idx) == batch_size:
                events.append(stamps)
            for j, name in enumerate(names):
                w = candidates[name]
                logits = raw[name] if w is None else torch.lerp(raw[GLOBAL], raw[BASE], w)
                pred = logits.argmax(-1)
                scores[j, idx] = score_batch_preds(pred, store.target_idx[idx], store.target_val[idx]).short()
                answers[j, idx] = pred.short()
        del features
        print(f"{split} chunk {chunk+1}/{store.n_chunks}", flush=True)
    if (scores < 0).any().item() or (answers < 0).any().item():
        raise RuntimeError("Incomplete split. Check image slots and cache.")
    for stamps in events:
        for k, name in enumerate(timings):
            timings[name].append(stamps[k].elapsed_time(stamps[k + 1]))
    profile = {"seconds": time.perf_counter() - then, "peak_allocated_GiB": torch.cuda.max_memory_allocated(device) / 2**30,
               "batch_size": batch_size, "gpu": torch.cuda.get_device_name(device),
               "cached_forward_median_ms_per_batch": {k: float(np.median(v)) for k, v in timings.items() if v}}
    return dict(zip(names, scores.cpu().numpy())), dict(zip(names, answers.cpu().numpy())), profile


def pair_rows(frame):
    index = dict(zip(frame.question_id, range(len(frame))))
    raw = read_zip_single_json(FULL_DOWNLOADS_DIR / "v2_Complementary_Pairs_Val_mscoco.zip")
    pairs = {tuple(sorted((index[a], index[b]))) for a, b in raw if a != b and a in index and b in index}
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def report(frame, scores, answers, vocab, out):
    if len(frame) != len(scores[BASE]) or not frame.question_id.is_monotonic_increasing or not frame.question_id.is_unique:
        raise ValueError("Unexpected val2014 row order or length.")
    lower = frame.question.str.strip().str.lower()
    masks = {"overall": np.ones(len(frame), dtype=bool)}
    masks.update({name: (frame.answer_type == name).to_numpy() for name in ("yes/no", "number", "other")})
    masks["how_many"] = lower.str.startswith("how many").to_numpy()
    masks["what_color"] = lower.str.startswith(("what color", "what colour")).to_numpy()
    metrics = {key: {"n": int(mask.sum()), **{k: float(v[mask].mean() * 10) for k, v in scores.items()}}
               for key, mask in masks.items() if mask.any()}
    pairs = pair_rows(frame)
    if len(pairs):
        metrics["pairs_both_full_pct"] = {"n": len(pairs), **{
            name: float((s[pairs] == 10).all(axis=1).mean() * 100) for name, s in scores.items()}}
    metrics["delta_vs_E_pp"] = {
        k: paired_image_bootstrap(frame.image_id.to_numpy(), scores[BASE], s, trials=2000)
        for k, s in scores.items() if k != BASE}
    table = frame[["question_id", "image_id", "answer_type"]].copy()
    for name in scores:
        table[name + "_answer"] = np.asarray(vocab, dtype=object)[answers[name]]
        table[name + "_tenths"] = scores[name]
    table.to_csv(out / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0}, index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Use the P1 subset and separate result folders.")
    parser.add_argument("--ablations", action="store_true", help="Compare separately trained E, no-drop and no-ground.")
    parser.add_argument("--evaluate", action="store_true", help="Score the dev-selected blend and endpoints on val2014.")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size <= 0 or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Use a positive batch size and a BF16-capable CUDA GPU.")
    torch.set_num_threads(4)
    root = P1_ROOT if args.pilot else BASE_CACHE_DIR
    caches = dict(base_dir=root, visual_dir=root) if args.pilot else {}
    manifest = read(root / ("manifest.json" if args.pilot else "cache_meta.json"))
    scoring = manifest.get("scoring", manifest.get("evaluation", "legacy_all_normalized"))
    vocab = read(root / "vocab_3000.json")
    if vocab != read(ASSETS_DIR / "vocab_3000.json"):
        raise ValueError("Cache answer order differs from the published vocabulary.")
    device = torch.device("cuda")
    names = ABLATION_ORDER if args.ablations else [BASE, GLOBAL]
    runs = root / "runs" if args.pilot and args.ablations else L336_RUNS_DIR
    out = P1_RESULTS_DIR / ("pilot" if args.pilot else "full") / ("ablation" if args.ablations else "blend")
    out.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        shutil.copyfile(root / "manifest.json", out.parent / "manifest.json")
    if args.ablations:
        init = set()
        for name in names:
            hist = read(runs / name / "history.json")
            if len(hist) != L336_EXPERIMENTS[name]["epochs"]:
                raise ValueError(f"Incomplete training for {name}")
            if args.pilot:
                if read(runs / name / "run_meta.json")["manifest"] != manifest:
                    raise ValueError(f"Wrong split for {name}")
                init.update(row["initial_model_sha256"] for row in hist)
                shutil.copyfile(runs / name / "run_meta.json", out / f"{name}_run_meta.json")
            save(out / f"{name}_history.json", hist)
        if args.pilot and len(init) != 1:
            raise ValueError("Ablation runs did not share the same parameter initialization.")
    prefix, models, checkpoints = load_models(device, names, runs)
    result = {"scoring": scoring, "models": checkpoints, "pilot": args.pilot}
    result["checkpoint_sha256"] = {k: digest(runs / k / "best.pt") for k in names}
    candidates = {k: None for k in names}
    if not args.ablations:
        grid = {str(w): (None if w == 1 else w) for w in E_WEIGHTS}
        grid = {BASE if w is None else k: w for k, w in grid.items()}
        dev, _, profile = run_split(prefix, models, device, "dev", grid, args.batch_size, caches)
        best = int(np.argmax([s.sum() for s in dev.values()]))  # Ties favor E.
        weight = E_WEIGHTS[best]
        result.update(dev_questions=len(dev[BASE]), selected_E_weight=weight, dev_runtime=profile,
                      dev_by_E_weight={str(w): float(s.mean()*10) for w, s in zip(E_WEIGHTS, dev.values())})
        save(out / "dev.json", result)
        print(json.dumps(result, indent=2), flush=True)
        if not args.evaluate:
            return
        # Keep the result schema stable when the dev grid selects pure E.
        candidates["blend"] = weight
        result["selected_model"] = BASE if weight == 1.0 else "blend"
    frame = pd.read_parquet(root / "test_records.parquet", columns=["question_id", "image_id", "question", "answer_type"])
    scores, answers, profile = run_split(prefix, models, device, "test", candidates, args.batch_size, caches)
    result["val2014"] = report(frame, scores, answers, vocab, out)
    result["val_runtime"] = profile
    save(out / "comparison.json", result)
    print(json.dumps(result["val2014"], indent=2))


if __name__ == "__main__":
    main()
