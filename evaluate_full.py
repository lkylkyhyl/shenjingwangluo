"""
Evaluate all 6 full-VQA-v2 models on complete official val2014 (214,354 questions, 40,504 images),
compute exact slice comparison against the small-sample 4,504-QA test set, official complementary pairs,
paired image-cluster bootstrap 95% CIs, online parity, complexity/latency, and export all figures & reports.
"""

import csv
import io
import json
from pathlib import Path
from textwrap import fill
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
import torch

from full_config import (
    FULL_CACHE_DIR,
    FULL_DOWNLOADS_DIR,
    FULL_EXPERIMENTS,
    FULL_RESULTS_DIR,
    FULL_RUNS_DIR,
    PROJECT_DIR,
    VARIANT_ORDER,
)
from models import (
    OnlineDeploymentModel,
    VQATrainingModel,
    compute_exact_macs,
    load_clip_offline,
    measure_online_latency_ms,
)
from prepare_full_cache import decode_center_crop_224, pixels_from_uint8
from train_full import FrozenTextPrefix, FullSplitStore, score_batch_preds
from vqa_scoring import normalize_vqa_answer, paired_image_bootstrap


COLORS = {
    "A": "#6c7a89",
    "B": "#3b71ca",
    "C": "#1b4f72",
    "D": "#e67e22",
    "E": "#c0392b",
    "E_v3000": "#8e44ad",
}


def export_predictions(directory, variant, frame, preds, scores, vocab):
    """Preserve the raw answer strings and question IDs for reference re-scoring."""
    ids = frame["question_id"]
    if len(ids) != len(preds) or not ids.is_unique or not ids.is_monotonic_increasing:
        raise ValueError("Unaligned question IDs")
    rows = [{"question_id": int(q), "answer": vocab[int(i)]} for q, i in zip(ids, preds)]
    (directory / f"predictions_{variant}.json").write_text(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    np.save(directory / f"scores_tenths_{variant}.npy", scores)


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#c2cbd7")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)


@torch.inference_mode()
def predict_full_test(model: VQATrainingModel, text_prefix: FrozenTextPrefix | None, store: FullSplitStore, batch_size: int = 256):
    model.eval()
    device = store.device
    n = len(store)
    preds = np.zeros(n, dtype=np.int32)
    confs = np.zeros(n, dtype=np.float32)
    scores_tenths = np.zeros(n, dtype=np.int16)
    logits_first16 = np.zeros((16, store.vocab_size), dtype=np.float32)

    if store.use_spatial:
        for _, c_start, c_end, q_pos_np in store.chunks:
            vis_chunk = torch.as_tensor(np.array(store.vis_h10_mm[c_start:c_end], copy=True), device=device)
            q_pos_gpu = torch.as_tensor(q_pos_np, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                for start in range(0, len(q_pos_gpu), batch_size):
                    idx_g = q_pos_gpu[start : start + batch_size]
                    idx_np = q_pos_np[start : start + batch_size]
                    v_in = vis_chunk[store.img_slots[idx_g] - c_start]
                    t_in = text_prefix(store.tokens_32[idx_g])
                    eos = store.eos_idx[idx_g]
                    logits = model(v_in, t_in, eos).float()
                    vals, cls = logits.max(dim=-1)
                    sc = score_batch_preds(cls, store.target_idx[idx_g], store.target_val[idx_g])
                    preds[idx_np] = cls.cpu().numpy()
                    confs[idx_np] = vals.sigmoid().cpu().numpy()
                    scores_tenths[idx_np] = sc.cpu().numpy()
                    # Capture first 16 indices if present in this chunk
                    mask16 = idx_np < 16
                    if mask16.any():
                        logits_first16[idx_np[mask16]] = logits.cpu().numpy()[mask16]
            del vis_chunk
    else:
        all_idx = torch.arange(n, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx_g = all_idx[start:end]
                v_in = store.vis_global[store.img_slots[idx_g]] if store.use_vision else None
                if store.needs_text_online:
                    t_in = text_prefix(store.tokens_32[idx_g])
                    eos = store.eos_idx[idx_g]
                else:
                    t_in = store.txt_global[idx_g]
                    eos = None
                logits = model(v_in, t_in, eos).float()
                if start == 0:
                    logits_first16[:] = logits[:16].cpu().numpy()
                vals, cls = logits.max(dim=-1)
                sc = score_batch_preds(cls, store.target_idx[idx_g], store.target_val[idx_g])
                preds[start:end] = cls.cpu().numpy()
                confs[start:end] = vals.sigmoid().cpu().numpy()
                scores_tenths[start:end] = sc.cpu().numpy()

    return preds, confs, scores_tenths, torch.from_numpy(logits_first16)


@torch.inference_mode()
def verify_online_parity(online: OnlineDeploymentModel, pixels_16: torch.Tensor, tokens_16: torch.Tensor, cached_logits_16: torch.Tensor, device: torch.device) -> float:
    px = pixels_16.to(device) if online.use_vision else None
    tk = tokens_16.to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        online_logits = online(px, tk).float().cpu()
    return float((online_logits - cached_logits_16).abs().max().item())


def compute_fast_metrics(
    preds: np.ndarray,
    scores_tenths: np.ndarray,
    vocab: list[str],
    answer_types: np.ndarray,
    qbuckets: np.ndarray,
    ref_norm_idx: np.ndarray,
    official_pairs: np.ndarray,
    small_slice_mask: np.ndarray,
) -> dict:
    n = len(preds)
    overall = float(scores_tenths.mean()) * 10.0

    # Top-1 exact match against normalized multiple_choice_answer
    invocab_mask = ref_norm_idx >= 0
    top1 = float(np.mean((preds == ref_norm_idx) & invocab_mask)) * 100.0
    invocab_vqa = float(scores_tenths[invocab_mask].mean()) * 10.0
    macro_f1 = float(
        f1_score(ref_norm_idx[invocab_mask], preds[invocab_mask], average="macro", zero_division=0)
    ) * 100.0

    by_atype = {}
    for at in ("yes/no", "number", "other"):
        m = answer_types == at
        by_atype[at] = {"questions": int(m.sum()), "vqa_accuracy": float(scores_tenths[m].mean()) * 10.0}

    by_qbucket = {}
    for qb in ("what_color", "how_many", "object_attr", "where_who"):
        m = qbuckets == qb
        by_qbucket[qb] = {"questions": int(m.sum()), "vqa_accuracy": float(scores_tenths[m].mean()) * 10.0}

    # Vectorized official complementary pairs (both questions score 10/10)
    left_s = scores_tenths[official_pairs[:, 0]]
    right_s = scores_tenths[official_pairs[:, 1]]
    both_ok = int(np.sum((left_s == 10) & (right_s == 10)))
    pair_tot = len(official_pairs)

    small_slice_vqa = float(scores_tenths[small_slice_mask].mean()) * 10.0 if small_slice_mask.any() else 0.0

    return {
        "questions": n,
        "vqa_accuracy": overall,
        "small_slice_4504_vqa_accuracy": small_slice_vqa,
        "top1_accuracy": top1,
        "invocab_vqa_accuracy": invocab_vqa,
        "invocab_macro_f1": macro_f1,
        "by_answer_type": by_atype,
        "by_question_bucket": by_qbucket,
        "pairs_total": pair_tot,
        "pairs_both_correct": both_ok,
        "pairs_both_correct_pct": 100.0 * both_ok / max(pair_tot, 1),
    }


def plot_training_curves(histories: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")
    for v in VARIANT_ORDER:
        h = histories[v]
        eps = [r["epoch"] for r in h]
        accs = [r["dev_vqa_accuracy"] for r in h]
        axes[0].plot(eps, accs, marker="o", markersize=4.5, linewidth=2.1, color=COLORS[v], label=FULL_EXPERIMENTS[v]["short"])
    axes[0].set_title("Dev Split VQA Accuracy Across Epochs (Full train2014)", fontsize=11.5, weight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Official VQA Accuracy (%)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.8)
    style_ax(axes[0])

    for v in VARIANT_ORDER:
        h = histories[v]
        eps = [r["epoch"] for r in h]
        l0 = h[0]["train_loss"]
        rel = [r["train_loss"] / l0 for r in h]
        axes[1].plot(eps, rel, marker="o", markersize=4.0, linewidth=1.9, color=COLORS[v], label=FULL_EXPERIMENTS[v]["short"])
    axes[1].set_title("Relative Training Loss (Normalized by Epoch 1)", fontsize=11.5, weight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss / Loss(Epoch 1)")
    axes[1].set_yscale("log")
    style_ax(axes[1])

    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_answer_type_bars(metrics_map: dict, path: Path):
    groups = ["Overall", "yes/no", "number", "other"]
    labels = ["Overall", "Yes / No", "Number", "Other"]
    x = np.arange(len(groups))
    width = 0.13
    fig, ax = plt.subplots(figsize=(11.5, 5.0), layout="constrained")
    offsets = (np.arange(len(VARIANT_ORDER)) - (len(VARIANT_ORDER) - 1) / 2.0) * width
    for off, v in zip(offsets, VARIANT_ORDER):
        m = metrics_map[v]
        vals = [m["vqa_accuracy"]] + [m["by_answer_type"][g]["vqa_accuracy"] for g in groups[1:]]
        bars = ax.bar(x + off, vals, width * 0.92, color=COLORS[v], label=FULL_EXPERIMENTS[v]["short"])
        ax.bar_label(bars, fmt="%.1f", padding=2.5, fontsize=7.2, rotation=90)
    ax.set_title("Official Full VQA v2 val2014 Accuracy (214,354 Questions)", fontsize=12.5, weight="bold", pad=16)
    ax.set_xticks(x, labels, fontsize=10.5)
    ax.set_ylabel("Official VQA Accuracy (%)")
    ax.set_ylim(0, 92)
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=9)
    style_ax(ax)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_scaling_and_pairs(metrics_map: dict, small_metrics: dict | None, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), layout="constrained")

    # Left: Small-Sample (37k) vs Full-Data (422k) on the EXACT SAME 4,504 test questions
    x = np.arange(len(VARIANT_ORDER))
    w = 0.36
    full_slice = [metrics_map[v]["small_slice_4504_vqa_accuracy"] for v in VARIANT_ORDER]
    full_all = [metrics_map[v]["vqa_accuracy"] for v in VARIANT_ORDER]
    if small_metrics is not None:
        small_vals = [small_metrics["variants"][v]["vqa_accuracy"] for v in VARIANT_ORDER]
        b1 = axes[0].bar(x - w / 2, small_vals, w, color="#95a5a6", label="Small train (37k QA)")
        b2 = axes[0].bar(x + w / 2, full_slice, w, color="#c0392b", label="Full train (422k QA)")
        axes[0].bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
        axes[0].bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
        axes[0].set_title("Data Scaling on Identical 4,504 Test Questions", fontsize=11.5, weight="bold")
    else:
        b2 = axes[0].bar(x, full_all, 0.55, color=[COLORS[v] for v in VARIANT_ORDER])
        axes[0].bar_label(b2, fmt="%.1f", padding=2, fontsize=8.5)
        axes[0].set_title("Full val2014 Accuracy (214,354 Questions)", fontsize=11.5, weight="bold")
    axes[0].set_xticks(x, VARIANT_ORDER, fontsize=9.5)
    axes[0].set_ylabel("Official VQA Accuracy (%)")
    axes[0].set_ylim(0, 72)
    if small_metrics is not None:
        axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    style_ax(axes[0])

    # Right: Official val2014 Complementary Pairs Both-Correct Rate
    y = np.arange(len(VARIANT_ORDER))
    pair_pcts = [metrics_map[v]["pairs_both_correct_pct"] for v in VARIANT_ORDER]
    pair_cnts = [metrics_map[v]["pairs_both_correct"] for v in VARIANT_ORDER]
    pair_tot = metrics_map["A"]["pairs_total"]
    bars = axes[1].barh(y, pair_pcts, color=[COLORS[v] for v in VARIANT_ORDER], height=0.6)
    axes[1].set_yticks(y, [FULL_EXPERIMENTS[v]["short"] for v in VARIANT_ORDER], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Both-Correct Pair Rate (%)")
    axes[1].set_title(f"Official val2014 Complementary Pairs ({pair_tot:,} Pairs)", fontsize=11.5, weight="bold")
    axes[1].set_xlim(0, max(pair_pcts) * 1.32)
    for bar, cnt, pct in zip(bars, pair_cnts, pair_pcts):
        axes[1].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{cnt:,} ({pct:.1f}%)", va="center", fontsize=8.5)
    style_ax(axes[1])

    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_qualitative_from_zip(df_test: pd.DataFrame, official_pairs: np.ndarray, preds_map, confs_map, scores_map, vocabs_map, path: Path):
    best_v = "E_v3000" if scores_map["E_v3000"].mean() >= scores_map["E"].mean() else "E"
    questions = df_test["question"].tolist()
    img_ids = df_test["image_id"].to_numpy()
    refs = df_test["reference"].tolist()
    answers_col = df_test["answers"].tolist()

    # 1 & 2: Official complementary pair where best model nails both with different answers & A fails at least one
    pair_pick = (int(official_pairs[0, 0]), int(official_pairs[0, 1]))
    for l, r in official_pairs:
        l, r = int(l), int(r)
        if (
            questions[l] == questions[r]
            and scores_map[best_v][l] == 10
            and scores_map[best_v][r] == 10
            and vocabs_map[best_v][preds_map[best_v][l]] != vocabs_map[best_v][preds_map[best_v][r]]
            and (scores_map["A"][l] == 0 or scores_map["A"][r] == 0)
            and len(questions[l]) < 50
        ):
            pair_pick = (l, r)
            break

    # 3: Counting/Color win of best_v over C
    win_pick = 0
    for i in range(len(df_test)):
        ql = questions[i].lower()
        if (ql.startswith("how many") or ql.startswith("what color")) and scores_map[best_v][i] == 10 and scores_map["C"][i] == 0 and len(ql) < 50:
            win_pick = i
            break

    # 4: Real counting failure of best_v
    fail_pick = 0
    for i in range(len(df_test)):
        ql = questions[i].lower()
        if ql.startswith("how many") and scores_map[best_v][i] == 0 and len(ql) < 48:
            fail_pick = i
            break

    selected = [
        (pair_pick[0], "Complementary pair · Image 1"),
        (pair_pick[1], "Complementary pair · Image 2"),
        (win_pick, f"Spatial gain ({best_v} vs C)"),
        (fail_pick, "Failure case (Counting)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.4), squeeze=False)
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.38, top=0.83, wspace=0.12)
    fig.suptitle("Official val2014 Qualitative Examples (Answer · Confidence · Official VQA Score)", x=0.025, y=0.96, ha="left", weight="bold", fontsize=14.2)

    show_variants = ["A", "C", "E", "E_v3000"]
    cases_json = []
    with zipfile.ZipFile(FULL_DOWNLOADS_DIR / "val2014.zip", "r") as zf:
        for ax, (idx, title) in zip(axes[0], selected):
            img_id = int(img_ids[idx])
            raw = zf.read(f"val2014/COCO_val2014_{img_id:012d}.jpg")
            with Image.open(io.BytesIO(raw)) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(title, loc="left", fontsize=10.5, weight="bold", color="#1b3b5a", pad=6)
            ax.axis("off")

            x0 = ax.get_position().x0
            ref = normalize_vqa_answer(refs[idx])
            votes = sum(1 for a in answers_col[idx] if normalize_vqa_answer(a) == ref)
            fig.text(x0, 0.31, fill(questions[idx], 34), ha="left", va="top", fontsize=9.2, weight="bold")
            fig.text(x0, 0.21, f"GT: {ref} ({votes}/10)", ha="left", va="top", fontsize=8.6, color="#222222")
            pdict = {}
            for row_i, v in enumerate(show_variants):
                ans_str = vocabs_map[v][int(preds_map[v][idx])]
                cf = float(confs_map[v][idx])
                sc = int(scores_map[v][idx]) / 10.0
                pdict[v] = {"answer": ans_str, "confidence": round(cf, 5), "vqa_score": sc}
                v_lbl = "E-3k" if v == "E_v3000" else v
                fig.text(x0, 0.17 - 0.036 * row_i, f"{v_lbl}: {ans_str} ({cf:.2f}) · VQA {sc:.1f}", ha="left", va="top", fontsize=8.4, color=COLORS[v])

            cases_json.append({
                "section": title,
                "question_id": int(df_test.iloc[idx]["question_id"]),
                "image_id": img_id,
                "question": questions[idx],
                "reference": ref,
                "reference_votes": votes,
                "predictions": pdict,
            })

    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return cases_json


def main():
    FULL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."

    df_test = pd.read_parquet(FULL_CACHE_DIR / "test_records.parquet")
    image_ids = df_test["image_id"].to_numpy(dtype=np.int64)
    answer_types = df_test["answer_type"].astype(str).str.lower().to_numpy()

    # Precompute question buckets once (vectorized over 214,354 questions)
    q_low = df_test["question"].astype(str).str.strip().str.lower().tolist()
    qbuckets = np.empty(len(q_low), dtype=object)
    for i, q in enumerate(q_low):
        if q.startswith(("what color", "what colour")):
            qbuckets[i] = "what_color"
        elif q.startswith("how many"):
            qbuckets[i] = "how_many"
        elif q.startswith(("what is", "what are", "what kind", "what type", "which")):
            qbuckets[i] = "object_attr"
        elif q.startswith(("where", "who")):
            qbuckets[i] = "where_who"
        else:
            qbuckets[i] = "other_q"

    ref_norm_list = [normalize_vqa_answer(r) for r in df_test["reference"].tolist()]

    with (FULL_CACHE_DIR / "official_val_pairs.json").open("r", encoding="utf-8") as f:
        official_pairs = np.array(json.load(f), dtype=np.int64)
    small_slice_mask = np.load(FULL_CACHE_DIR / "small_test_slice_mask.npy")
    with (FULL_CACHE_DIR / "cache_meta.json").open("r", encoding="utf-8") as f:
        cache_meta = json.load(f)

    # Load previous small-sample metrics if present for scaling plot
    small_metrics_path = PROJECT_DIR / "results" / "metrics.json"
    small_metrics = json.loads(small_metrics_path.read_text(encoding="utf-8")) if small_metrics_path.exists() else None

    # Prepare 16 raw val2014 images from zip for exact online parity + batch-1 latency
    with zipfile.ZipFile(FULL_DOWNLOADS_DIR / "val2014.zip", "r") as zf:
        imgs_16 = [decode_center_crop_224(zf.read(f"val2014/COCO_val2014_{int(i):012d}.jpg")) for i in image_ids[:16]]
    pixels_16 = pixels_from_uint8(np.stack(imgs_16, axis=0), device)
    tokens_16 = torch.from_numpy(np.load(FULL_CACHE_DIR / "txt_tokens_test.npy")[:16].astype(np.int64))

    base_clip = load_clip_offline()
    text_prefix = FrozenTextPrefix(base_clip).to(device)

    metrics_map, scores_map, preds_map, confs_map, vocabs_map = {}, {}, {}, {}, {}
    histories, run_metas, efficiency_rows = {}, {}, []

    for v in VARIANT_ORDER:
        t0 = time.perf_counter()
        cfg = FULL_EXPERIMENTS[v]
        run_dir = FULL_RUNS_DIR / v
        ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        histories[v] = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        run_metas[v] = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        vocab = json.loads((FULL_CACHE_DIR / f"vocab_{cfg['vocab_size']}.json").read_text(encoding="utf-8"))
        vocabs_map[v] = vocab

        ans2idx = {a: i for i, a in enumerate(vocab)}
        ref_norm_idx = np.array([ans2idx.get(a, -1) for a in ref_norm_list], dtype=np.int32)

        model = VQATrainingModel(cfg, clip_model=base_clip).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        test_store = FullSplitStore("test", cfg, device)
        active_prefix = text_prefix if test_store.needs_text_online else None
        preds, confs, scores_tenths, cached_logits_16 = predict_full_test(model, active_prefix, test_store, batch_size=256)

        online = OnlineDeploymentModel(base_clip, model).to(device).eval()
        parity_diff = verify_online_parity(online, pixels_16, tokens_16, cached_logits_16, device)
        deploy_params = sum(p.numel() for p in online.parameters())
        lat_p50, _ = measure_online_latency_ms(online, pixels_16[:1], tokens_16[:1], device, warmup=20, repeats=100)
        macs = compute_exact_macs(cfg)

        m = compute_fast_metrics(preds, scores_tenths, vocab, answer_types, qbuckets, ref_norm_idx, official_pairs, small_slice_mask)
        m["best_epoch"] = int(ckpt["epoch"])
        m["best_dev_vqa_accuracy"] = float(ckpt["dev_vqa_accuracy"])
        m["online_parity_max_diff"] = parity_diff

        metrics_map[v] = m
        export_predictions(FULL_RESULTS_DIR, v, df_test, preds, scores_tenths, vocab)
        scores_map[v] = scores_tenths
        preds_map[v] = preds
        confs_map[v] = confs

        efficiency_rows.append({
            "variant": v,
            "name": cfg["name"],
            "vocab_size": cfg["vocab_size"],
            "deploy_params": deploy_params,
            "trainable_params": int(ckpt["trainable_params"]),
            "macs_per_sample": macs,
            "latency_p50_ms": round(lat_p50, 2),
            "peak_train_vram_mib": round(float(run_metas[v]["peak_allocated_mib"]), 1),
            "train_minutes": round(float(run_metas[v]["total_train_seconds"]) / 60.0, 2),
            "online_parity_diff": round(parity_diff, 5),
        })

        print(
            f"[Full Eval {v:7s}] Dev={m['best_dev_vqa_accuracy']:.2f}% (ep {m['best_epoch']:02d}) | "
            f"val2014 VQA={m['vqa_accuracy']:.2f}% (4504-slice={m['small_slice_4504_vqa_accuracy']:.2f}%) | "
            f"Y/N={m['by_answer_type']['yes/no']['vqa_accuracy']:.2f}% "
            f"Num={m['by_answer_type']['number']['vqa_accuracy']:.2f}% "
            f"Other={m['by_answer_type']['other']['vqa_accuracy']:.2f}% | "
            f"Color={m['by_question_bucket']['what_color']['vqa_accuracy']:.2f}% "
            f"Count={m['by_question_bucket']['how_many']['vqa_accuracy']:.2f}% | "
            f"Pairs={m['pairs_both_correct']:,}/{m['pairs_total']:,} ({m['pairs_both_correct_pct']:.1f}%) | "
            f"Lat={lat_p50:.2f}ms | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        del model, online, test_store
        torch.cuda.empty_cache()

    abc_shas = {run_metas[v]["head_init_sha256"] for v in ("A", "B", "C")}
    assert len(abc_shas) == 1, f"A/B/C head init mismatch: {abc_shas}"

    # Paired image-cluster bootstrap across all 40,504 val2014 images
    comparisons = {}
    for key, (v1, v2) in (
        ("B_minus_A", ("A", "B")),
        ("C_minus_B", ("B", "C")),
        ("D_minus_C", ("C", "D")),
        ("E_minus_D", ("D", "E")),
        ("E_minus_C", ("C", "E")),
        ("E3000_minus_E", ("E", "E_v3000")),
        ("E3000_minus_C", ("C", "E_v3000")),
    ):
        comparisons[key] = paired_image_bootstrap(image_ids, scores_map[v1], scores_map[v2], trials=4000)

    summary_rows = []
    for v in VARIANT_ORDER:
        m = metrics_map[v]
        summary_rows.append({
            "variant": v,
            "model": FULL_EXPERIMENTS[v]["name"],
            "vocab": FULL_EXPERIMENTS[v]["vocab_size"],
            "best_epoch": m["best_epoch"],
            "dev_vqa_pct": round(m["best_dev_vqa_accuracy"], 2),
            "val2014_vqa_pct": round(m["vqa_accuracy"], 2),
            "slice_4504_vqa_pct": round(m["small_slice_4504_vqa_accuracy"], 2),
            "top1_pct": round(m["top1_accuracy"], 2),
            "invocab_vqa_pct": round(m["invocab_vqa_accuracy"], 2),
            "invocab_macro_f1_pct": round(m["invocab_macro_f1"], 2),
            "yes_no_pct": round(m["by_answer_type"]["yes/no"]["vqa_accuracy"], 2),
            "number_pct": round(m["by_answer_type"]["number"]["vqa_accuracy"], 2),
            "other_pct": round(m["by_answer_type"]["other"]["vqa_accuracy"], 2),
            "what_color_pct": round(m["by_question_bucket"]["what_color"]["vqa_accuracy"], 2),
            "how_many_pct": round(m["by_question_bucket"]["how_many"]["vqa_accuracy"], 2),
            "pairs_both_correct": m["pairs_both_correct"],
            "pairs_total": m["pairs_total"],
            "pairs_pct": round(m["pairs_both_correct_pct"], 2),
        })
    write_csv(FULL_RESULTS_DIR / "comparison_table.csv", summary_rows)
    write_csv(FULL_RESULTS_DIR / "efficiency.csv", efficiency_rows)

    plot_training_curves(histories, FULL_RESULTS_DIR / "training_curves.png")
    plot_answer_type_bars(metrics_map, FULL_RESULTS_DIR / "accuracy_by_answer_type.png")
    plot_scaling_and_pairs(metrics_map, small_metrics, FULL_RESULTS_DIR / "scaling_and_pairs.png")
    cases = plot_qualitative_from_zip(df_test, official_pairs, preds_map, confs_map, scores_map, vocabs_map, FULL_RESULTS_DIR / "qualitative_examples.png")

    (FULL_RESULTS_DIR / "qualitative_examples.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    (FULL_RESULTS_DIR / "bootstrap_ci.json").write_text(json.dumps(comparisons, indent=2, ensure_ascii=False), encoding="utf-8")
    (FULL_RESULTS_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "dataset": cache_meta,
                "abc_head_init_sha256": next(iter(abc_shas)),
                "variants": metrics_map,
                "comparisons": comparisons,
                "efficiency": efficiency_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    v1000 = cache_meta["vocabularies"]["1000"]["test"]
    v3000 = cache_meta["vocabularies"]["3000"]["test"]
    lines = [
        "# 第 15 题 · ViT-B/32 系列实验（422,295 道训练候选题）",
        "",
        f"- **硬件与框架**：`{cache_meta['preflight']['gpu']}`，PyTorch `{cache_meta['preflight']['torch']}` (CUDA `{cache_meta['preflight']['cuda']}`)，FP16 混合精度。",
        f"- **官方全量划分（按图严格互斥）**：`train2014` 切分为 **78,783 图训练**（{cache_meta['splits']['train']['questions']:,} 题）+ **4,000 图验证**（{cache_meta['splits']['dev']['questions']:,} 题）；**完整官方 `val2014`（40,504 图 / 214,354 题，含 {len(official_pairs):,} 对官方互补同问换图对）**作为公开留出评估集。",
        f"- **词表理论上限（完整 val2014）**：Top-1000 上限 **{v1000['fixed_vocab_oracle_pct']:.2f}%**（代价 {v1000['vocab_cost_pp']:.2f} pp）；Top-3000 上限 **{v3000['fixed_vocab_oracle_pct']:.2f}%**（代价 {v3000['vocab_cost_pp']:.2f} pp）；全人工上限 {v1000['all_human_oracle_pct']:.2f}%。",
        f"- **计分口径** 采用 {cache_meta.get('evaluation', 'legacy_all_normalized')} 与十人留一法（0 / 0.3 / 0.6 / 0.9 / 1.0）。A/B/C 分类头初始权重 SHA-256 严格一致。",
        "",
        "## 一、完整官方 val2014 主结果表（214,354 题）",
        "",
        "| 模型 | 词表 | 最佳轮次 | Dev VQA % | **val2014 VQA %** | 同 4504 题切片 % | Yes/No % | Number % | Other % | What color % | How many % | Macro-F1 % | 官方同问换图双满分 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['model']} | {r['vocab']} | {r['best_epoch']} | {r['dev_vqa_pct']:.2f} | **{r['val2014_vqa_pct']:.2f}** | "
            f"{r['slice_4504_vqa_pct']:.2f} | {r['yes_no_pct']:.2f} | {r['number_pct']:.2f} | {r['other_pct']:.2f} | "
            f"{r['what_color_pct']:.2f} | {r['how_many_pct']:.2f} | {r['invocab_macro_f1_pct']:.2f} | "
            f"{r['pairs_both_correct']:,}/{r['pairs_total']:,} ({r['pairs_pct']:.1f}%) |"
        )

    lines.extend(["", "## 二、模型间得分差异（40,504 图聚类 4,000 次成对 Bootstrap 95% CI）", ""])
    for key, label in (
        ("B_minus_A", "B − A（加入冻结 CLIP 图像特征）"),
        ("C_minus_B", "C − B（解冻 CLIP 文本末 1 层）"),
        ("D_minus_C", "D − C（融合归一化 + FiLM 残差 + 先验偏置 + Sum-BCE + Cosine + 文本末 2 层）"),
        ("E_minus_D", "E − D（7×7 空间 Patch 跨模态注意力 + 视觉/文本双塔末 2 层微调）"),
        ("E_minus_C", "E − C（同 1,000 词表相对原仓库最佳 C 组总提升）"),
        ("E3000_minus_E", "E-3000 − E（词表扩至 3,000 类，训练题增加 10,968 道）"),
        ("E3000_minus_C", "E-3000 − C（ViT-B/32 系列相对 C 的组合改进）"),
    ):
        c = comparisons[key]
        lines.append(f"- **{label}**：**{c['difference_pp']:+.2f} pp**，95% CI `[{c['ci95_low_pp']:+.2f}, {c['ci95_high_pp']:+.2f}]`")

    lines.extend([
        "",
        "## 三、复杂度、延迟与显存效率表（Batch=1, 224×224 图像, 32 Tokens）",
        "",
        "| 模型 | 部署参数量 | 可训练参数量 | 单样本 MACs (G) | 在线中位延迟 (ms) | 训练峰值显存 (MiB) | 训练用时 (min) | 在线/缓存误差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for e in efficiency_rows:
        lines.append(
            f"| {e['name']} | {e['deploy_params']:,} | {e['trainable_params']:,} | "
            f"{e['macs_per_sample']/1e9:.3f} | {e['latency_p50_ms']:.2f} | "
            f"{e['peak_train_vram_mib']:.0f} | {e['train_minutes']:.2f} | {e['online_parity_diff']:.2e} |"
        )

    (FULL_RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Done] Full VQA v2 evaluation report and figures saved to {FULL_RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
