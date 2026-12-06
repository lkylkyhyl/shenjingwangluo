"""Evaluate all trained variants on held-out test set, verify online parity, benchmark efficiency, and export figures."""

import csv
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import (
    CACHE_DIR,
    DATA_DIR,
    EXPERIMENTS,
    IMAGE_DIR,
    MAX_TEXT_LEN,
    RESULTS_DIR,
    RUNS_DIR,
    VARIANT_ORDER,
)
from extract_cache import preprocess_center_crop_batch
from models import (
    OnlineDeploymentModel,
    VQATrainingModel,
    compute_exact_macs,
    load_clip_offline,
    measure_online_latency_ms,
)
from train_experiments import CachedSplitData
from vqa_scoring import (
    evaluate_full_metrics,
    normalize_vqa_answer,
    paired_image_bootstrap,
)


COLORS = {
    "A": "#6c7a89",
    "B": "#3b71ca",
    "C": "#1b4f72",
    "D": "#e67e22",
    "E": "#c0392b",
    "E_v3000": "#8e44ad",
}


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
def predict_test_cached(model: VQATrainingModel, data: CachedSplitData, batch_size: int = 128):
    model.eval()
    n = len(data)
    all_cpu = torch.arange(n, dtype=torch.long)
    all_gpu = all_cpu.to(data.device)
    preds_all, confs_all, logits_first16 = [], [], None
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            v_in, t_in, eos, _ = data.get_batch(all_cpu[start:end], all_gpu[start:end])
            logits = model(v_in, t_in, eos).float()
            if start == 0:
                logits_first16 = logits[:16].cpu()
            vals, idx = logits.max(dim=-1)
            preds_all.append(idx.cpu().numpy())
            confs_all.append(vals.sigmoid().cpu().numpy())
    return np.concatenate(preds_all), np.concatenate(confs_all), logits_first16


@torch.inference_mode()
def verify_online_parity(online_model: OnlineDeploymentModel, pixels_16: torch.Tensor, tokens_16: torch.Tensor, cached_logits_16: torch.Tensor, device: torch.device) -> float:
    px = pixels_16.to(device) if online_model.use_vision else None
    tk = tokens_16.to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        online_logits = online_model(px, tk).float().cpu()
    max_diff = float((online_logits - cached_logits_16).abs().max().item())
    return max_diff


def plot_training_curves(histories: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")
    for v in VARIANT_ORDER:
        hist = histories[v]
        eps = [r["epoch"] for r in hist]
        val_accs = [r["val_vqa_accuracy"] for r in hist]
        axes[0].plot(eps, val_accs, marker="o", markersize=3.8, linewidth=2.0, color=COLORS[v], label=EXPERIMENTS[v]["short"])
    axes[0].set_title("Validation VQA Accuracy Across Epochs", fontsize=12, weight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Official VQA Accuracy (%)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.8)
    style_ax(axes[0])

    # Normalized training loss progress (relative to epoch 1) so mean_bce & sum_bce are both clear
    for v in VARIANT_ORDER:
        hist = histories[v]
        eps = [r["epoch"] for r in hist]
        l0 = hist[0]["train_loss"]
        rel = [r["train_loss"] / l0 for r in hist]
        axes[1].plot(eps, rel, marker="o", markersize=3.5, linewidth=1.8, color=COLORS[v], label=EXPERIMENTS[v]["short"])
    axes[1].set_title("Relative Training Loss (Normalized by Epoch 1)", fontsize=12, weight="bold")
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
        bars = ax.bar(x + off, vals, width * 0.92, color=COLORS[v], label=EXPERIMENTS[v]["short"])
        ax.bar_label(bars, fmt="%.1f", padding=2.5, fontsize=7.2, rotation=90)
    ax.set_title("Held-Out Test VQA Accuracy by Answer Type (4,504 Questions)", fontsize=12.5, weight="bold", pad=16)
    ax.set_xticks(x, labels, fontsize=10.5)
    ax.set_ylabel("Official VQA Accuracy (%)")
    ax.set_ylim(0, 90)
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=9)
    style_ax(ax)
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_question_buckets_and_pairs(metrics_map: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), layout="constrained", gridspec_kw={"width_ratios": [1.55, 1.0]})

    buckets = ["what_color", "how_many", "object_attr", "where_who"]
    blabels = ["What color", "How many", "Object / Attr", "Where / Who"]
    x = np.arange(len(buckets))
    w = 0.13
    offsets = (np.arange(len(VARIANT_ORDER)) - (len(VARIANT_ORDER) - 1) / 2.0) * w
    for off, v in zip(offsets, VARIANT_ORDER):
        vals = [metrics_map[v]["by_question_bucket"][b]["vqa_accuracy"] for b in buckets]
        bars = axes[0].bar(x + off, vals, w * 0.92, color=COLORS[v], label=EXPERIMENTS[v]["short"])
        axes[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=6.8, rotation=90)
    axes[0].set_title("Fine-Grained Question Types (Held-Out Test)", fontsize=11.5, weight="bold")
    axes[0].set_xticks(x, blabels)
    axes[0].set_ylabel("Official VQA Accuracy (%)")
    axes[0].set_ylim(0, 72)
    axes[0].legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
    style_ax(axes[0])

    # Same-question different-image pair both-correct rate
    y = np.arange(len(VARIANT_ORDER))
    pair_pcts = [metrics_map[v]["pairs_both_correct_pct"] for v in VARIANT_ORDER]
    pair_cnts = [metrics_map[v]["pairs_both_correct"] for v in VARIANT_ORDER]
    pair_tot = metrics_map["A"]["pairs_total"]
    bars = axes[1].barh(y, pair_pcts, color=[COLORS[v] for v in VARIANT_ORDER], height=0.6)
    axes[1].set_yticks(y, [EXPERIMENTS[v]["short"] for v in VARIANT_ORDER], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Both-Correct Pair Rate (%)")
    axes[1].set_title(f"Same-Question Diff-Image ({pair_tot} Pairs)", fontsize=11.5, weight="bold")
    axes[1].set_xlim(0, max(pair_pcts) * 1.28)
    for bar, cnt, pct in zip(bars, pair_cnts, pair_pcts):
        axes[1].text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2, f"{cnt}/{pair_tot} ({pct:.1f}%)", va="center", fontsize=8.5)
    style_ax(axes[1])

    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_qualitative_examples(records, pairs, pred_rows_map, scores_map, path: Path):
    # Pick 4 informative cases:
    # 1 & 2: Same-question diff-image pair where E gets both 1.0 (different answers) & A fails at least one
    pair_pick = None
    for l, r in pairs:
        if (
            scores_map["E"][l] == 10
            and scores_map["E"][r] == 10
            and pred_rows_map["E"][l]["prediction"] != pred_rows_map["E"][r]["prediction"]
            and (scores_map["A"][l] < 10 or scores_map["A"][r] < 10)
        ):
            pair_pick = (l, r)
            break
    if pair_pick is None:
        pair_pick = pairs[0]

    # 3: Spatial/Counting/Color improvement where E gets 1.0 and C gets 0.0
    improve_pick = None
    for i, rec in enumerate(records):
        q = rec["question"].strip().lower()
        if (q.startswith("how many") or q.startswith("what color")) and scores_map["E"][i] == 10 and scores_map["C"][i] == 0:
            improve_pick = i
            break
    if improve_pick is None:
        improve_pick = next(i for i in range(len(records)) if scores_map["E"][i] == 10 and scores_map["C"][i] == 0)

    # 4: Real failure case (counting or OOV) where E fails (0.0)
    fail_pick = None
    for i, rec in enumerate(records):
        q = rec["question"].strip().lower()
        if q.startswith("how many") and scores_map["E"][i] == 0 and len(rec["question"]) < 60:
            fail_pick = i
            break
    if fail_pick is None:
        fail_pick = next(i for i in range(len(records)) if scores_map["E"][i] == 0)

    selected = [
        (pair_pick[0], "Same question · Image 1"),
        (pair_pick[1], "Same question · Image 2"),
        (improve_pick, "Spatial gain (E vs C)"),
        (fail_pick, "Failure case (Counting)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.4), squeeze=False)
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.38, top=0.83, wspace=0.12)
    fig.suptitle("Held-Out Test Qualitative Examples (Answer · Confidence · Official VQA Score)", x=0.025, y=0.96, ha="left", weight="bold", fontsize=14.5)

    show_variants = ["A", "C", "D", "E"]
    cases_json = []
    for ax, (idx, title) in zip(axes[0], selected):
        rec = records[idx]
        img_file = IMAGE_DIR / f"{int(rec['id_image'])}.jpg"
        with Image.open(img_file) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(title, loc="left", fontsize=10.5, weight="bold", color="#1b3b5a", pad=6)
        ax.axis("off")

        x0 = ax.get_position().x0
        ref = normalize_vqa_answer(rec["mc_answer"])
        votes = sum(1 for a in rec["answers"] if normalize_vqa_answer(a) == ref)
        fig.text(x0, 0.31, fill(rec["question"], 34), ha="left", va="top", fontsize=9.2, weight="bold")
        fig.text(x0, 0.21, f"GT: {ref} ({votes}/10)", ha="left", va="top", fontsize=8.6, color="#222222")
        preds_dict = {}
        for row_i, v in enumerate(show_variants):
            pr = pred_rows_map[v][idx]
            preds_dict[v] = {"answer": pr["prediction"], "confidence": pr["confidence"], "vqa_score": pr["vqa_score"]}
            txt = f"{v}: {pr['prediction']} ({pr['confidence']:.2f}) · VQA {pr['vqa_score']:.1f}"
            fig.text(x0, 0.17 - 0.036 * row_i, txt, ha="left", va="top", fontsize=8.4, color=COLORS[v])

        cases_json.append({
            "section": title,
            "question_id": int(rec["question_id"]),
            "id_image": int(rec["id_image"]),
            "question": rec["question"],
            "reference": ref,
            "reference_votes": votes,
            "predictions": preds_dict,
        })

    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    return cases_json


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."

    df_test = pd.read_parquet(DATA_DIR / "test.parquet")
    test_records = df_test.to_dict(orient="records")
    image_ids = df_test["id_image"].to_numpy(dtype=np.int64)

    with (CACHE_DIR / "test_pairs.json").open("r", encoding="utf-8") as f:
        test_pairs = [tuple(p) for p in json.load(f)]
    with (CACHE_DIR / "cache_meta.json").open("r", encoding="utf-8") as f:
        cache_meta = json.load(f)

    # Prepare 16 raw test images + tokens for exact online parity check & latency benchmark
    with (DATA_DIR / "image_memmap_index.json").open("r", encoding="utf-8") as f:
        mm_meta = json.load(f)
    id_to_row = {int(k): int(v) for k, v in mm_meta["id_to_row"].items()}
    mm = np.memmap(DATA_DIR / "images_240.npy", dtype=np.uint8, mode="r", shape=tuple(mm_meta["shape"]))
    mm_rows_16 = [id_to_row[int(r["id_image"])] for r in test_records[:16]]
    pixels_16 = preprocess_center_crop_batch(mm[mm_rows_16], device)
    tokens_16 = torch.from_numpy(np.load(CACHE_DIR / "txt_tokens_test.npy")[:16].astype(np.int64))

    base_clip = load_clip_offline()

    metrics_map = {}
    scores_map = {}
    pred_rows_map = {}
    efficiency_rows = []
    histories = {}
    run_metas = {}

    for v in VARIANT_ORDER:
        cfg = EXPERIMENTS[v]
        run_dir = RUNS_DIR / v
        ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        with (run_dir / "history.json").open("r", encoding="utf-8") as f:
            histories[v] = json.load(f)
        with (run_dir / "run_meta.json").open("r", encoding="utf-8") as f:
            run_metas[v] = json.load(f)
        with (CACHE_DIR / f"vocab_{cfg['vocab_size']}.json").open("r", encoding="utf-8") as f:
            vocab = json.load(f)

        model = VQATrainingModel(cfg, clip_model=base_clip).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        test_data = CachedSplitData("test", cfg, device)
        pred_idx, pred_conf, cached_logits_16 = predict_test_cached(model, test_data)

        # Online deployment model: parity check + true params + true batch-1 latency
        online = OnlineDeploymentModel(base_clip, model).to(device).eval()
        parity_diff = verify_online_parity(online, pixels_16, tokens_16, cached_logits_16, device)
        deploy_params = sum(p.numel() for p in online.parameters())
        lat_p50, _ = measure_online_latency_ms(online, pixels_16[:1], tokens_16[:1], device, warmup=20, repeats=100)
        macs = compute_exact_macs(cfg)

        m, scores_tenths = evaluate_full_metrics(pred_idx, vocab, test_records, test_pairs)
        m["best_epoch"] = int(ckpt["epoch"])
        m["best_val_vqa_accuracy"] = float(ckpt["val_vqa_accuracy"])
        m["online_parity_max_diff"] = parity_diff
        metrics_map[v] = m
        scores_map[v] = scores_tenths

        pred_rows = []
        for i, rec in enumerate(test_records):
            pred_rows.append({
                "question_id": int(rec["question_id"]),
                "id_image": int(rec["id_image"]),
                "question": rec["question"],
                "question_type": rec["question_type"],
                "answer_type": rec["answer_type"],
                "reference": normalize_vqa_answer(rec["mc_answer"]),
                "prediction": vocab[int(pred_idx[i])],
                "confidence": round(float(pred_conf[i]), 6),
                "vqa_score": int(scores_tenths[i]) / 10.0,
            })
        pred_rows_map[v] = pred_rows
        write_csv(RESULTS_DIR / f"predictions_{v}.csv", pred_rows)

        efficiency_rows.append({
            "variant": v,
            "name": cfg["name"],
            "vocab_size": cfg["vocab_size"],
            "deploy_params": deploy_params,
            "trainable_params": int(ckpt["trainable_params"]),
            "macs_per_sample": macs,
            "latency_p50_ms": round(lat_p50, 2),
            "peak_train_vram_mib": round(float(run_metas[v]["peak_allocated_mib"]), 1),
            "train_seconds": round(float(run_metas[v]["total_train_seconds"]), 1),
            "online_parity_diff": round(parity_diff, 5),
        })

        print(
            f"[Eval {v:7s}] Val={m['best_val_vqa_accuracy']:.2f}% (ep {m['best_epoch']:02d}) | "
            f"Test VQA={m['vqa_accuracy']:.2f}% (Y/N={m['by_answer_type']['yes/no']['vqa_accuracy']:.2f}%, "
            f"Num={m['by_answer_type']['number']['vqa_accuracy']:.2f}%, "
            f"Other={m['by_answer_type']['other']['vqa_accuracy']:.2f}%) | "
            f"Color={m['by_question_bucket']['what_color']['vqa_accuracy']:.2f}% | "
            f"Count={m['by_question_bucket']['how_many']['vqa_accuracy']:.2f}% | "
            f"Pairs={m['pairs_both_correct']}/{m['pairs_total']} | "
            f"Lat={lat_p50:.2f}ms | ParityDiff={parity_diff:.2e}",
            flush=True,
        )
        del model, online, test_data
        torch.cuda.empty_cache()

    # Check identical head initialization SHA across A, B, C
    abc_shas = {run_metas[v]["head_init_sha256"] for v in ("A", "B", "C")}
    assert len(abc_shas) == 1, f"A/B/C head init mismatch: {abc_shas}"

    # Paired image-cluster bootstrap 95% CIs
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

    # Export CSV tables
    summary_rows = []
    for v in VARIANT_ORDER:
        m = metrics_map[v]
        summary_rows.append({
            "variant": v,
            "model": EXPERIMENTS[v]["name"],
            "vocab": EXPERIMENTS[v]["vocab_size"],
            "best_epoch": m["best_epoch"],
            "val_vqa_pct": round(m["best_val_vqa_accuracy"], 2),
            "test_vqa_pct": round(m["vqa_accuracy"], 2),
            "test_top1_pct": round(m["top1_accuracy"], 2),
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
    write_csv(RESULTS_DIR / "comparison_table.csv", summary_rows)
    write_csv(RESULTS_DIR / "efficiency.csv", efficiency_rows)

    # Generate figures
    plot_training_curves(histories, RESULTS_DIR / "training_curves.png")
    plot_answer_type_bars(metrics_map, RESULTS_DIR / "accuracy_by_answer_type.png")
    plot_question_buckets_and_pairs(metrics_map, RESULTS_DIR / "question_bucket_and_pairs.png")
    cases = plot_qualitative_examples(test_records, test_pairs, pred_rows_map, scores_map, RESULTS_DIR / "qualitative_examples.png")

    with (RESULTS_DIR / "qualitative_examples.json").open("w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)
    with (RESULTS_DIR / "bootstrap_ci.json").open("w", encoding="utf-8") as f:
        json.dump(comparisons, f, indent=2, ensure_ascii=False)
    with (RESULTS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": cache_meta,
                "abc_head_init_sha256": next(iter(abc_shas)),
                "variants": metrics_map,
                "comparisons": comparisons,
                "efficiency": efficiency_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Export Markdown summary
    v1000 = cache_meta["vocabularies"]["1000"]["test"]
    v3000 = cache_meta["vocabularies"]["3000"]["test"]
    lines = [
        "# 第 15 题：分类式图文视觉问答改进实验汇总",
        "",
        f"- **硬件与框架**：`{cache_meta['preflight']['gpu']}`，PyTorch `{cache_meta['preflight']['torch']}` (CUDA `{cache_meta['preflight']['cuda']}`)，FP16 混合精度。",
        f"- **数据集（按图严格互斥）**：VQA v2 本地子集 — 训练集 6,898 图 / 36,984 题，验证集 869 图 / 5,024 题，留出测试集 869 图 / 4,504 题（含 {len(test_pairs)} 对同问换图异答测试对）。",
        f"- **词表理论上限（测试集）**：Top-1000 上限 **{v1000['fixed_vocab_oracle_pct']:.2f}%**（代价 {v1000['vocab_cost_pp']:.2f} pp）；Top-3000 上限 **{v3000['fixed_vocab_oracle_pct']:.2f}%**（代价 {v3000['vocab_cost_pp']:.2f} pp）；全人工上限 {v1000['all_human_oracle_pct']:.2f}%。",
        "- **计分口径**：严格采用官方 VQA v2 规范化 + 十人留一法（0 / 0.3 / 0.6 / 0.9 / 1.0）。A/B/C 分类头初始权重 SHA-256 严格一致。",
        "",
        "## 一、主结果对比表（Held-Out Test，4,504 题）",
        "",
        "| 模型 | 词表 | 最佳轮次 | Val VQA % | Test VQA % | Yes/No % | Number % | Other % | What color % | How many % | Macro-F1 % | 同问换图双满分 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['model']} | {r['vocab']} | {r['best_epoch']} | {r['val_vqa_pct']:.2f} | **{r['test_vqa_pct']:.2f}** | "
            f"{r['yes_no_pct']:.2f} | {r['number_pct']:.2f} | {r['other_pct']:.2f} | "
            f"{r['what_color_pct']:.2f} | {r['how_many_pct']:.2f} | {r['invocab_macro_f1_pct']:.2f} | "
            f"{r['pairs_both_correct']}/{r['pairs_total']} ({r['pairs_pct']:.1f}%) |"
        )

    lines.extend(["", "## 二、逐级消融差值（4,000 次按图像聚类成对 Bootstrap 95% CI）", ""])
    comp_labels = [
        ("B_minus_A", "B − A（加入冻结 CLIP 图像特征）"),
        ("C_minus_B", "C − B（解冻 CLIP 文本末层，原仓库最佳方案）"),
        ("D_minus_C", "D − C（融合头归一化 + FiLM 残差 + 先验偏置 + Sum-BCE + Cosine + 文本末 2 层）"),
        ("E_minus_D", "E − D（保留 7×7 空间 Patch + 2 层跨模态注意力 + 视觉/文本双塔末 2 层微调）"),
        ("E_minus_C", "E − C（同 1,000 词表下，相对原仓库最佳 C 组的总净提升）"),
        ("E3000_minus_E", "E-3000 − E（词表扩展消融：Top-1000 → Top-3000）"),
        ("E3000_minus_C", "E-3000 − C（最终模型相对原仓库最佳 C 组的总提升）"),
    ]
    for key, label in comp_labels:
        c = comparisons[key]
        lines.append(
            f"- **{label}**：**{c['difference_pp']:+.2f} pp**，95% CI `[{c['ci95_low_pp']:+.2f}, {c['ci95_high_pp']:+.2f}]`"
        )

    lines.extend([
        "",
        "## 三、复杂度、延迟与显存效率表（Batch=1, 224×224 图像, 32 Tokens）",
        "",
        "| 模型 | 部署参数量 | 可训练参数量 | 单样本 MACs (G) | 在线中位延迟 (ms) | 训练峰值显存 (MiB) | 训练用时 (s) | 在线/缓存最大误差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for e in efficiency_rows:
        lines.append(
            f"| {e['name']} | {e['deploy_params']:,} | {e['trainable_params']:,} | "
            f"{e['macs_per_sample'] / 1e9:.3f} | {e['latency_p50_ms']:.2f} | "
            f"{e['peak_train_vram_mib']:.0f} | {e['train_seconds']:.1f} | {e['online_parity_diff']:.2e} |"
        )

    lines.extend([
        "",
        "## 四、生成图表",
        "",
        "- `training_curves.png` · `accuracy_by_answer_type.png` · `question_bucket_and_pairs.png` · `qualitative_examples.png`",
        "",
    ])
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Done] All evaluation artifacts exported to {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
