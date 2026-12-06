"""Generate publication-grade vector PDF + PNG figures for the upgraded 8-model IEEE Conference report
(ViT-B/32 A..E-3000 + CLIP ViT-L/14@336 Register-Free MaskCLIP D-L336 & E-L336)."""

import io
import json
from pathlib import Path
from textwrap import fill
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

from full_config import FULL_DOWNLOADS_DIR, FULL_EXPERIMENTS, FULL_RESULTS_DIR, FULL_RUNS_DIR, PROJECT_DIR, VARIANT_ORDER
from l336_config import L336_EXPERIMENTS, L336_RESULTS_DIR, L336_RUNS_DIR, L336_VARIANT_ORDER

FIG_DIR = PROJECT_DIR / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ALL_VARIANTS = VARIANT_ORDER + L336_VARIANT_ORDER  # 8 models: A, B, C, D, E, E_v3000, D_L336, E_L336

SHORT_LABELS = {
    "A": "A  Q-only",
    "B": "B  Frozen (B/32)",
    "C": "C  Text-1 (B/32)",
    "D": "D  FiLM (B/32)",
    "E": "E  XAttn 1k (B/32)",
    "E_v3000": "E-3k XAttn (B/32)",
    "D_L336": "D-L336 Global (L/14)",
    "E_L336": "E-L336 MaskCLIP (L/14)",
}

COLORS = {
    "A": "#6c7a89",
    "B": "#3b71ca",
    "C": "#1b4f72",
    "D": "#e67e22",
    "E": "#c0392b",
    "E_v3000": "#8e44ad",
    "D_L336": "#0d9488",
    "E_L336": "#047857",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#aeb8c4")
    ax.grid(axis="y", alpha=0.22, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#eef4fb", ec="#2c5282", lw=1.2, title_fs=8.2, sub_fs=6.8, title_color="#1a202c", pad=0.007):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.013",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_fs, weight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center", fontsize=sub_fs, color="#334155", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, weight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.2, rad=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"),
        zorder=5,
    )


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 5.25))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Three crisp group panels
    ax.add_patch(FancyBboxPatch((0.010, 0.245), 0.340, 0.73, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#f8fafc", edgecolor="#cbd5e1", linestyle="--", lw=1.0, zorder=1))
    ax.text(0.180, 0.948, "CLIP ViT-L/14@336 Dual Encoders (E-L336)", ha="center", va="center", fontsize=8.2, weight="bold", color="#0f3d3e")

    ax.add_patch(FancyBboxPatch((0.372, 0.245), 0.312, 0.73, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#f0fdf4", edgecolor="#86efac", linestyle="--", lw=1.0, zorder=1))
    ax.text(0.528, 0.948, "Dual-Path MaskCLIP 12×12 Spatial Interaction", ha="center", va="center", fontsize=8.2, weight="bold", color="#065f46")

    ax.add_patch(FancyBboxPatch((0.706, 0.245), 0.284, 0.73, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#fdf4f5", edgecolor="#eab8be", linestyle="--", lw=1.0, zorder=1))
    ax.text(0.848, 0.948, "Anti-Shortcut 7-Stream Fusion Head", ha="center", va="center", fontsize=8.2, weight="bold", color="#9b2c2c")

    # Vision stream (top-left)
    draw_box(ax, 0.020, 0.705, 0.132, 0.165, "Full-Resize Image", "RGB 336×336 (No Crop)\n24-Blk ViT-L (Frozen)", fc="#edf2f7", ec="#64748b", title_fs=7.9, sub_fs=6.5)
    draw_box(ax, 0.188, 0.705, 0.148, 0.165, "Register-Free Output", "L24 CLS v_global [768]\nMaskCLIP V-Proj [144,768]", fc="#d1fae5", ec="#059669", title_fs=7.9, sub_fs=6.4)
    draw_arrow(ax, 0.160, 0.788, 0.180, 0.788)

    # Text stream (bottom-left)
    draw_box(ax, 0.020, 0.300, 0.132, 0.165, "Question Input", "≤32 BPE Tokens\nBlocks 0–9 (Frozen)", fc="#edf2f7", ec="#64748b", title_fs=7.9, sub_fs=6.5)
    draw_box(ax, 0.188, 0.300, 0.148, 0.165, "Dual Text Suffix", "Frozen Anchor q_clip [768]\nTuned Blk 10–11 → [32,768]", fc="#dbeafe", ec="#2563eb", title_fs=7.9, sub_fs=6.4)
    draw_arrow(ax, 0.160, 0.382, 0.180, 0.382)

    # Cache efficiency note
    ax.text(0.180, 0.578, "Chunked FP16 Cache (891 MB/chunk, 27.5 GB)\nOnline Text Prefix (0 GB) · Peak Train 3.00 GiB", ha="center", va="center", fontsize=6.5,
            color="#475569", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", lw=0.8), zorder=4)

    # Middle: Open-Vocab Grounding (top) + 2-Layer Cross-Attn (middle) + Masked/Spatial Pools (bottom)
    draw_box(ax, 0.392, 0.720, 0.272, 0.145, "Open-Vocab Semantic Grounding", "softmax(τ·V_mc·q_clip) → v_ground [768]\nLearnable τ → 60.0 (Immune to Collapse)", fc="#dcfce7", ec="#15803d", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, 0.392, 0.505, 0.272, 0.155, "2-Layer 12-Head Cross-Attention", "Q = Tuned Text [32,768]  KV = 144 MaskCLIP\n+ 2D Pos Emb + FFN (No CLS Leakage)", fc="#ffedd5", ec="#d97706", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, 0.392, 0.285, 0.272, 0.155, "Masked Text & Q-Guided Pools", "Valid-Token Pool → f_cross [768]\nQ-Guided 12-Head Attn → v_att [768]", fc="#fef3c7", ec="#d97706", title_fs=7.8, sub_fs=6.5)

    # Clean non-crossing arrows from encoders to middle interaction
    draw_arrow(ax, 0.344, 0.790, 0.384, 0.790, color="#059669")
    draw_arrow(ax, 0.344, 0.745, 0.384, 0.585, color="#059669", rad=0.08)
    draw_arrow(ax, 0.344, 0.425, 0.384, 0.760, color="#2563eb", rad=-0.12)
    draw_arrow(ax, 0.344, 0.380, 0.384, 0.550, color="#2563eb", rad=-0.06)
    draw_arrow(ax, 0.344, 0.340, 0.384, 0.340, color="#2563eb")
    draw_arrow(ax, 0.528, 0.498, 0.528, 0.448, color="#b45309")

    # Global CLS skip arrow cleanly above top boxes
    draw_arrow(ax, 0.262, 0.880, 0.848, 0.880, color="#0f766e", rad=-0.042)
    ax.text(0.555, 0.903, "Global CLS v_global [768] & q_global [768] (Global-Stream Modality Dropout p = 0.25)", ha="center", va="center", fontsize=6.7, color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=5)

    # Right: Fusion & classifier
    draw_box(ax, 0.722, 0.680, 0.252, 0.185, "7-Stream LayerNorm Concat", "[v_cls, q, v_cls⊙q (Drop 0.25),\n v_att, f_cross, v_ground, v_ground⊙q]\n→ 5,376-d", fc="#fee2e2", ec="#dc2626", title_fs=7.8, sub_fs=6.4)
    draw_box(ax, 0.722, 0.472, 0.252, 0.148, "Gated Residual MLP", "Linear(5376→1024) + Sigmoid Gate\n+ ResBlock(1024) + Drop(0.35)", fc="#fce7f3", ec="#be185d", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, 0.722, 0.285, 0.252, 0.135, "Prior-Bias Classifier", "Linear(1024 → 3,000)\nSum Soft-BCE + Sigmoid Conf.", fc="#ede9fe", ec="#7c3aed", title_fs=7.8, sub_fs=6.5)

    draw_arrow(ax, 0.672, 0.785, 0.714, 0.785, color="#15803d")
    draw_arrow(ax, 0.672, 0.365, 0.714, 0.735, color="#b45309", rad=-0.10)
    draw_arrow(ax, 0.848, 0.672, 0.848, 0.628, color="#9b2c2c")
    draw_arrow(ax, 0.848, 0.464, 0.848, 0.428, color="#7c3aed")

    # Bottom 8-model progression ladder (fits cleanly inside [0.012, 0.988])
    ax.text(0.012, 0.198, "Controlled 8-Model Progression on Complete Official VQA v2 val2014 (214,354 Questions): ViT-B/32 (A–E-3k) → ViT-L/14@336 (D-L336, E-L336)",
            ha="left", va="center", fontsize=8.0, weight="bold", color="#1e293b")
    ladder = [
        ("A: Q-Only", "40.09%", COLORS["A"]),
        ("B: Frozen", "49.85%", COLORS["B"]),
        ("C: Text-1", "53.97%", COLORS["C"]),
        ("D: FiLM", "59.69%", COLORS["D"]),
        ("E: XAttn 1k", "62.41%", COLORS["E"]),
        ("E-3000", "63.48%", COLORS["E_v3000"]),
        ("D-L336", "62.17%", COLORS["D_L336"]),
        ("E-L336 ★", "68.11%", COLORS["E_L336"]),
    ]
    bw = 0.100
    gap = 0.023
    x0 = 0.018
    for idx, (lbl, acc, col) in enumerate(ladder):
        bx = x0 + idx * (bw + gap)
        fc_box = "#ecfdf5" if lbl.startswith("E-L336") else "white"
        draw_box(ax, bx, 0.030, bw, 0.122, lbl, f"val: {acc}", fc=fc_box, ec=col, lw=1.8 if idx == 7 else 1.4,
                 title_fs=7.3, sub_fs=6.8, title_color=col, pad=0.004)
        if idx < len(ladder) - 1:
            draw_arrow(ax, bx + bw + 0.005, 0.091, bx + bw + gap - 0.005, 0.091, color="#475569", lw=1.05)

    save_both(fig, "fig1_architecture")


def make_fig2_training_curves():
    histories = {v: json.loads((FULL_RUNS_DIR / v / "history.json").read_text(encoding="utf-8")) for v in VARIANT_ORDER}
    for v in L336_VARIANT_ORDER:
        histories[v] = json.loads((L336_RUNS_DIR / v / "history.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), layout="constrained")

    for v in ALL_VARIANTS:
        h = histories[v]
        eps = [r["epoch"] for r in h]
        accs = [r["dev_vqa_accuracy"] for r in h]
        ls = "--" if v == "D_L336" else "-"
        lw = 2.4 if v == "E_L336" else 1.75
        mk = "s" if v in L336_VARIANT_ORDER else "o"
        axes[0].plot(eps, accs, marker=mk, markersize=4.0, linewidth=lw, linestyle=ls, color=COLORS[v], label=SHORT_LABELS[v])
    axes[0].set_title("(a) Image-Disjoint Dev Official VQA Accuracy (21,462 QA)", weight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Official VQA Accuracy (%)")
    axes[0].set_xticks(range(1, 11))
    axes[0].set_ylim(25, 70.5)
    axes[0].legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, edgecolor="#e2e8f0", fontsize=7.0)
    style_ax(axes[0])

    for v in ALL_VARIANTS:
        h = histories[v]
        eps = [r["epoch"] for r in h]
        l0 = h[0]["train_loss"]
        rel = [r["train_loss"] / l0 for r in h]
        ls = "--" if v == "D_L336" else "-"
        lw = 2.3 if v == "E_L336" else 1.65
        mk = "s" if v in L336_VARIANT_ORDER else "o"
        axes[1].plot(eps, rel, marker=mk, markersize=3.8, linewidth=lw, linestyle=ls, color=COLORS[v], label=SHORT_LABELS[v])
    axes[1].set_title("(b) Relative Training Loss (Normalized by Epoch 1)", weight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss / Loss(Epoch 1)")
    axes[1].set_xticks(range(1, 11))
    axes[1].set_yscale("log")
    style_ax(axes[1])

    save_both(fig, "fig2_training_curves")


def make_fig3_answer_and_qtypes(all_metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained")
    n_m = len(ALL_VARIANTS)
    w = 0.102
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * w

    # (a) Answer types
    groups = ["Overall", "yes/no", "number", "other"]
    glabels = ["Overall", "Yes/No", "Number", "Other"]
    x = np.arange(len(groups))
    for off, v in zip(offsets, ALL_VARIANTS):
        m = all_metrics[v]
        vals = [m["vqa_accuracy"]] + [m["by_answer_type"][g]["vqa_accuracy"] for g in groups[1:]]
        bars = axes[0].bar(x + off, vals, w * 0.90, color=COLORS[v], label=SHORT_LABELS[v])
        axes[0].bar_label(bars, fmt="%.1f", padding=1.8, fontsize=5.8, rotation=90)
    axes[0].set_title("(a) Full val2014 Accuracy by Answer Type (214,354 QA)", weight="bold")
    axes[0].set_xticks(x, glabels)
    axes[0].set_ylabel("Official VQA Accuracy (%)")
    axes[0].set_ylim(0, 98)
    style_ax(axes[0])

    # (b) Fine-grained question buckets
    buckets = ["what_color", "how_many", "object_attr", "where_who"]
    blabels = ["What color\n(20.5k)", "How many\n(23.4k)", "Object / Attr\n(46.7k)", "Where / Who\n(8.5k)"]
    x2 = np.arange(len(buckets))
    for off, v in zip(offsets, ALL_VARIANTS):
        m = all_metrics[v]
        vals = [m["by_question_bucket"][b]["vqa_accuracy"] for b in buckets]
        bars = axes[1].bar(x2 + off, vals, w * 0.90, color=COLORS[v], label=SHORT_LABELS[v])
        axes[1].bar_label(bars, fmt="%.1f", padding=1.8, fontsize=5.8, rotation=90)
    axes[1].set_title("(b) Fine-Grained Question Types (E-L336: 75.0% Color, 57.0% Count)", weight="bold")
    axes[1].set_xticks(x2, blabels)
    axes[1].set_ylabel("Official VQA Accuracy (%)")
    axes[1].set_ylim(0, 88)
    style_ax(axes[1])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.11), fontsize=7.6)
    save_both(fig, "fig3_answer_and_question_types")


def make_fig4_scaling_and_pairs(all_metrics: dict, small_metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.15), layout="constrained", gridspec_kw={"width_ratios": [1.18, 1.0]})

    # (a) Data & Backbone Scaling on exact same 4,504 held-out questions
    x = np.arange(len(ALL_VARIANTS))
    w = 0.37
    small_vals = [small_metrics["variants"][v]["vqa_accuracy"] if v in small_metrics["variants"] else 0.0 for v in ALL_VARIANTS]
    full_slice = [all_metrics[v]["small_slice_4504_vqa_accuracy"] for v in ALL_VARIANTS]

    # Plot small-37k bars for the 6 ViT-B/32 variants, and full-422k bars for all 8 variants
    b1 = axes[0].bar(x[:6] - w / 2, small_vals[:6], w, color="#94a3b8", label="Small Train (37k QA, ViT-B/32)")
    b2 = axes[0].bar(x[:6] + w / 2, full_slice[:6], w, color="#c0392b", label="Full Train (422k QA, ViT-B/32)")
    b3 = axes[0].bar(x[6:], full_slice[6:], w * 1.15, color=["#0d9488", "#047857"], label="Full Train (422k QA, ViT-L/14@336)")
    axes[0].bar_label(b1, fmt="%.1f", padding=2, fontsize=6.7)
    axes[0].bar_label(b2, fmt="%.1f", padding=2, fontsize=6.7)
    axes[0].bar_label(b3, fmt="%.1f", padding=2, fontsize=7.4, weight="bold")
    axes[0].annotate(
        "Vocab crossover:\n1k>3k @ 37k\n3k>1k @ 422k",
        xy=(5 + w / 2, full_slice[5] + 4.8), xytext=(3.05, 69.2),
        fontsize=6.8, weight="bold", color="#7c2d12",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff7ed", ec="#ea580c", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.0),
    )
    axes[0].set_title("(a) Data & Backbone Scaling on Identical 4,504 Questions", weight="bold")
    axes[0].set_xticks(x, ["A", "B", "C", "D", "E(1k)", "E-3k", "D-L336", "E-L336"], fontsize=7.6)
    axes[0].set_ylabel("Official VQA Accuracy (%)")
    axes[0].set_ylim(0, 80)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.3)
    style_ax(axes[0])

    # (b) Official 95,114 Complementary Pairs
    y = np.arange(len(ALL_VARIANTS))
    pair_pcts = [all_metrics[v]["pairs_both_correct_pct"] for v in ALL_VARIANTS]
    pair_cnts = [all_metrics[v]["pairs_both_correct"] for v in ALL_VARIANTS]
    bars = axes[1].barh(y, pair_pcts, color=[COLORS[v] for v in ALL_VARIANTS], height=0.60)
    axes[1].set_yticks(y, [SHORT_LABELS[v] for v in ALL_VARIANTS], fontsize=7.8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Both-Correct Pair Rate (%)")
    axes[1].set_title("(b) Official val2014 Complementary Pairs (95,114 Pairs)", weight="bold")
    axes[1].set_xlim(0, 54)
    for idx, (bar, cnt, pct) in enumerate(zip(bars, pair_cnts, pair_pcts)):
        axes[1].text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2, f"{cnt:,} ({pct:.1f}%)",
                     va="center", fontsize=7.4, weight="bold" if idx == 7 else "normal")
    style_ax(axes[1])

    save_both(fig, "fig4_scaling_and_pairs")


def blend_attn_overlay(im: Image.Image, attn_12: np.ndarray) -> np.ndarray:
    base = im.convert("RGB")
    w, h = base.size
    a = np.asarray(attn_12, dtype=np.float32)
    a_min, a_max = float(a.min()), float(a.max())
    a_norm = (a - a_min) / (a_max - a_min) if a_max > a_min else np.zeros_like(a)
    a_vis = np.power(a_norm, 0.75)
    a_up = np.array(Image.fromarray((a_vis * 255.0).astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
    heat_rgb = (cm.turbo(a_up)[..., :3] * 255.0).astype(np.float32)
    base_np = np.array(base, dtype=np.float32)
    alpha = (0.10 + 0.60 * a_up)[..., None]
    return np.clip((1.0 - alpha) * base_np + alpha * heat_rgb, 0, 255).astype(np.uint8)


def make_fig5_qualitative():
    cases = json.loads((L336_RESULTS_DIR / "qualitative_examples_with_l336.json").read_text(encoding="utf-8"))
    attns = np.load(L336_RESULTS_DIR / "qualitative_attn_12x12.npy")  # [4, 12, 12]

    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.9))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.285, top=0.935, wspace=0.09, hspace=0.14)

    titles = [
        "Complementary Pair · Image 1",
        "Complementary Pair · Image 2",
        "Small Object (E-3k & E-L336)",
        "Counting Fixed (E-3k 3 → E-L336 2)",
    ]
    show_v = ["A", "C", "E_v3000", "E_L336"]

    with zipfile.ZipFile(FULL_DOWNLOADS_DIR / "val2014.zip", "r") as zf:
        for col, (c, attn_12, ttl) in enumerate(zip(cases, attns, titles)):
            raw = zf.read(f"val2014/COCO_val2014_{int(c['image_id']):012d}.jpg")
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                axes[0, col].imshow(rgb)
                axes[0, col].set_title(ttl, loc="left", fontsize=8.8, weight="bold", color="#1e3a5f", pad=4)
                axes[0, col].axis("off")

                ov = blend_attn_overlay(rgb, attn_12)
                axes[1, col].imshow(ov)
                axes[1, col].set_title("E-L336 12×12 MaskCLIP Attention", loc="left", fontsize=8.0, color="#065f46", pad=3)
                axes[1, col].axis("off")

            x0 = axes[1, col].get_position().x0
            fig.text(x0, 0.245, fill(c["question"], 33), ha="left", va="top", fontsize=8.2, weight="bold")
            fig.text(x0, 0.188, f"GT: {c['reference']} ({c['reference_votes']}/10)", ha="left", va="top", fontsize=7.8, color="#111827")
            for r_i, v in enumerate(show_v):
                pr = c["predictions"][v]
                lbl = "E-3k" if v == "E_v3000" else ("E-L336" if v == "E_L336" else v)
                txt = f"{lbl}: {pr['answer']} ({pr['confidence']:.2f}) · VQA {pr['vqa_score']:.1f}"
                fig.text(x0, 0.155 - 0.031 * r_i, txt, ha="left", va="top", fontsize=7.6, color=COLORS[v],
                         weight="bold" if v == "E_L336" else "normal")

    save_both(fig, "fig5_qualitative_cases")


def main():
    full_metrics = json.loads((FULL_RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    l336_metrics = json.loads((L336_RESULTS_DIR / "metrics_l336.json").read_text(encoding="utf-8"))
    small_metrics = json.loads((PROJECT_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))

    all_metrics = dict(full_metrics["variants"])
    all_metrics.update(l336_metrics["variants"])

    make_fig1_architecture()
    make_fig2_training_curves()
    make_fig3_answer_and_qtypes(all_metrics)
    make_fig4_scaling_and_pairs(all_metrics, small_metrics)
    make_fig5_qualitative()
    print(f"[Done] Regenerated 5 upgraded 8-model PDF + PNG figures in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
