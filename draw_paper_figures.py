"""Generate publication-grade vector PDF + PNG figures for the upgraded 8-model IEEE Conference report
(ViT-B/32 A..E-3000 + CLIP ViT-L/14@336 MaskCLIP D-L336 & E-L336)."""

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
    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    blue = ("#edf4fb", "#29628a")
    green = ("#e7f6f1", "#167866")
    orange = ("#fcf1e5", "#bd642b")

    def node(x, y, w, title, body, colors, height=0.18):
        draw_box(ax, x, y, w, height, title, body, fc=colors[0], ec=colors[1],
                 title_fs=10.0, sub_fs=8.5, pad=0.005)
    for x, h in [(0.012, "1   CLIP encoders"), (0.298, "2   Spatial features"), (0.645, "3   Answer classifier")]:
        ax.text(x, 0.96, h, weight="bold", fontsize=10.5, color="#183650", va="center")
    node(0.012, 0.63, 0.224, "Full image   336 × 336", "Frozen ViT-L/14", blue)
    node(0.012, 0.17, 0.224, "English question", "32 tokens, 10 frozen blocks", blue)
    node(0.298, 0.70, 0.276, "Value projection", "24 × 24 patches pooled to 12 × 12", green)
    node(0.298, 0.40, 0.276, "Semantic grounding", "Frozen text anchor, learned scale", green)
    node(0.298, 0.10, 0.276, "Cross-attention", "Tuned text suffix, 2 attention layers", orange)
    node(0.645, 0.61, 0.34, "Global image and question", "Drop image and product together (p = 0.25)", blue)
    node(0.645, 0.33, 0.34, "Seven normalized feature streams", "Gated residual MLP, 1,024 hidden units", orange)
    node(0.645, 0.05, 0.34, "3,000 answer scores", "Choose the highest logit", orange)
    for x1,y1,x2,y2 in [(.242,.72,.292,.79),(.242,.26,.292,.49),(.242,.26,.292,.19),
                         (.435,.69,.435,.59),(.58,.49,.639,.46),(.58,.19,.639,.38),
                         (.815,.602,.815,.519),(.815,.323,.815,.238)]:
        draw_arrow(ax,x1,y1,x2,y2)
    ax.plot([.585,.61,.61],[.79,.79,.22], lw=1.1, c="#167866")
    draw_arrow(ax,.61,.22,.58,.22,color="#167866")
    draw_arrow(ax,.61,.72,.64,.72,color="#167866")
    ax.text(.012,.046, "Blue  frozen inputs and global features", fontsize=8.0, color="#29628a")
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
    axes[0].set_title("(a) Image-Disjoint Dev VQA Accuracy (21,462 QA)", weight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("VQA Accuracy (%)")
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
    axes[0].set_ylabel("VQA Accuracy (%)")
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
    axes[1].set_title("(b) Accuracy by question prefix", weight="bold")
    axes[1].set_xticks(x2, blabels)
    axes[1].set_ylabel("VQA Accuracy (%)")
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
    axes[0].set_title("(a) Data & Backbone Scaling on Identical 4,504 Questions", weight="bold")
    axes[0].set_xticks(x, ["A", "B", "C", "D", "E(1k)", "E-3k", "D-L336", "E-L336"], fontsize=7.6)
    axes[0].set_ylabel("VQA Accuracy (%)")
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
        "Bike color, image 1",
        "Bike color, image 2",
        "Yellow vases",
        "Animal count",
    ]
    show_v = ["A", "C", "E_v3000", "E_L336"]

    for col, (c, attn_12, ttl) in enumerate(zip(cases, attns, titles)):
        local = PROJECT_DIR / "demo_samples" / f"val2014_{int(c['image_id']):012d}.jpg"
        if local.is_file():
            raw = local.read_bytes()
        else:
            with zipfile.ZipFile(FULL_DOWNLOADS_DIR / "val2014.zip") as zf:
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


def make_fig6_ablation():
    folder = PROJECT_DIR / "p1_results" / "pilot"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.42), layout="constrained")
    names = [("E_L336", "E-L336", "#006b60", "o"),
             ("E_L336_no_drop", "Without global dropout", "#386fa4", "^"),
             ("E_L336_no_ground", "Without grounding", "#a64b2a", "s")]
    for k, label, color, marker in names:
        history = json.loads((folder / "ablation" / f"{k}_history.json").read_text(encoding="utf8"))
        axes[0].plot([x["epoch"] for x in history], [x["dev_vqa_accuracy"] for x in history],
                     label=label, color=color, marker=marker, lw=1.9, markersize=4.5)
    axes[0].set(xticks=range(1,9), xlabel="Training epoch", ylabel="Dev VQA accuracy (%)", ylim=(41.5,58.5))
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=False)
    axes[0].set_title("(a) Separate training runs on 8,000 images", weight="bold", fontsize=10.5)
    data = json.loads((folder / "blend" / "dev.json").read_text(encoding="utf8"))
    grid = sorted((float(w), a) for w, a in data["dev_by_E_weight"].items())
    x,y = zip(*grid)
    idx = x.index(data["selected_E_weight"])
    axes[1].plot(x,y,color="#176558",marker="o",lw=1.9,markersize=5)
    axes[1].set(xticks=np.arange(0.5,1.01,0.1),xlabel="E-L336 weight",ylabel="Dev VQA accuracy (%)")
    axes[1].set_title("(b) Blending the full-training checkpoints", weight="bold", fontsize=10.5)
    axes[1].scatter([x[idx]],[y[idx]],color="#b35027",s=50,zorder=4)
    axes[1].annotate(f"{y[idx]:.2f}% at {x[idx]:.2f}",xy=(x[idx], y[idx]),xytext=(0.72, min(y)+.29),
                     arrowprops={"arrowstyle":"->","color":"#b35027"},fontsize=9,color="#833917")
    axes[1].set_ylim(min(y)-0.08,max(y)+0.10)
    for ax in axes:
        style_ax(ax)
    save_both(fig, "fig6_ablation")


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
    make_fig6_ablation()
    print(f"[Done] Wrote six figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
