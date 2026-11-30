"""Figures made from the recorded curves and actual held-out predictions."""

from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np

from .files import image_path
from .model import read_image


COLORS = {"A": "#65748a", "B": "#2459b3", "C": "#ad510d"}
LABELS = {"A": "A   Question only", "B": "B   Frozen fusion", "C": "C   Tuned fusion"}


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#c2cbd7")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)


def training_figure(path, histories):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for variant, history in histories.items():
        epochs = [row["epoch"] for row in history]
        for axis, key in zip(axes, ("train_bce", "dev_vqa_accuracy")):
            axis.plot(epochs, [row[key] for row in history], marker="o", markersize=4,
                      linewidth=1.9, color=COLORS[variant], label=LABELS[variant])
    axes[0].set_title("Training loss")
    axes[0].set_ylabel("Binary cross-entropy (log scale)")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
    axes[1].set_title("Model selection split")
    axes[1].set_ylabel("VQA accuracy (%)")
    axes[1].legend(loc="best", frameon=False, fontsize=9)
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_xticks(epochs)
        style_axis(axis)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def answer_type_figure(path, metrics):
    keys = ("Overall", "yes/no", "number", "other")
    x = np.arange(len(keys))
    figure, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for i, (variant, row) in enumerate(metrics.items()):
        scores = [row["vqa_accuracy"], *(row["by_answer_type"][key]["vqa_accuracy"] for key in keys[1:])]
        bars = axis.bar(x + (i - 1) * 0.24, scores, 0.22, color=COLORS[variant], label=LABELS[variant])
        axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8, color="#243751")
    axis.set_title("VQA accuracy on the held-out images", pad=14)
    axis.set_xticks(x, ["All questions", "Yes / no", "Number", "Other"])
    axis.set_ylabel("VQA accuracy (%)")
    axis.set_ylim(0, 100)
    axis.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=9)
    style_axis(axis)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def case_figure(path, root, cases):
    figure, axes = plt.subplots(1, len(cases), figsize=(12.3, 5.0), squeeze=False)
    figure.subplots_adjust(left=0.035, right=0.965, bottom=0.34, top=0.82, wspace=0.12)
    figure.suptitle("Held-out VQA examples", x=0.035, y=0.97, ha="left", weight="bold", fontsize=18)
    for axis, case in zip(axes[0], cases):
        axis.set_title(case["section"], loc="left", fontsize=11, weight="bold", color="#193652", pad=8)
        axis.imshow(read_image(image_path(root, "val2014", case["image_id"])))
        axis.axis("off")
        x = axis.get_position().x0
        figure.text(x, 0.26, fill(case["question"], 41), ha="left", va="top", fontsize=10, weight="bold")
        figure.text(x, 0.16, f"Reference  {case['reference']}  ({case['reference_votes']}/10 votes)",
                    ha="left", va="top", fontsize=9)
        for row, (variant, prediction) in enumerate(case["predictions"].items()):
            text = f"{variant}  {prediction['answer']}  ·  VQA {prediction['score']:.1f}"
            figure.text(x, 0.123 - 0.034 * row, text, ha="left", va="top", fontsize=9, color=COLORS[variant])
    figure.text(0.965, 0.951, "VQA v2 annotations · MS COCO val2014 images",
                ha="right", va="top", fontsize=8, color="#65748a")
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
