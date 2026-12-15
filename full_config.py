"""Configuration for the full VQA v2 + MS COCO 2014 experiment suite."""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
_local_root = PROJECT_DIR / ".vqa-data-dir"
_default = _local_root.read_text(encoding="utf-8-sig").strip() if _local_root.is_file() else PROJECT_DIR / "data"
FULL_DATA_DIR = Path(os.environ.get("VQA_DATA_DIR", _default)).expanduser().resolve()
FULL_DOWNLOADS_DIR = FULL_DATA_DIR / "downloads"
FULL_CACHE_DIR = FULL_DATA_DIR / "cache"
ASSETS_DIR = PROJECT_DIR / "demo_assets"
# Point a fresh training run at its own directory to preserve published checkpoints.
EXPERIMENT_DIR = Path(os.environ.get("VQA_EXPERIMENT_DIR", PROJECT_DIR)).expanduser().resolve()
FULL_RUNS_DIR = EXPERIMENT_DIR / "full_runs"
FULL_RESULTS_DIR = EXPERIMENT_DIR / "full_results"
P1_RESULTS_DIR = Path(os.environ.get("VQA_P1_RESULTS_DIR", EXPERIMENT_DIR / "p1_results")).expanduser().resolve()

SMALL_TEST_IDS = ASSETS_DIR / "small_test_question_ids.json"

CLIP_MODEL_NAME = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MAX_TEXT_LEN = 32
SPLIT_LAYER = 10
SEED = 42
DEV_IMAGES = 4000         # Carved strictly image-disjoint from official train2014 (82,783 imgs -> 78,783 train + 4,000 dev)
CHUNK_IMAGES = 5000       # ~378 MiB per vis_h10 chunk -> fits directly on GPU with < 400 MB CPU RAM

FULL_EXPERIMENTS = {
    "A": {
        "name": "A: Question-Only Baseline",
        "short": "A  Question only",
        "arch": "baseline_A",
        "vocab_size": 1000,
        "epochs": 10,
        "batch_size": 128,
        "head_lr": 3e-4,
        "backbone_lr": 0.0,
        "cross_lr": 0.0,
        "weight_decay": 0.01,
        "loss": "mean_bce",
        "scheduler": "constant",
        "prior_bias_init": False,
        "unfreeze_text_blocks": 0,
        "unfreeze_vision_blocks": 0,
        "use_vision": False,
        "use_spatial": False,
    },
    "B": {
        "name": "B: Frozen Global Fusion",
        "short": "B  Frozen fusion",
        "arch": "baseline_B",
        "vocab_size": 1000,
        "epochs": 10,
        "batch_size": 128,
        "head_lr": 3e-4,
        "backbone_lr": 0.0,
        "cross_lr": 0.0,
        "weight_decay": 0.01,
        "loss": "mean_bce",
        "scheduler": "constant",
        "prior_bias_init": False,
        "unfreeze_text_blocks": 0,
        "unfreeze_vision_blocks": 0,
        "use_vision": True,
        "use_spatial": False,
    },
    "C": {
        "name": "C: Global Fusion + Last Text Block",
        "short": "C  Tuned text-1",
        "arch": "baseline_C",
        "vocab_size": 1000,
        "epochs": 10,
        "batch_size": 128,
        "head_lr": 3e-4,
        "backbone_lr": 1e-5,
        "cross_lr": 0.0,
        "weight_decay": 0.01,
        "loss": "mean_bce",
        "scheduler": "constant",
        "prior_bias_init": False,
        "unfreeze_text_blocks": 1,
        "unfreeze_vision_blocks": 0,
        "use_vision": True,
        "use_spatial": False,
    },
    "D": {
        "name": "D: Improved Global Fusion + Recipe",
        "short": "D  Norm-FiLM + Recipe",
        "arch": "improved_global",
        "vocab_size": 1000,
        "epochs": 8,
        "batch_size": 128,
        "head_lr": 1.2e-3,
        "backbone_lr": 3e-5,
        "cross_lr": 0.0,
        "weight_decay": 0.02,
        "loss": "sum_bce",
        "scheduler": "warmup_cosine",
        "prior_bias_init": True,
        "unfreeze_text_blocks": 2,
        "unfreeze_vision_blocks": 0,
        "use_vision": True,
        "use_spatial": False,
    },
    "E": {
        "name": "E: Spatial Patch Cross-Attn + Dual-Tower",
        "short": "E  Spatial XAttn (1k)",
        "arch": "spatial_xattn",
        "vocab_size": 1000,
        "epochs": 8,
        "batch_size": 128,
        "head_lr": 1.2e-3,
        "cross_lr": 5e-4,
        "backbone_lr": 2.5e-5,
        "weight_decay": 0.02,
        "loss": "sum_bce",
        "scheduler": "warmup_cosine",
        "prior_bias_init": True,
        "unfreeze_text_blocks": 2,
        "unfreeze_vision_blocks": 2,
        "use_vision": True,
        "use_spatial": True,
    },
    "E_v3000": {
        "name": "E-3000: Spatial Patch Cross-Attn (Top-3000)",
        "short": "E-3k Spatial XAttn (3k)",
        "arch": "spatial_xattn",
        "vocab_size": 3000,
        "epochs": 8,
        "batch_size": 128,
        "head_lr": 1.2e-3,
        "cross_lr": 5e-4,
        "backbone_lr": 2.5e-5,
        "weight_decay": 0.02,
        "loss": "sum_bce",
        "scheduler": "warmup_cosine",
        "prior_bias_init": True,
        "unfreeze_text_blocks": 2,
        "unfreeze_vision_blocks": 2,
        "use_vision": True,
        "use_spatial": True,
    },
}

VARIANT_ORDER = ["A", "B", "C", "D", "E", "E_v3000"]
