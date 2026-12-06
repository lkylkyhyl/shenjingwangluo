"""Shared paths, constants, and experiment configurations."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("E:/神经网络与深度学习/大作业15/data/processed")
IMAGE_DIR = Path("E:/神经网络与深度学习/大作业15/data/images")
CACHE_DIR = PROJECT_DIR / "cache"
RUNS_DIR = PROJECT_DIR / "runs"
RESULTS_DIR = PROJECT_DIR / "results"

CLIP_MODEL_NAME = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MAX_TEXT_LEN = 32
SPLIT_LAYER = 10  # First 10 Transformer blocks (0..9) frozen & cached; last 2 (10..11) trainable
SEED = 42

EXPERIMENTS = {
    "A": {
        "name": "A: Question-Only Baseline",
        "short": "A  Question only",
        "arch": "baseline_A",
        "vocab_size": 1000,
        "epochs": 20,
        "batch_size": 64,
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
        "epochs": 20,
        "batch_size": 64,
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
        "epochs": 20,
        "batch_size": 64,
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
        "epochs": 25,
        "batch_size": 64,
        "head_lr": 1e-3,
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
        "epochs": 25,
        "batch_size": 64,
        "head_lr": 1e-3,
        "cross_lr": 4e-4,
        "backbone_lr": 2e-5,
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
        "epochs": 25,
        "batch_size": 64,
        "head_lr": 1e-3,
        "cross_lr": 4e-4,
        "backbone_lr": 2e-5,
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
