"""Configuration for the CLIP ViT-L/14@336 Full VQA v2 upgrade (D-L336 & E-L336)."""

from full_config import EXPERIMENT_DIR, FULL_DATA_DIR, FULL_DOWNLOADS_DIR, FULL_CACHE_DIR as BASE_CACHE_DIR
L336_CACHE_DIR = FULL_DATA_DIR / "cache_l336"     # New 336x336 MaskCLIP 12x12 + CLS cache (~27.5 GB)
L336_RUNS_DIR = EXPERIMENT_DIR / "full_runs_l336"
L336_RESULTS_DIR = EXPERIMENT_DIR / "full_results_l336"

CLIP_L336_NAME = "ViT-L-14-336-quickgelu"
CLIP_L336_PRETRAINED = "openai"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

IMAGE_SIZE_L336 = 336
GRID_RAW = 24             # Native 24x24 = 576 patches (14x14 px each)
GRID_POOLED = 12          # 2x2 avg-pooled -> 12x12 = 144 MaskCLIP patches
NUM_VISUAL_TOKENS = 1 + GRID_POOLED * GRID_POOLED  # 145 = [CLS] + 144 MaskCLIP spatial tokens
EMBED_DIM_L336 = 768
MAX_TEXT_LEN = 32
TEXT_SPLIT_LAYER = 10     # Fine-tune last 2 of 12 text blocks (layers 10, 11) + ln_final + text_projection
SEED = 42
CHUNK_IMAGES_L336 = 4000  # 4000 * 145 * 768 * 2B = ~891 MB/chunk -> fits cleanly in GPU & low host RAM

L336_EXPERIMENTS = {
    "D_L336": {
        "name": "D-L336: ViT-L/14@336 Global Norm-FiLM (Top-3000)",
        "short": "D-L336 Global (3k)",
        "arch": "l336_global",
        "vocab_size": 3000,
        "epochs": 8,
        "batch_size": 128,
        "head_lr": 1.0e-3,
        "backbone_lr": 2.5e-5,
        "cross_lr": 0.0,
        "weight_decay": 0.02,
        "loss": "sum_bce",
        "scheduler": "warmup_cosine",
        "prior_bias_init": True,
        "unfreeze_text_blocks": 2,
        "global_drop": 0.0,
        "use_vision": True,
        "use_spatial": False,
    },
    "E_L336": {
        "name": "E-L336: ViT-L/14@336 MaskCLIP 12x12 Spatial Cross-Attn (Top-3000)",
        "short": "E-L336 MaskCLIP XAttn (3k)",
        "arch": "l336_spatial",
        "vocab_size": 3000,
        "epochs": 8,
        "batch_size": 128,
        "head_lr": 1.0e-3,
        "cross_lr": 4.0e-4,
        "backbone_lr": 2.5e-5,
        "weight_decay": 0.02,
        "loss": "sum_bce",
        "scheduler": "warmup_cosine",
        "prior_bias_init": True,
        "unfreeze_text_blocks": 2,
        "global_drop": 0.25,   # Jointly mask the global image and global image-text product.
        "use_vision": True,
        "use_spatial": True,
    },
}

L336_VARIANT_ORDER = ["D_L336", "E_L336"]

# Keep the original two-model evaluation and published weights independent.
ABLATION_ORDER = ["E_L336", "E_L336_no_drop", "E_L336_no_ground"]
L336_EXPERIMENTS["E_L336_no_drop"] = dict(
    L336_EXPERIMENTS["E_L336"], name="E-L336 without global dropout", short="No global dropout", global_drop=0.0)
L336_EXPERIMENTS["E_L336_no_ground"] = dict(
    L336_EXPERIMENTS["E_L336"], name="E-L336 without the grounding stream", short="No grounding", use_grounding=False)
