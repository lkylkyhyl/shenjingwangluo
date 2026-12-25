"""
Interactive Bilingual (ZH / EN) Gradio Web Studio for Topic 15: Multimodal VQA v2.

Fuses the P0/P1 reproducible backend (portable SHA-256-verified demo_assets/ vocabularies,
exact CLIP 224 center-crop & 336 full-resize preprocessing parity, GPU prefix weight sharing,
dev-selected E-L336 + D-L336 ensemble at 68.47% official val2014, --open / --benchmark /
--export-examples CLI support) with the bilingual Light Scientific Studio UI (live ZH/EN
toggle, 3-column Bento layout, live 12x12 MaskCLIP attention controls, complementary-pair
dual-heatmap diagnostics, and interactive benchmark & IEEE paper figures explorer).
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import io
import json
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import statistics
import time
import zipfile

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image, ImageDraw
import torch

from demo_ui import (
    CUSTOM_CSS,
    PAPER_FIGURES_INFO,
    build_theme,
    get_answer_mode_choices,
    get_heatmap_mode_choices,
    get_paper_figure_choices,
    render_attention_telemetry,
    render_benchmark_dashboard,
    render_footer,
    render_hero_banner,
    render_image_caption,
    render_pair_verdict_and_table,
    render_paper_figure_caption,
    render_prediction_card,
    render_progression_table,
    render_section_header,
    t,
)
from full_config import (
    ASSETS_DIR as ASSETS,
    CLIP_MEAN,
    CLIP_STD,
    FULL_CACHE_DIR,
    FULL_DOWNLOADS_DIR,
    FULL_EXPERIMENTS,
    FULL_RESULTS_DIR,
    FULL_RUNS_DIR,
    MAX_TEXT_LEN,
    PROJECT_DIR,
)
from l336_config import (
    IMAGE_SIZE_L336,
    L336_EXPERIMENTS,
    L336_RUNS_DIR,
)
from l336_models import (
    TextPrefixFrozenL336,
    VQATrainingModelL336,
    extract_l336_visual_tokens,
    load_clip_l336_offline,
)
from models import (
    OnlineDeploymentModel,
    VQATrainingModel,
    load_clip_offline,
    load_tokenizer,
)

DEMO_SAMPLES_DIR = PROJECT_DIR / "demo_samples"
PAPER_FIGURES_DIR = PROJECT_DIR / "paper" / "figures"
B32_VARIANTS = ["A", "B", "C", "D", "E_v3000"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_LANG = "zh"
COLORMAP_CHOICES = ["Turbo", "Inferno", "Viridis"]

SELECTION_PATH = PROJECT_DIR / "p1_results" / "pilot" / "blend" / "dev.json"
if SELECTION_PATH.is_file():
    E_WEIGHT = float(json.loads(SELECTION_PATH.read_text(encoding="utf-8"))["selected_E_weight"])
else:
    E_WEIGHT = 0.70
if not 0.0 <= E_WEIGHT <= 1.0:
    raise ValueError(f"Selected ensemble weight out of range: {E_WEIGHT}")

QUICK_PROMPTS = [
    "What color is the bike?",
    "How many animals are in the picture?",
    "How many yellow vases?",
    "Is this indoors or outdoors?",
    "What is the person doing?",
]


def load_vocabulary(k: int) -> list[str]:
    """Load bundled SHA-256-verified ordered vocabulary from demo_assets/ (portable, offline)."""
    bundled = ASSETS / f"vocab_{k}.json"
    if bundled.is_file():
        words = json.loads(bundled.read_text(encoding="utf-8"))
        if len(words) != k or len(set(words)) != k:
            raise ValueError(f"Unexpected vocabulary size in {bundled}")
        hashes_path = ASSETS / "vocab_hashes.json"
        if hashes_path.is_file():
            expected = json.loads(hashes_path.read_text(encoding="utf-8"))
            actual = hashlib.sha256("\n".join(words).encode("utf-8")).hexdigest()
            if actual != expected[str(k)]:
                raise ValueError(f"Answer order differs from bundled vocabulary hash in {bundled}")
        return words

    for fallback in (FULL_CACHE_DIR / f"vocab_{k}.json", PROJECT_DIR / "cache" / f"vocab_{k}.json"):
        if fallback.is_file():
            return json.loads(fallback.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Could not find vocab_{k}.json in {ASSETS}, {FULL_CACHE_DIR}, or {PROJECT_DIR / 'cache'}")


def preprocess_pil_size(image: Image.Image, size: int) -> tuple[torch.Tensor, Image.Image]:
    """Match exact evaluation transforms: 224 CLIP center-crop for B/32; 336 full-image resize for L/14@336."""
    im = image.convert("RGB")
    if size == 224:
        w, h = im.size
        if w < h:
            nw, nh = 224, max(224, int(round(h * 224.0 / w)))
        else:
            nw, nh = max(224, int(round(w * 224.0 / h))), 224
        if (nw, nh) != im.size:
            im = im.resize((nw, nh), Image.BICUBIC)
        left, top = (nw - 224) // 2, (nh - 224) // 2
        view = im.crop((left, top, left + 224, top + 224))
    else:
        view = im.resize((size, size), Image.BICUBIC)
    arr = np.array(view, dtype=np.uint8, copy=True)
    x = torch.from_numpy(arr).unsqueeze(0).to(DEVICE)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CLIP_MEAN, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std, view


def tokenize_question(tokenizer, question: str) -> torch.Tensor:
    t77 = tokenizer([question.strip()])
    full_eos = int(t77[0].argmax().item())
    t32 = t77[:, :MAX_TEXT_LEN].clone()
    if full_eos >= MAX_TEXT_LEN:
        t32[0, MAX_TEXT_LEN - 1] = 49407
    return t32.to(DEVICE, dtype=torch.long)


def compute_attention_stats(attn_12x12: np.ndarray) -> dict[str, float | int]:
    """Compute interpretable quantitative telemetry from a 12x12 neural attention distribution."""
    a = np.asarray(attn_12x12, dtype=np.float64)
    p = np.clip(a, 0.0, None)
    total = float(p.sum())
    if total > 1e-12:
        p = p / total
    else:
        p = np.full_like(p, 1.0 / p.size)

    flat_idx = int(np.argmax(p))
    _, cols = p.shape
    pr, pc = divmod(flat_idx, cols)
    peak_val = float(p[pr, pc])
    entropy = -float(np.sum(p * np.log(p + 1e-12)))
    max_entropy = float(np.log(p.size))
    focus_score = float(np.clip(1.0 - (entropy / max_entropy), 0.0, 1.0)) if max_entropy > 0 else 0.0
    return {
        "peak_row": pr + 1,
        "peak_col": pc + 1,
        "peak_row0": pr,
        "peak_col0": pc,
        "peak_pct": peak_val * 100.0,
        "peak_vs_uniform": peak_val * float(p.size),
        "focus_score": focus_score,
    }


def render_attention_overlay(
    image: Image.Image,
    attn_12x12: np.ndarray,
    cmap_name: str = "Turbo",
    opacity: float = 0.65,
    show_grid: bool = True,
) -> tuple[Image.Image, dict[str, float | int]]:
    """Overlay smooth bicubic-upsampled 12x12 attention heatmap + optional 12x12 grid & peak crosshair."""
    base = image.convert("RGB")
    w, h = base.size
    a = np.asarray(attn_12x12, dtype=np.float32)
    stats = compute_attention_stats(a)

    a_min, a_max = float(a.min()), float(a.max())
    a_norm = (a - a_min) / (a_max - a_min) if a_max > a_min else np.zeros_like(a)
    a_vis = np.power(a_norm, 0.75)

    a_up = (
        np.array(
            Image.fromarray((a_vis * 255.0).astype(np.uint8)).resize((w, h), Image.BICUBIC),
            dtype=np.float32,
        )
        / 255.0
    )

    cmap = matplotlib.colormaps.get_cmap(cmap_name.lower())
    heat_rgb = (cmap(a_up)[..., :3] * 255.0).astype(np.float32)
    base_np = np.array(base, dtype=np.float32)

    op = float(np.clip(opacity, 0.15, 0.92))
    alpha = (0.08 + op * a_up)[..., None]
    blended = np.clip((1.0 - alpha) * base_np + alpha * heat_rgb, 0, 255).astype(np.uint8)
    out = Image.fromarray(blended)

    if show_grid:
        rgba = out.convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        grid_n = a.shape[0]

        for i in range(1, grid_n):
            gx = int(round(i * w / grid_n))
            gy = int(round(i * h / grid_n))
            draw.line([(gx, 0), (gx, h)], fill=(255, 255, 255, 52), width=1)
            draw.line([(0, gy), (w, gy)], fill=(255, 255, 255, 52), width=1)

        pr = int(stats["peak_row0"])
        pc = int(stats["peak_col0"])
        x0 = int(round(pc * w / grid_n))
        y0 = int(round(pr * h / grid_n))
        x1 = int(round((pc + 1) * w / grid_n))
        y1 = int(round((pr + 1) * h / grid_n))
        lw = max(2, min(4, int(round(min(w, h) / 180))))

        draw.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(15, 23, 42, 220), width=lw + 2)
        draw.rectangle([x0, y0, x1, y1], outline=(52, 211, 153, 255), width=lw)

        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        dot_r = max(3, min(6, int(round(min(w, h) / 140))))
        draw.ellipse([cx - dot_r - 1, cy - dot_r - 1, cx + dot_r + 1, cy + dot_r + 1], fill=(15, 23, 42, 220))
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(255, 255, 255, 255))

        out = Image.alpha_composite(rgba, overlay).convert("RGB")

    return out, stats


def extract_demo_samples() -> list[list]:
    """Load or extract unseen held-out val2014 qualitative examples for one-click demo."""
    DEMO_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    cases_path = FULL_RESULTS_DIR / "qualitative_examples.json"
    zip_path = FULL_DOWNLOADS_DIR / "val2014.zip"
    examples: list[list] = []
    if not cases_path.is_file():
        return examples

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    zf = zipfile.ZipFile(zip_path, "r") if zip_path.is_file() else None
    try:
        for case in cases:
            img_id = int(case["image_id"])
            out_img = DEMO_SAMPLES_DIR / f"val2014_{img_id:012d}.jpg"
            if not out_img.is_file() and zf is not None:
                raw = zf.read(f"val2014/COCO_val2014_{img_id:012d}.jpg")
                with Image.open(io.BytesIO(raw)) as im:
                    im.convert("RGB").save(out_img, format="JPEG", quality=92)
            if out_img.is_file():
                examples.append([str(out_img), case["question"]])
    finally:
        if zf is not None:
            zf.close()
    return examples


DEMO_EXAMPLES = extract_demo_samples()


def _load_weights(folder, name: str) -> dict:
    path = folder / name / "best.pt"
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(
            f"{name} 权重缺失（{path}），请在项目目录运行 python download_weights.py 或 git lfs pull。"
        )
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


@lru_cache(maxsize=1)
def load_demo():
    """
    Load all 7 neural checkpoints (A, B, C, D, E-3000, D-L336, E-L336) with frozen-prefix
    weight sharing on GPU, plus compute the dev-selected E+D ensemble (68.47%).
    Works seamlessly with either backbones/*.safetensors or local OpenCLIP cache.
    """
    torch.set_num_threads(4)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    vocabs = {k: load_vocabulary(k) for k in (1000, 3000)}
    tokenizer = load_tokenizer()

    print(
        f"[Demo] Loading 7 checkpoints (A, B, C, D, E-3000, D-L336, E-L336 + E+D Blend) onto {DEVICE}...",
        flush=True,
    )
    try:
        base = load_clip_offline()
    except Exception as exc:
        raise FileNotFoundError(
            "无法加载 CLIP ViT-B/32 主干。请先运行 python download_backbones.py 准备离线主干权重。"
        ) from exc

    models: dict[str, torch.nn.Module] = {}
    for name in B32_VARIANTS:
        trained = VQATrainingModel(FULL_EXPERIMENTS[name], clip_model=base)
        trained.load_state_dict(_load_weights(FULL_RUNS_DIR, name))
        model = OnlineDeploymentModel(base, trained)
        # Share frozen first-10 blocks across all B/32 variants on GPU to minimize VRAM.
        if models:
            for field in ("token_embedding", "positional_embedding", "text_prefix"):
                setattr(model, field, getattr(models["A"], field))
        if name not in ("A", "B"):
            for field in ("vis_conv1", "vis_class_emb", "vis_pos_emb", "vis_ln_pre", "vision_prefix"):
                setattr(model, field, getattr(models["B"], field))
        models[name] = model.to(DEVICE).eval()
    del base, trained

    try:
        large = load_clip_l336_offline()
    except Exception as exc:
        raise FileNotFoundError(
            "无法加载 CLIP ViT-L/14@336 主干。请先运行 python download_backbones.py 准备离线主干权重。"
        ) from exc

    prefix_dtype = torch.bfloat16 if use_bf16 else torch.float32
    prefix = TextPrefixFrozenL336(large).to(DEVICE, dtype=prefix_dtype).eval()
    for name in ("E_L336", "D_L336"):
        trained = VQATrainingModelL336(L336_EXPERIMENTS[name], clip_model=large)
        trained.load_state_dict(_load_weights(L336_RUNS_DIR, name))
        models[name] = trained.to(DEVICE).eval()
    large = large.to(DEVICE).eval()

    if DEVICE.type == "cuda":
        _d224 = torch.zeros((1, 3, 224, 224), device=DEVICE, dtype=torch.float32)
        _d336 = torch.zeros((1, 3, IMAGE_SIZE_L336, IMAGE_SIZE_L336), device=DEVICE, dtype=torch.float32)
        _dtk = tokenize_question(tokenizer, "what color is the bike")
        with torch.inference_mode():
            for _ in range(2):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    for name in B32_VARIANTS:
                        _m = models[name]
                        _ = _m(_d224 if _m.use_vision else None, _dtk)
                _ = l336_logits(large, prefix, models, _d336, _dtk, blend=True, maps=True)
        torch.cuda.synchronize(DEVICE)
        del _d224, _d336, _dtk
        device_label = torch.cuda.get_device_name(DEVICE).replace("NVIDIA GeForce ", "")
        vram_gb: float | None = torch.cuda.memory_allocated(DEVICE) / (1024 ** 3)
    else:
        device_label = "CPU"
        vram_gb = None

    print(
        f"[Demo] Ready! Loaded 7 checkpoints + E+D Blend ({E_WEIGHT:.0%}E+{1 - E_WEIGHT:.0%}D) on {device_label} "
        + (f"(VRAM={vram_gb:.2f} GiB) " if vram_gb is not None else "")
        + f"and {len(DEMO_EXAMPLES)} unseen val2014 samples.",
        flush=True,
    )
    return tokenizer, models, vocabs, large, prefix, device_label, vram_gb


def l336_logits(large, prefix, models, pixels, tokens, *, blend: bool = True, maps: bool = True):
    """Run shared frozen ViT-L/14@336 visual encoder + frozen text prefix for E-L336, D-L336, and E+D Blend."""
    eos = tokens.argmax(dim=-1)
    is_cuda = DEVICE.type == "cuda"
    use_bf16 = is_cuda and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
        vis = extract_l336_visual_tokens(large, pixels)
        if use_bf16:
            vis = vis.half().bfloat16()
        else:
            vis = vis.float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        hidden, anchor = prefix(tokens, eos)
        result = models["E_L336"](vis, hidden, anchor, eos, return_attn_map=maps)
        e, attn = result if maps else (result, None)
        predictions = {"E_L336": e.float()}
        if blend:
            d = models["D_L336"](vis[:, :1], hidden, anchor, eos).float()
            predictions["D_L336"] = d
            predictions["blend"] = torch.lerp(d, e.float(), E_WEIGHT)
    return predictions, attn


def logits_to_topk(logits: torch.Tensor, vocab: list[str], top_k: int = 5) -> list[tuple[str, float]]:
    vals, idxs = logits.topk(top_k)
    confs = vals.sigmoid().cpu().tolist()
    answers = [vocab[int(i)] for i in idxs.cpu().tolist()]
    return list(zip(answers, confs))


@torch.inference_mode()
def infer_all(image: Image.Image, question: str):
    """Run all 7 checkpoints + E+D Blend and return per-model records, Top-5 dict, timings, and 12x12 attention maps."""
    tokenizer, models, vocabs, large, prefix, device_label, _ = load_demo()
    tokens_32 = tokenize_question(tokenizer, question)
    px_224, _ = preprocess_pil_size(image, 224)
    px_336, _ = preprocess_pil_size(image, IMAGE_SIZE_L336)

    records: list[dict] = []
    for name in B32_VARIANTS:
        model = models[name]
        vocab = vocabs[FULL_EXPERIMENTS[name]["vocab_size"]]
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            logits = model(px_224 if model.use_vision else None, tokens_32)[0].float()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        ms = (time.perf_counter() - t0) * 1000.0
        topk = logits_to_topk(logits, vocab, top_k=3)
        records.append({
            "variant": name,
            "top1_ans": topk[0][0],
            "top1_conf": topk[0][1],
            "runners": topk[1:3],
            "latency_ms": ms,
        })

    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    t_l0 = time.perf_counter()
    preds_l336, attention = l336_logits(large, prefix, models, px_336, tokens_32, blend=True, maps=True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    ms_l336_total = (time.perf_counter() - t_l0) * 1000.0

    top5_by_mode = {k: logits_to_topk(t_logits[0], vocabs[3000], top_k=5) for k, t_logits in preds_l336.items()}
    for name in ("D_L336", "E_L336", "blend"):
        top5 = top5_by_mode[name]
        records.append({
            "variant": name,
            "top1_ans": top5[0][0],
            "top1_conf": top5[0][1],
            "runners": top5[1:3],
            "latency_ms": ms_l336_total,
        })

    maps_np = {k: v[0].float().cpu().numpy() for k, v in attention.items()}
    return top5_by_mode, records, maps_np, ms_l336_total, device_label


# ---------------------------------------------------------------------------
# Interactive UI Callbacks (100% Bilingual & Zero-GPU-Cost Visual/Mode Switching)
# ---------------------------------------------------------------------------
def _render_primary_views(cache_state: dict, primary_mode: str, lang: str) -> tuple[str, str]:
    mode = primary_mode if primary_mode in cache_state["top5_by_mode"] else "blend"
    top5 = cache_state["top5_by_mode"][mode]
    records = cache_state["records"]
    primary_ans = top5[0][0]
    agree_cnt = sum(1 for r in records if r["top1_ans"] == primary_ans)
    vision_overrides_a = records[0]["top1_ans"] != primary_ans

    pred_html = render_prediction_card(
        top5=top5,
        latency_ms=cache_state["latency_ms"],
        device_name=cache_state["device_label"],
        agree_cnt=agree_cnt,
        vision_overrides_a=vision_overrides_a,
        question=cache_state["question"],
        lang=lang,
        primary_mode=mode,
        e_weight=E_WEIGHT,
        total_models=len(records),
    )
    prog_html = render_progression_table(records, lang=lang, primary_mode=mode)
    return pred_html, prog_html


def predict_single(
    image: Image.Image | None,
    question: str,
    ans_mode: str,
    heatmap_mode: str,
    cmap_name: str,
    opacity: float,
    show_grid: bool,
    lang: str,
):
    if image is None or not question or not question.strip():
        return (
            render_prediction_card([], lang=lang, primary_mode=ans_mode, e_weight=E_WEIGHT),
            render_progression_table([], lang=lang, primary_mode=ans_mode),
            None,
            render_attention_telemetry(None, cmap_name=cmap_name, lang=lang),
            None,
        )

    top5_by_mode, records, maps_np, ms_l336, device_label = infer_all(image, question)
    map_key = heatmap_mode if heatmap_mode in maps_np else "ground_map"
    attn_overlay, stats = render_attention_overlay(
        image,
        maps_np[map_key],
        cmap_name=cmap_name,
        opacity=opacity,
        show_grid=show_grid,
    )

    cache_state = {
        "image": image.convert("RGB"),
        "maps": maps_np,
        "top5_by_mode": top5_by_mode,
        "records": records,
        "latency_ms": ms_l336,
        "device_label": device_label,
        "question": question,
    }
    pred_html, prog_html = _render_primary_views(cache_state, ans_mode, lang)
    tel_html = render_attention_telemetry(stats, cmap_name=cmap_name, lang=lang)
    return pred_html, prog_html, attn_overlay, tel_html, cache_state


def rerender_primary_mode(cache_state: dict | None, ans_mode: str, lang: str):
    """Instant (<5 ms) switch between E+D Ensemble (68.47%) and E-L336 Single (68.11%)."""
    if not cache_state:
        return (
            render_prediction_card([], lang=lang, primary_mode=ans_mode, e_weight=E_WEIGHT),
            render_progression_table([], lang=lang, primary_mode=ans_mode),
        )
    return _render_primary_views(cache_state, ans_mode, lang)


def rerender_single_heatmap(
    cache_state: dict | None,
    heatmap_mode: str,
    cmap_name: str,
    opacity: float,
    show_grid: bool,
    lang: str,
):
    """Instant (<15 ms) visualization re-render without re-running neural inference."""
    if not cache_state:
        return None, render_attention_telemetry(None, cmap_name=cmap_name, lang=lang)
    maps_np = cache_state["maps"]
    map_key = heatmap_mode if heatmap_mode in maps_np else "ground_map"
    attn_overlay, stats = render_attention_overlay(
        cache_state["image"],
        maps_np[map_key],
        cmap_name=cmap_name,
        opacity=opacity,
        show_grid=show_grid,
    )
    return attn_overlay, render_attention_telemetry(stats, cmap_name=cmap_name, lang=lang)


def clear_single(lang: str, ans_mode: str, cmap_name: str):
    return (
        None,
        "",
        render_prediction_card([], lang=lang, primary_mode=ans_mode, e_weight=E_WEIGHT),
        render_progression_table([], lang=lang, primary_mode=ans_mode),
        None,
        render_attention_telemetry(None, cmap_name=cmap_name, lang=lang),
        None,
    )


def predict_pair(
    image1: Image.Image | None,
    image2: Image.Image | None,
    question: str,
    heatmap_mode: str,
    show_grid: bool,
    lang: str,
):
    if image1 is None or image2 is None or not question or not question.strip():
        v_html, t_html = render_pair_verdict_and_table(lang=lang)
        return v_html, t_html, None, None, None

    _, rec1, maps1, _, _ = infer_all(image1, question)
    _, rec2, maps2, _, _ = infer_all(image2, question)
    by_v2 = {r["variant"]: r for r in rec2}

    pair_records = [
        {
            "variant": r1["variant"],
            "ans1": r1["top1_ans"],
            "conf1": r1["top1_conf"],
            "ans2": by_v2[r1["variant"]]["top1_ans"],
            "conf2": by_v2[r1["variant"]]["top1_conf"],
        }
        for r1 in rec1
    ]

    map_key = heatmap_mode if heatmap_mode in maps1 else "ground_map"
    hm1, _ = render_attention_overlay(image1, maps1[map_key], cmap_name="Turbo", opacity=0.65, show_grid=show_grid)
    hm2, _ = render_attention_overlay(image2, maps2[map_key], cmap_name="Turbo", opacity=0.65, show_grid=show_grid)

    v_html, t_html = render_pair_verdict_and_table(question=question, pair_records=pair_records, lang=lang)
    pair_state = {
        "image1": image1.convert("RGB"),
        "image2": image2.convert("RGB"),
        "maps1": maps1,
        "maps2": maps2,
        "question": question,
        "pair_records": pair_records,
    }
    return v_html, t_html, hm1, hm2, pair_state


def rerender_pair_heatmaps(pair_state: dict | None, heatmap_mode: str, show_grid: bool):
    if not pair_state:
        return None, None
    maps1 = pair_state["maps1"]
    maps2 = pair_state["maps2"]
    map_key = heatmap_mode if heatmap_mode in maps1 else "ground_map"
    hm1, _ = render_attention_overlay(pair_state["image1"], maps1[map_key], cmap_name="Turbo", opacity=0.65, show_grid=show_grid)
    hm2, _ = render_attention_overlay(pair_state["image2"], maps2[map_key], cmap_name="Turbo", opacity=0.65, show_grid=show_grid)
    return hm1, hm2


def select_paper_figure(fig_id: str, lang: str) -> tuple[str | None, str]:
    info = next((x for x in PAPER_FIGURES_INFO if x["id"] == fig_id), PAPER_FIGURES_INFO[0])
    img_path = PAPER_FIGURES_DIR / info["filename"]
    return (str(img_path) if img_path.is_file() else None), render_paper_figure_caption(info["id"], lang=lang)


def _make_prompt_setter(text: str):
    def _set_prompt() -> str:
        return text
    return _set_prompt


# ---------------------------------------------------------------------------
# Diagnostic & Latency Export CLI (Preserved from P0/P1 Reproducibility Suite)
# ---------------------------------------------------------------------------
def export_examples():
    output = PROJECT_DIR / "diagnostics"
    output.mkdir(exist_ok=True)
    cases = json.loads((FULL_RESULTS_DIR / "qualitative_examples.json").read_text(encoding="utf-8"))
    report = []
    for case in cases:
        path = DEMO_SAMPLES_DIR / f"val2014_{case['image_id']:012d}.jpg"
        with Image.open(path) as image:
            top5_by_mode, records, maps_np, _, _ = infer_all(image, case["question"])
            overlay, _ = render_attention_overlay(image, maps_np["ground_map"], show_grid=False)
            overlay.save(output / f"attention_{case['question_id']}.jpg", quality=92)
        record = {k: case[k] for k in ("question_id", "image_id", "question", "reference", "reference_votes")}
        record["predictions"] = {
            r["variant"]: {"answer": r["top1_ans"], "sigmoid_score": r["top1_conf"]}
            for r in records
        }
        record["top5"] = top5_by_mode
        report.append(record)
        print(case["question"], top5_by_mode["E_L336"][0], top5_by_mode["blend"][0], "reference", case["reference"], flush=True)
    (output / "demo_predictions.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if DEVICE.type == "cuda":
        print(f"峰值显存 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


@torch.inference_mode()
def benchmark():
    """Time E-L336 and E+D Blend forward latency with shared frozen modules and no heatmaps."""
    tokenizer, models, _, large, prefix, _, _ = load_demo()
    example, question = DEMO_EXAMPLES[0]
    with Image.open(example) as image:
        pixels, _ = preprocess_pil_size(image, IMAGE_SIZE_L336)
    tokens = tokenize_question(tokenizer, question)
    runtime = {
        "gpu": torch.cuda.get_device_name() if DEVICE.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "batch_size": 1,
        "text_tokens": MAX_TEXT_LEN,
        "resolution": IMAGE_SIZE_L336,
        "warmup": 15,
        "repeats": 60,
        "weight_E": E_WEIGHT,
        "excludes": ["image_decode", "resize", "tokenizer", "heatmaps", "other_models", "web_ui"],
        "resident_demo_GiB": torch.cuda.memory_allocated() / 2**30 if DEVICE.type == "cuda" else 0.0,
        "additional_D_parameters": sum(p.numel() for p in models["D_L336"].parameters()),
    }
    for both, name in [(False, "E_L336"), (True, "blend")]:
        timings = []
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for i in range(runtime["warmup"] + runtime["repeats"]):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            l336_logits(large, prefix, models, pixels, tokens, blend=both, maps=False)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            if i >= runtime["warmup"]:
                timings.append((time.perf_counter() - start) * 1000.0)
        runtime[name] = {
            "p50_ms": statistics.median(timings),
            "peak_with_all_models_GiB": torch.cuda.max_memory_allocated() / 2**30 if DEVICE.type == "cuda" else 0.0,
            "raw_ms": timings,
        }
        print(name, runtime[name]["p50_ms"], "ms, peak", runtime[name]["peak_with_all_models_GiB"], "GiB", flush=True)
    output = PROJECT_DIR / "diagnostics"
    output.mkdir(exist_ok=True)
    (output / "latency.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Application Layout Assembly
# ---------------------------------------------------------------------------
def build_ui() -> gr.Blocks:
    _, _, _, _, _, device_label, vram_gb = load_demo()
    bench_html_by_lang = {
        "zh": render_benchmark_dashboard(PROJECT_DIR, lang="zh"),
        "en": render_benchmark_dashboard(PROJECT_DIR, lang="en"),
    }
    init_fig_path, init_fig_caption = select_paper_figure("fig1", lang=DEFAULT_LANG)
    empty_pair_verdict, empty_pair_table = render_pair_verdict_and_table(lang=DEFAULT_LANG)
    default_pair = (
        DEMO_EXAMPLES[:2]
        if len(DEMO_EXAMPLES) >= 2 and DEMO_EXAMPLES[0][1] == DEMO_EXAMPLES[1][1]
        else []
    )

    def switch_language(
        lang: str,
        single_st: dict | None,
        pair_st: dict | None,
        cur_ans_mode: str,
        cur_hm_mode: str,
        cur_cmap: str,
        cur_p_hm_mode: str,
        cur_fig_id: str,
    ):
        """Instant, state-preserving ZH <-> EN language switch across all 3 tabs."""
        mode_val = cur_ans_mode or "blend"
        if single_st:
            pred_html, prog_html = _render_primary_views(single_st, mode_val, lang)
            maps_np = single_st["maps"]
            m_key = cur_hm_mode if cur_hm_mode in maps_np else "ground_map"
            stats = compute_attention_stats(maps_np[m_key])
            tel_html = render_attention_telemetry(stats, cmap_name=cur_cmap, lang=lang)
        else:
            pred_html = render_prediction_card([], lang=lang, primary_mode=mode_val, e_weight=E_WEIGHT)
            prog_html = render_progression_table([], lang=lang, primary_mode=mode_val)
            tel_html = render_attention_telemetry(None, cmap_name=cur_cmap, lang=lang)

        if pair_st:
            p_verdict_html, p_table_html = render_pair_verdict_and_table(
                question=pair_st["question"],
                pair_records=pair_st["pair_records"],
                lang=lang,
            )
        else:
            p_verdict_html, p_table_html = render_pair_verdict_and_table(lang=lang)

        ans_choices = get_answer_mode_choices(lang, E_WEIGHT)
        hm_choices = get_heatmap_mode_choices(lang)
        fig_choices = get_paper_figure_choices(lang)
        hm_val = cur_hm_mode or "ground_map"
        p_hm_val = cur_p_hm_mode or "ground_map"
        fig_val = cur_fig_id or "fig1"

        return (
            render_hero_banner(device_label, vram_gb, num_models=8, lang=lang),
            gr.Tab(label=t(lang, "tab1")),
            gr.Tab(label=t(lang, "tab2")),
            gr.Tab(label=t(lang, "tab3")),
            render_section_header("01", t(lang, "sec01_t"), t(lang, "sec01_s")),
            gr.update(label=t(lang, "q_label"), placeholder=t(lang, "q_placeholder")),
            gr.update(label=t(lang, "ans_mode_lbl"), choices=ans_choices, value=mode_val),
            gr.update(value=t(lang, "btn_run")),
            gr.update(value=t(lang, "btn_reset")),
            pred_html,
            render_section_header("03", t(lang, "sec03_t"), t(lang, "sec03_s")),
            tel_html,
            gr.update(label=t(lang, "hm_stream_lbl"), choices=hm_choices, value=hm_val),
            gr.update(label=t(lang, "hm_cmap_lbl")),
            gr.update(label=t(lang, "hm_opacity_lbl")),
            gr.update(label=t(lang, "hm_grid_lbl")),
            prog_html,
            render_section_header("05", t(lang, "sec05_t"), t(lang, "sec05_s")),
            render_section_header("01", t(lang, "p_sec01_t"), t(lang, "p_sec01_s")),
            render_image_caption(t(lang, "p_img1_t"), t(lang, "p_img1_s")),
            render_image_caption(t(lang, "p_img2_t"), t(lang, "p_img2_s")),
            gr.update(label=t(lang, "p_q_label"), placeholder=t(lang, "p_q_placeholder")),
            gr.update(label=t(lang, "hm_stream_lbl"), choices=hm_choices, value=p_hm_val),
            gr.update(label=t(lang, "hm_grid_lbl")),
            gr.update(value=t(lang, "p_btn")),
            p_verdict_html,
            render_section_header("03", t(lang, "p_sec03_t"), t(lang, "p_sec03_s")),
            render_image_caption(t(lang, "p_hm1_t"), "12×12 MaskCLIP"),
            render_image_caption(t(lang, "p_hm2_t"), "12×12 MaskCLIP"),
            p_table_html,
            render_section_header("05", t(lang, "p_sec05_t"), t(lang, "p_sec05_s")),
            bench_html_by_lang.get(lang, bench_html_by_lang["zh"]),
            render_section_header("D", t(lang, "fig_sec_t"), t(lang, "fig_sec_s")),
            gr.update(choices=fig_choices, value=fig_val),
            render_paper_figure_caption(fig_val, lang=lang),
            render_footer(lang),
        )

    with gr.Blocks(
        title="Multimodal VQA v2 Studio · CLIP ViT-L/14@336 MaskCLIP & Ensemble",
        analytics_enabled=False,
        elem_classes=["notranslate"],
    ) as demo:
        # Top Right Segmented Bilingual Pill Switch (中文 | English)
        with gr.Row(elem_classes=["vqa-topbar"]):
            lang_in = gr.Radio(
                choices=[("中文", "zh"), ("English", "en")],
                value=DEFAULT_LANG,
                show_label=False,
                container=False,
                elem_classes=["vqa-lang-toggle"],
            )

        # Top Masthead Banner
        hero_out = gr.HTML(
            value=render_hero_banner(device_label, vram_gb, num_models=8, lang=DEFAULT_LANG),
            padding=False,
            container=False,
        )

        with gr.Tabs(elem_classes=["vqa-tabs"]):
            # ===============================================================
            # TAB 1: Live Single-Image VQA Studio
            # ===============================================================
            with gr.Tab(t(DEFAULT_LANG, "tab1")) as tab1:
                single_state = gr.State(value=None)

                # Row 1: Balanced 3-Column Bento Pipeline (Input -> Prediction -> Attention)
                with gr.Row(equal_height=True):
                    # Col 1: Input & Question Composer
                    with gr.Column(scale=4, elem_classes=["vqa-panel"]):
                        sec01_hdr = gr.HTML(
                            value=render_section_header("01", t(DEFAULT_LANG, "sec01_t"), t(DEFAULT_LANG, "sec01_s")),
                            padding=False,
                            container=False,
                        )
                        img_in = gr.Image(
                            type="pil",
                            label="Input Image",
                            show_label=False,
                            height=248,
                            sources=["upload", "clipboard"],
                            buttons=["fullscreen"],
                        )
                        q_in = gr.Textbox(
                            label=t(DEFAULT_LANG, "q_label"),
                            placeholder=t(DEFAULT_LANG, "q_placeholder"),
                            lines=1,
                        )
                        with gr.Row(elem_classes=["vqa-chip-row"]):
                            for prompt_text in QUICK_PROMPTS:
                                chip_btn = gr.Button(
                                    prompt_text,
                                    size="sm",
                                    variant="secondary",
                                    elem_classes=["vqa-chip-btn"],
                                )
                                chip_btn.click(
                                    fn=_make_prompt_setter(prompt_text),
                                    inputs=[],
                                    outputs=[q_in],
                                )

                        ans_mode_in = gr.Dropdown(
                            choices=get_answer_mode_choices(DEFAULT_LANG, E_WEIGHT),
                            value="blend",
                            label=t(DEFAULT_LANG, "ans_mode_lbl"),
                            interactive=True,
                        )

                        with gr.Row():
                            run_btn = gr.Button(
                                t(DEFAULT_LANG, "btn_run"),
                                variant="primary",
                                scale=4,
                                min_width=190,
                                elem_classes=["vqa-run-btn"],
                            )
                            clear_btn = gr.Button(
                                t(DEFAULT_LANG, "btn_reset"),
                                variant="secondary",
                                scale=1,
                                min_width=76,
                                elem_classes=["vqa-clear-btn"],
                            )

                    # Col 2: Primary Prediction Hero Card (E+D Ensemble / E-L336)
                    with gr.Column(scale=4, elem_classes=["vqa-panel", "vqa-pred-col"]):
                        pred_card_out = gr.HTML(
                            value=render_prediction_card([], lang=DEFAULT_LANG, primary_mode="blend", e_weight=E_WEIGHT),
                            padding=False,
                            container=False,
                        )

                    # Col 3: Live 12x12 Attention Inspector
                    with gr.Column(scale=4, elem_classes=["vqa-panel"]):
                        sec03_hdr = gr.HTML(
                            value=render_section_header("03", t(DEFAULT_LANG, "sec03_t"), t(DEFAULT_LANG, "sec03_s")),
                            padding=False,
                            container=False,
                        )
                        attn_out = gr.Image(
                            type="pil",
                            label="12×12 Attention Overlay",
                            show_label=False,
                            height=236,
                            interactive=False,
                            buttons=["download", "fullscreen"],
                        )
                        attn_telemetry_out = gr.HTML(
                            value=render_attention_telemetry(None, lang=DEFAULT_LANG),
                            padding=False,
                            container=False,
                        )
                        with gr.Column(elem_classes=["vqa-hm-controls"]):
                            hm_mode_in = gr.Dropdown(
                                choices=get_heatmap_mode_choices(DEFAULT_LANG),
                                value="ground_map",
                                label=t(DEFAULT_LANG, "hm_stream_lbl"),
                                interactive=True,
                            )
                            with gr.Row(elem_classes=["vqa-align-end"]):
                                hm_cmap_in = gr.Dropdown(
                                    choices=COLORMAP_CHOICES,
                                    value="Turbo",
                                    label=t(DEFAULT_LANG, "hm_cmap_lbl"),
                                    scale=2,
                                    min_width=92,
                                )
                                hm_opacity_in = gr.Slider(
                                    minimum=0.20,
                                    maximum=0.90,
                                    value=0.65,
                                    step=0.05,
                                    label=t(DEFAULT_LANG, "hm_opacity_lbl"),
                                    scale=3,
                                    min_width=110,
                                )
                                hm_grid_in = gr.Checkbox(
                                    value=True,
                                    label=t(DEFAULT_LANG, "hm_grid_lbl"),
                                    scale=1,
                                    min_width=64,
                                )

                # Row 2: Full-Width Controlled 8-Row Progression Matrix
                prog_table_out = gr.HTML(
                    value=render_progression_table([], lang=DEFAULT_LANG, primary_mode="blend"),
                    padding=False,
                    container=False,
                )

                # Row 3: Held-out val2014 clickable gallery
                with gr.Column(elem_classes=["vqa-panel"], visible=bool(DEMO_EXAMPLES)):
                    sec05_hdr = gr.HTML(
                        value=render_section_header("05", t(DEFAULT_LANG, "sec05_t"), t(DEFAULT_LANG, "sec05_s")),
                        padding=False,
                        container=False,
                    )
                    if DEMO_EXAMPLES:
                        gr.Examples(
                            examples=DEMO_EXAMPLES,
                            inputs=[img_in, q_in],
                            label="val2014 Samples",
                            examples_per_page=4,
                            cache_examples=False,
                        )

                # Inference triggers
                infer_inputs = [img_in, q_in, ans_mode_in, hm_mode_in, hm_cmap_in, hm_opacity_in, hm_grid_in, lang_in]
                infer_outputs = [pred_card_out, prog_table_out, attn_out, attn_telemetry_out, single_state]
                run_btn.click(predict_single, inputs=infer_inputs, outputs=infer_outputs)
                q_in.submit(predict_single, inputs=infer_inputs, outputs=infer_outputs)
                clear_btn.click(
                    clear_single,
                    inputs=[lang_in, ans_mode_in, hm_cmap_in],
                    outputs=[img_in, q_in, pred_card_out, prog_table_out, attn_out, attn_telemetry_out, single_state],
                )

                # Instant primary-model switching (zero GPU re-inference)
                ans_mode_in.change(
                    rerender_primary_mode,
                    inputs=[single_state, ans_mode_in, lang_in],
                    outputs=[pred_card_out, prog_table_out],
                )

                # Instant heatmap visualization updates (zero GPU re-inference)
                vis_inputs = [single_state, hm_mode_in, hm_cmap_in, hm_opacity_in, hm_grid_in, lang_in]
                vis_outputs = [attn_out, attn_telemetry_out]
                for ctrl in (hm_mode_in, hm_cmap_in, hm_opacity_in, hm_grid_in):
                    ctrl.change(rerender_single_heatmap, inputs=vis_inputs, outputs=vis_outputs)

            # ===============================================================
            # TAB 2: Complementary-Pair Grounding Test
            # ===============================================================
            with gr.Tab(t(DEFAULT_LANG, "tab2")) as tab2:
                pair_state = gr.State(value=None)

                with gr.Column(elem_classes=["vqa-panel"]):
                    p_sec01_hdr = gr.HTML(
                        value=render_section_header("01", t(DEFAULT_LANG, "p_sec01_t"), t(DEFAULT_LANG, "p_sec01_s")),
                        padding=False,
                        container=False,
                    )
                    with gr.Row():
                        with gr.Column():
                            p_img1_cap = gr.HTML(
                                value=render_image_caption(t(DEFAULT_LANG, "p_img1_t"), t(DEFAULT_LANG, "p_img1_s")),
                                padding=False,
                                container=False,
                            )
                            p_img1 = gr.Image(
                                value=default_pair[0][0] if default_pair else None,
                                type="pil",
                                label="Image 1",
                                show_label=False,
                                height=265,
                                sources=["upload", "clipboard"],
                            )
                        with gr.Column():
                            p_img2_cap = gr.HTML(
                                value=render_image_caption(t(DEFAULT_LANG, "p_img2_t"), t(DEFAULT_LANG, "p_img2_s")),
                                padding=False,
                                container=False,
                            )
                            p_img2 = gr.Image(
                                value=default_pair[1][0] if default_pair else None,
                                type="pil",
                                label="Image 2",
                                show_label=False,
                                height=265,
                                sources=["upload", "clipboard"],
                            )

                    with gr.Row(elem_classes=["vqa-align-end"]):
                        p_q = gr.Textbox(
                            label=t(DEFAULT_LANG, "p_q_label"),
                            value=default_pair[0][1] if default_pair else "What color is the bike?",
                            placeholder=t(DEFAULT_LANG, "p_q_placeholder"),
                            scale=4,
                        )
                        p_hm_mode = gr.Dropdown(
                            choices=get_heatmap_mode_choices(DEFAULT_LANG),
                            value="ground_map",
                            label=t(DEFAULT_LANG, "hm_stream_lbl"),
                            scale=3,
                        )
                        p_grid = gr.Checkbox(value=True, label=t(DEFAULT_LANG, "hm_grid_lbl"), scale=1, min_width=72)
                        p_btn = gr.Button(
                            t(DEFAULT_LANG, "p_btn"),
                            variant="primary",
                            scale=2,
                            min_width=175,
                            elem_classes=["vqa-run-btn"],
                        )

                p_verdict_out = gr.HTML(value=empty_pair_verdict, padding=False, container=False)

                with gr.Column(elem_classes=["vqa-panel"]):
                    p_sec03_hdr = gr.HTML(
                        value=render_section_header("03", t(DEFAULT_LANG, "p_sec03_t"), t(DEFAULT_LANG, "p_sec03_s")),
                        padding=False,
                        container=False,
                    )
                    with gr.Row():
                        with gr.Column():
                            p_hm1_cap = gr.HTML(
                                value=render_image_caption(t(DEFAULT_LANG, "p_hm1_t"), "12×12 MaskCLIP"),
                                padding=False,
                                container=False,
                            )
                            p_hm1_out = gr.Image(
                                type="pil",
                                label="Image 1 Attention",
                                show_label=False,
                                height=265,
                                interactive=False,
                                buttons=["download", "fullscreen"],
                            )
                        with gr.Column():
                            p_hm2_cap = gr.HTML(
                                value=render_image_caption(t(DEFAULT_LANG, "p_hm2_t"), "12×12 MaskCLIP"),
                                padding=False,
                                container=False,
                            )
                            p_hm2_out = gr.Image(
                                type="pil",
                                label="Image 2 Attention",
                                show_label=False,
                                height=265,
                                interactive=False,
                                buttons=["download", "fullscreen"],
                            )

                p_table_out = gr.HTML(value=empty_pair_table, padding=False, container=False)

                with gr.Column(elem_classes=["vqa-panel"], visible=(len(DEMO_EXAMPLES) >= 2)):
                    p_sec05_hdr = gr.HTML(
                        value=render_section_header("05", t(DEFAULT_LANG, "p_sec05_t"), t(DEFAULT_LANG, "p_sec05_s")),
                        padding=False,
                        container=False,
                    )
                    if len(DEMO_EXAMPLES) >= 2:
                        gr.Examples(
                            examples=[[DEMO_EXAMPLES[0][0], DEMO_EXAMPLES[1][0], DEMO_EXAMPLES[0][1]]],
                            inputs=[p_img1, p_img2, p_q],
                            label="Official val2014 Complementary Pair",
                            cache_examples=False,
                        )

                pair_inputs = [p_img1, p_img2, p_q, p_hm_mode, p_grid, lang_in]
                pair_outputs = [p_verdict_out, p_table_out, p_hm1_out, p_hm2_out, pair_state]
                p_btn.click(predict_pair, inputs=pair_inputs, outputs=pair_outputs)
                p_q.submit(predict_pair, inputs=pair_inputs, outputs=pair_outputs)
                p_hm_mode.change(rerender_pair_heatmaps, inputs=[pair_state, p_hm_mode, p_grid], outputs=[p_hm1_out, p_hm2_out])
                p_grid.change(rerender_pair_heatmaps, inputs=[pair_state, p_hm_mode, p_grid], outputs=[p_hm1_out, p_hm2_out])

            # ===============================================================
            # TAB 3: Benchmark & Publication Figures
            # ===============================================================
            with gr.Tab(t(DEFAULT_LANG, "tab3")) as tab3:
                bench_out = gr.HTML(value=bench_html_by_lang[DEFAULT_LANG], padding=False, container=False)

                with gr.Column(elem_classes=["vqa-panel"]):
                    fig_sec_hdr = gr.HTML(
                        value=render_section_header("D", t(DEFAULT_LANG, "fig_sec_t"), t(DEFAULT_LANG, "fig_sec_s")),
                        padding=False,
                        container=False,
                    )
                    fig_selector = gr.Radio(
                        choices=get_paper_figure_choices(DEFAULT_LANG),
                        value="fig1",
                        label="Select Paper Figure",
                        show_label=False,
                        elem_classes=["vqa-fig-radio"],
                    )
                    fig_caption_out = gr.HTML(value=init_fig_caption, padding=False, container=False)
                    fig_image_out = gr.Image(
                        value=init_fig_path,
                        type="filepath",
                        show_label=False,
                        interactive=False,
                        height=470,
                        buttons=["download", "fullscreen"],
                        elem_classes=["vqa-paper-fig"],
                    )
                    fig_selector.change(
                        select_paper_figure,
                        inputs=[fig_selector, lang_in],
                        outputs=[fig_image_out, fig_caption_out],
                    )

        # Clean academic footer
        footer_out = gr.HTML(value=render_footer(DEFAULT_LANG), padding=False, container=False)

        # Wire instant state-preserving bilingual toggle across the entire app
        lang_in.change(
            fn=switch_language,
            inputs=[lang_in, single_state, pair_state, ans_mode_in, hm_mode_in, hm_cmap_in, p_hm_mode, fig_selector],
            outputs=[
                hero_out,
                tab1,
                tab2,
                tab3,
                sec01_hdr,
                q_in,
                ans_mode_in,
                run_btn,
                clear_btn,
                pred_card_out,
                sec03_hdr,
                attn_telemetry_out,
                hm_mode_in,
                hm_cmap_in,
                hm_opacity_in,
                hm_grid_in,
                prog_table_out,
                sec05_hdr,
                p_sec01_hdr,
                p_img1_cap,
                p_img2_cap,
                p_q,
                p_hm_mode,
                p_grid,
                p_btn,
                p_verdict_out,
                p_sec03_hdr,
                p_hm1_cap,
                p_hm2_cap,
                p_table_out,
                p_sec05_hdr,
                bench_out,
                fig_sec_hdr,
                fig_selector,
                fig_caption_out,
                footer_out,
            ],
        )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Topic 15 Multimodal VQA v2 Bilingual Interactive Studio")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address")
    parser.add_argument("--port", type=int, default=None, help="Port number (defaults to first open port from 7860)")
    parser.add_argument("--open", action="store_true", help="Open local browser automatically after launch")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument("--export-examples", action="store_true", help="Generate qualitative predictions & heatmaps and exit")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark E-L336 vs E+D Blend GPU latency and exit")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    load_demo()
    if args.benchmark:
        benchmark()
    if args.export_examples:
        export_examples()
    if not args.benchmark and not args.export_examples:
        build_ui().queue(default_concurrency_limit=1).launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
            inbrowser=args.open,
            theme=build_theme(),
            css=CUSTOM_CSS,
            head='<meta name="google" content="notranslate">',
            footer_links=[],
            allowed_paths=[str(PAPER_FIGURES_DIR), str(DEMO_SAMPLES_DIR)],
        )
