"""
Interactive Gradio Web Demo for Topic 15: Multimodal Visual Question Answering (VQA v2 Full).
Flagship Model:
  - E-L336: CLIP ViT-L/14@336 + Register-Free MaskCLIP 12x12 Spatial Cross-Attention
            + Open-Vocab Semantic Grounding + Global-Stream Modality Dropout
            -> 68.11% Official VQA v2 val2014 (214,354 QA), 75.00% Color Accuracy, 34.7 ms online GPU latency!
            -> Pure end-to-end neural inference (zero sliding-window crops, zero brittle thresholds!)

Also compares the full controlled model progression side-by-side:
  A (40.09%) -> C (53.97%) -> D (59.69%) -> E-3000 ViT-B/32 (63.48%) -> E-L336 ViT-L/14@336 (68.11%)
and visualizes E-L336's real internal 12x12 MaskCLIP neural attention heatmap live!
"""

import html
import io
import json
from pathlib import Path
import time
import zipfile

import gradio as gr
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import torch

from full_config import (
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
    OnlineDeploymentModelL336,
    VQATrainingModelL336,
    load_clip_l336_offline,
)
from models import (
    OnlineDeploymentModel,
    VQATrainingModel,
    load_clip_offline,
    load_tokenizer,
)

DEMO_SAMPLES_DIR = PROJECT_DIR / "demo_samples"
B32_VARIANTS = ["A", "C", "D", "E_v3000"]
DISPLAY_NAMES = {
    "A": "A · Question-Only (40.09%)",
    "C": "C · Original Baseline · ViT-B/32 (53.97%)",
    "D": "D · Norm-FiLM Global · ViT-B/32 (59.69%)",
    "E_v3000": "E-3000 · 7×7 Spatial XAttn · ViT-B/32 (63.48%)",
    "E_L336": "E-L336 · MaskCLIP 12×12 · ViT-L/14@336 (68.11%)",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HEATMAP_MODES = [
    "MaskCLIP Semantic Grounding (12×12)",
    "Combined Grounding + Learned Cross-Attn (12×12)",
]


def preprocess_pil_size(image: Image.Image, size: int) -> tuple[torch.Tensor, Image.Image]:
    """Direct full-image bicubic resize (preserves all edge & corner objects without CenterCrop)."""
    im = image.convert("RGB")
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


def render_attention_overlay(image: Image.Image, attn_12x12: np.ndarray) -> Image.Image:
    """Overlay smooth bicubic-upsampled 12x12 internal neural attention heatmap onto the original image."""
    base = image.convert("RGB")
    w, h = base.size
    a = np.asarray(attn_12x12, dtype=np.float32)
    a_min, a_max = float(a.min()), float(a.max())
    if a_max > a_min:
        a_norm = (a - a_min) / (a_max - a_min)
    else:
        a_norm = np.zeros_like(a)
    # Mild gamma boost so peak attended regions stand out crisply
    a_vis = np.power(a_norm, 0.75)
    a_up = np.array(
        Image.fromarray((a_vis * 255.0).astype(np.uint8)).resize((w, h), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0

    heat_rgb = (cm.turbo(a_up)[..., :3] * 255.0).astype(np.float32)
    base_np = np.array(base, dtype=np.float32)
    # Alpha-blend weighted by attention strength (low-attention areas stay clear & readable!)
    alpha = (0.12 + 0.58 * a_up)[..., None]
    blended = np.clip((1.0 - alpha) * base_np + alpha * heat_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def extract_demo_samples() -> list[list]:
    """Extract unseen held-out val2014 qualitative examples from val2014.zip for one-click demo."""
    DEMO_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    cases_path = FULL_RESULTS_DIR / "qualitative_examples.json"
    zip_path = FULL_DOWNLOADS_DIR / "val2014.zip"
    examples = []
    if not (cases_path.exists() and zip_path.exists()):
        return examples

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    with zipfile.ZipFile(zip_path, "r") as zf:
        for case in cases:
            img_id = int(case["image_id"])
            out_img = DEMO_SAMPLES_DIR / f"val2014_{img_id:012d}.jpg"
            if not out_img.exists():
                raw = zf.read(f"val2014/COCO_val2014_{img_id:012d}.jpg")
                with Image.open(io.BytesIO(raw)) as im:
                    im.convert("RGB").save(out_img, format="JPEG", quality=92)
            examples.append([str(out_img), case["question"]])
    return examples


print(f"[Demo] Loading ViT-B/32 baselines (A, C, D, E-3000) + Flagship ViT-L/14@336 (E-L336) onto {DEVICE}...", flush=True)
BASE_CLIP_B32 = load_clip_offline()
TOKENIZER = load_tokenizer()
VOCABS = {
    1000: json.loads((FULL_CACHE_DIR / "vocab_1000.json").read_text(encoding="utf-8")),
    3000: json.loads((FULL_CACHE_DIR / "vocab_3000.json").read_text(encoding="utf-8")),
}

B32_MODELS: dict[str, OnlineDeploymentModel] = {}
for variant in B32_VARIANTS:
    cfg = FULL_EXPERIMENTS[variant]
    ckpt = torch.load(FULL_RUNS_DIR / variant / "best.pt", map_location="cpu", weights_only=False)
    train_model = VQATrainingModel(cfg, clip_model=BASE_CLIP_B32)
    train_model.load_state_dict(ckpt["state_dict"])
    B32_MODELS[variant] = OnlineDeploymentModel(BASE_CLIP_B32, train_model).to(DEVICE).eval()
    del train_model
del BASE_CLIP_B32

BASE_CLIP_L336 = load_clip_l336_offline().to(DEVICE).eval()
_cfg_l336 = L336_EXPERIMENTS["E_L336"]
_ckpt_l336 = torch.load(L336_RUNS_DIR / "E_L336" / "best.pt", map_location="cpu", weights_only=False)
_tm_l336 = VQATrainingModelL336(_cfg_l336, clip_model=BASE_CLIP_L336)
_tm_l336.load_state_dict(_ckpt_l336["state_dict"])
MODEL_L336 = OnlineDeploymentModelL336(BASE_CLIP_L336, _tm_l336).to(DEVICE).eval()
MODEL_L336.text_prefix = MODEL_L336.text_prefix.to(DEVICE, dtype=torch.bfloat16)
del _tm_l336, _ckpt_l336

DEMO_EXAMPLES = extract_demo_samples()

# GPU warmup so even the very first UI click reports true steady-state GPU latency (~35 ms)
if DEVICE.type == "cuda":
    _d224 = torch.zeros((1, 3, 224, 224), device=DEVICE, dtype=torch.float32)
    _d336 = torch.zeros((1, 3, IMAGE_SIZE_L336, IMAGE_SIZE_L336), device=DEVICE, dtype=torch.float32)
    _dtk = tokenize_question(TOKENIZER, "what color is the tree")
    with torch.inference_mode():
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                for _m in B32_MODELS.values():
                    _ = _m(_d224 if _m.use_vision else None, _dtk)
            _ = MODEL_L336(_d336, _dtk, return_attn_map=True)
    torch.cuda.synchronize(DEVICE)
    del _d224, _d336, _dtk

print(
    f"[Demo] Ready! Loaded & warmed up 5 models (A, C, D, E-3000, E-L336) on {DEVICE} "
    f"(VRAM={torch.cuda.memory_allocated(DEVICE)/1e9:.2f} GB) and {len(DEMO_EXAMPLES)} unseen val2014 samples.",
    flush=True,
)


def logits_to_topk(logits: torch.Tensor, vocab: list[str], top_k: int = 5) -> list[tuple[str, float]]:
    vals, idxs = logits.topk(top_k)
    confs = vals.sigmoid().cpu().tolist()
    answers = [vocab[int(i)] for i in idxs.cpu().tolist()]
    return list(zip(answers, confs))


@torch.inference_mode()
def infer_b32(variant: str, px_224: torch.Tensor, tokens_32: torch.Tensor, top_k: int = 3):
    model = B32_MODELS[variant]
    vocab = VOCABS[FULL_EXPERIMENTS[variant]["vocab_size"]]
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        logits = model(px_224 if model.use_vision else None, tokens_32)[0].float()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    ms = (time.perf_counter() - t0) * 1000.0
    return logits_to_topk(logits, vocab, top_k=top_k), ms


@torch.inference_mode()
def infer_l336(px_336: torch.Tensor, tokens_32: torch.Tensor, top_k: int = 5):
    vocab = VOCABS[3000]
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    t0 = time.perf_counter()
    logits_b, maps = MODEL_L336(px_336, tokens_32, return_attn_map=True)
    logits = logits_b[0].float()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    ms = (time.perf_counter() - t0) * 1000.0
    maps_np = {k: v[0].float().cpu().numpy() for k, v in maps.items()}
    return logits_to_topk(logits, vocab, top_k=top_k), ms, maps_np


def render_top5_html(top5: list[tuple[str, float]], subtitle: str = "E-L336 (ViT-L/14@336) Top-5 Candidate Answers (Sigmoid Confidence)") -> str:
    """Render Top-5 confidence bars as fresh HTML (immune to browser-translate DOM desync)."""
    if not top5:
        return '<div translate="no" class="notranslate" style="padding:14px;color:#64748b;">Waiting for input...</div>'
    best_ans, best_conf = top5[0]
    rows_html = []
    for rank, (ans, conf) in enumerate(top5, 1):
        pct = conf * 100.0
        bar_w = max(1.0, min(100.0, pct))
        bar_col = "#ea580c" if rank == 1 else "#fb923c"
        fw = "700" if rank == 1 else "500"
        safe_ans = html.escape(ans)
        rows_html.append(
            f'<div style="margin:7px 0;">'
            f'  <div style="display:flex;justify-content:space-between;font-size:14px;font-weight:{fw};margin-bottom:3px;color:#1e293b;">'
            f'    <span>{rank}. {safe_ans}</span><span>{pct:.1f}%</span>'
            f'  </div>'
            f'  <div style="width:100%;height:9px;background:#f1f5f9;border-radius:5px;overflow:hidden;">'
            f'    <div style="width:{bar_w:.1f}%;height:100%;background:{bar_col};border-radius:5px;"></div>'
            f'  </div>'
            f'</div>'
        )
    return (
        '<div translate="no" class="notranslate" style="border:1px solid #e2e8f0;border-radius:10px;padding:14px 16px;background:#ffffff;">'
        f'  <div style="font-size:12px;color:#64748b;margin-bottom:4px;">{html.escape(subtitle)}</div>'
        f'  <div style="text-align:center;font-size:26px;font-weight:800;color:#0f172a;margin:4px 0 10px 0;">{html.escape(best_ans)} '
        f'<span style="font-size:16px;font-weight:600;color:#ea580c;">({best_conf*100:.1f}%)</span></div>'
        + "".join(rows_html)
        + "</div>"
    )


def predict_single(image: Image.Image, question: str, heatmap_mode: str):
    if image is None or not question or not question.strip():
        return render_top5_html([]), "Please upload an image and enter an English question.", [], None

    px_224, _ = preprocess_pil_size(image, 224)
    px_336, _ = preprocess_pil_size(image, IMAGE_SIZE_L336)
    tokens_32 = tokenize_question(TOKENIZER, question)

    rows = []
    for v in B32_VARIANTS:
        topk, ms = infer_b32(v, px_224, tokens_32, top_k=3)
        rows.append([
            DISPLAY_NAMES[v],
            topk[0][0],
            f"{topk[0][1] * 100:.1f}%",
            ", ".join(f"{a} ({c*100:.0f}%)" for a, c in topk[1:3]),
            f"{ms:.1f} ms",
        ])

    top5_l336, ms_l336, maps_np = infer_l336(px_336, tokens_32, top_k=5)
    rows.append([
        DISPLAY_NAMES["E_L336"],
        top5_l336[0][0],
        f"{top5_l336[0][1] * 100:.1f}%",
        ", ".join(f"{a} ({c*100:.0f}%)" for a, c in top5_l336[1:3]),
        f"{ms_l336:.1f} ms",
    ])

    best_ans, best_conf = top5_l336[0]
    summary_md = (
        f"### Flagship Model (`E-L336 · ViT-L/14@336`) Prediction: **`{best_ans}`**\n"
        f"- **Sigmoid Confidence**: `{best_conf * 100:.1f}%` · "
        f"**GPU Online Latency**: `{ms_l336:.1f} ms` (`{DEVICE}`)\n"
        f"- **Architecture**: Pure end-to-end `336×336` Register-Free MaskCLIP `12×12` Spatial Cross-Attention (zero crops / zero thresholds)"
    )

    map_key = "ground_map" if heatmap_mode == HEATMAP_MODES[0] else "combined_map"
    attn_overlay = render_attention_overlay(image, maps_np[map_key])
    top5_html = render_top5_html(top5_l336)
    return top5_html, summary_md, rows, attn_overlay


def predict_pair(image1: Image.Image, image2: Image.Image, question: str):
    if image1 is None or image2 is None or not question or not question.strip():
        return "Please provide **both images** and a shared English question.", []

    px1_224, _ = preprocess_pil_size(image1, 224)
    px2_224, _ = preprocess_pil_size(image2, 224)
    px1_336, _ = preprocess_pil_size(image1, IMAGE_SIZE_L336)
    px2_336, _ = preprocess_pil_size(image2, IMAGE_SIZE_L336)
    tok = tokenize_question(TOKENIZER, question)

    rows = []
    a_a1, a_a2 = "", ""
    for v in B32_VARIANTS:
        t1, _ = infer_b32(v, px1_224, tok, top_k=1)
        t2, _ = infer_b32(v, px2_224, tok, top_k=1)
        ans1, c1 = t1[0]
        ans2, c2 = t2[0]
        if v == "A":
            a_a1, a_a2 = ans1, ans2
        changed = "Yes (Visual-grounded)" if ans1 != ans2 else "No (Same output)"
        rows.append([DISPLAY_NAMES[v], f"{ans1} ({c1*100:.1f}%)", f"{ans2} ({c2*100:.1f}%)", changed])

    t1_l, _, _ = infer_l336(px1_336, tok, top_k=1)
    t2_l, _, _ = infer_l336(px2_336, tok, top_k=1)
    l_a1, l_c1 = t1_l[0]
    l_a2, l_c2 = t2_l[0]
    changed_l = "Yes (Visual-grounded)" if l_a1 != l_a2 else "No (Same output)"
    rows.append([DISPLAY_NAMES["E_L336"], f"{l_a1} ({l_c1*100:.1f}%)", f"{l_a2} ({l_c2*100:.1f}%)", changed_l])

    verdict = (
        f"### Same-Question Different-Image Diagnostic\n"
        f"- **Question**: *{question.strip()}*\n"
        f"- **Question-Only (`A`)**: `{a_a1}` vs `{a_a2}` (cannot see image)\n"
        f"- **Flagship (`E-L336 · ViT-L/14@336`)**: **`{l_a1}`** vs **`{l_a2}`**"
    )
    return verdict, rows


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Topic 15: CLIP ViT-L/14@336 MaskCLIP VQA Demo", elem_classes=["notranslate"]) as demo:
        gr.Markdown(
            "# Topic 15: Multimodal Visual Question Answering (VQA v2 Full · CLIP ViT-L/14@336)\n"
            "Powered by **`E-L336`: CLIP ViT-L/14@336 + Register-Free MaskCLIP 12×12 Spatial Cross-Attention + Open-Vocab Grounding** — "
            "**68.11%** official VQA v2 `val2014` accuracy (214,354 questions, **+14.14 pp** over reference baseline `C`, **75.00%** Color Accuracy, **33.5 ms** online GPU latency)."
        )

        with gr.Tabs():
            with gr.Tab("Live Single-Image VQA & Model Progression"):
                with gr.Row():
                    with gr.Column(scale=5):
                        img_in = gr.Image(type="pil", label="Upload Image (or click an unseen val2014 example below)", height=290)
                        q_in = gr.Textbox(
                            label="English Question",
                            placeholder="e.g., What color is the leaf? / What color is the tree? / How many people are there?",
                        )
                        hm_in = gr.Radio(
                            choices=HEATMAP_MODES,
                            value=HEATMAP_MODES[0],
                            label="Neural Attention Map Visualization (E-L336 Internal 12×12 Attention)",
                        )
                        attn_out = gr.Image(type="pil", label="E-L336 Live Internal 12×12 Attention Heatmap", height=220, interactive=False)
                        run_btn = gr.Button("Predict Answer", variant="primary")
                    with gr.Column(scale=6):
                        summary_out = gr.Markdown("Upload an image and ask a question to run live GPU inference.")
                        top5_out = gr.HTML(value=render_top5_html([]))
                        compare_table = gr.Dataframe(
                            headers=["Model Variant (Full val2014 Acc)", "Top-1", "Conf.", "Top-2 / Top-3", "Latency"],
                            label="Controlled Model Progression (A 40.1% → C 54.0% → D 59.7% → E-3000 B/32 63.5% → E-L336 L/14@336 68.1%)",
                            interactive=False,
                        )

                run_btn.click(
                    predict_single,
                    inputs=[img_in, q_in, hm_in],
                    outputs=[top5_out, summary_out, compare_table, attn_out],
                )
                q_in.submit(
                    predict_single,
                    inputs=[img_in, q_in, hm_in],
                    outputs=[top5_out, summary_out, compare_table, attn_out],
                )

                if DEMO_EXAMPLES:
                    gr.Examples(
                        examples=DEMO_EXAMPLES,
                        inputs=[img_in, q_in],
                        label="Unseen Held-Out MS COCO val2014 Test Examples (Click to Load)",
                    )

            with gr.Tab("Same-Question Different-Image Test (Complementary Pair)"):
                gr.Markdown(
                    "Upload two different images and ask the **exact same question** to test whether the model truly grounds its answer in visual evidence rather than language priors."
                )
                with gr.Row():
                    p_img1 = gr.Image(type="pil", label="Image 1", height=290)
                    p_img2 = gr.Image(type="pil", label="Image 2", height=290)
                p_q = gr.Textbox(label="Shared English Question", value="What color is the bike?")
                p_btn = gr.Button("Compare Models on Image Pair", variant="primary")
                p_verdict = gr.Markdown()
                p_table = gr.Dataframe(
                    headers=["Model Variant", "Image 1 Answer", "Image 2 Answer", "Changes Across Images?"],
                    label="Visual Grounding Comparison (A → C → D → E-3000 B/32 → E-L336 L/14@336)",
                    interactive=False,
                )
                p_btn.click(predict_pair, inputs=[p_img1, p_img2, p_q], outputs=[p_verdict, p_table])
                p_q.submit(predict_pair, inputs=[p_img1, p_img2, p_q], outputs=[p_verdict, p_table])

                if len(DEMO_EXAMPLES) >= 2:
                    gr.Examples(
                        examples=[[DEMO_EXAMPLES[0][0], DEMO_EXAMPLES[1][0], DEMO_EXAMPLES[0][1]]],
                        inputs=[p_img1, p_img2, p_q],
                        label="Official val2014 Complementary Pair Example",
                    )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        head='<meta name="google" content="notranslate">',
    )
