"""本地 VQA 课程演示。可在无 COCO 数据文件的电脑上使用。"""
import argparse
from functools import lru_cache
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import html
import json
import hashlib
import statistics
import time

import gradio as gr
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import torch

from full_config import (
    CLIP_MEAN,
    CLIP_STD,
    FULL_EXPERIMENTS,
    FULL_RESULTS_DIR,
    ASSETS_DIR as ASSETS,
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
    extract_l336_visual_tokens,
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
B32_VARIANTS = ["A", "B", "C", "D", "E_v3000"]
DISPLAY_NAMES = {
    "A": "A  仅问题",
    "B": "B  冻结图文编码器",
    "C": "C  微调文本末层",
    "D": "D  全局图文融合",
    "E_v3000": "E-3000  7×7 空间融合",
    "D_L336": "D-L336  全局图文融合",
    "E_L336": "E-L336  12×12 空间融合",
    "blend": "E + D  加权融合",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SELECTION = PROJECT_DIR / "p1_results" / "pilot" / "blend" / "dev.json"
E_WEIGHT = float(json.loads(SELECTION.read_text(encoding="utf-8"))["selected_E_weight"])
if not 0 <= E_WEIGHT <= 1:
    raise ValueError("开发集选出的融合权重超出范围。")
ANSWER_MODES = {"E-L336 单模型": "E_L336", f"融合模型（E {E_WEIGHT:.0%}，D {1-E_WEIGHT:.0%}）": "blend"}
HEATMAP_MODES = {"语义定位": "ground_map", "学习到的注意力": "learned_map", "二者均值": "combined_map"}


def preprocess_pil_size(image: Image.Image, size: int) -> tuple[torch.Tensor, Image.Image]:
    """Match the evaluation transforms for both encoders."""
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
    cases_path = FULL_RESULTS_DIR / "qualitative_examples.json"
    if not cases_path.is_file():
        return []
    examples = []
    for case in json.loads(cases_path.read_text(encoding="utf-8")):
        path = DEMO_SAMPLES_DIR / f"val2014_{int(case['image_id']):012d}.jpg"
        if path.is_file():
            examples.append([str(path), case["question"]])
    return examples


def load_vocabulary(k):
    path = ASSETS / f"vocab_{k}.json"
    words = json.loads(path.read_text(encoding="utf-8"))
    if len(words) != k or len(set(words)) != k:
        raise ValueError(f"Unexpected vocabulary in {path}")
    expected = json.loads((ASSETS / "vocab_hashes.json").read_text(encoding="utf-8"))
    if hashlib.sha256("\n".join(words).encode("utf-8")).hexdigest() != expected[str(k)]:
        raise ValueError(f"Answer order differs from the bundled vocabulary in {path}")
    return words


DEMO_EXAMPLES = extract_demo_samples()


def weights(folder, name):
    path = folder / name / "best.pt"
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(f"{name} 权重缺失，请在项目目录运行 python download_weights.py。")
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


@lru_cache(maxsize=1)
def load_demo():
    from download_backbones import MODEL_DIR
    if DEVICE.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("演示需要支持 BF16 的 NVIDIA 显卡和 CUDA 版 PyTorch。")
    if any(not (MODEL_DIR / (k + ".safetensors")).is_file() for k in ("l336", "b32")):
        raise FileNotFoundError("请先运行 python download_backbones.py 准备两套 CLIP 主干。")
    torch.set_num_threads(4)
    vocabs = {k: load_vocabulary(k) for k in (1000, 3000)}
    tokenizer = load_tokenizer()
    base = load_clip_offline()
    models = {}
    for name in B32_VARIANTS:
        trained = VQATrainingModel(FULL_EXPERIMENTS[name], clip_model=base)
        trained.load_state_dict(weights(FULL_RUNS_DIR, name))
        model = OnlineDeploymentModel(base, trained)
        # The first ten blocks are frozen in every B/32 variant. Share those weights on the GPU.
        if models:
            for field in ("token_embedding", "positional_embedding", "text_prefix"):
                setattr(model, field, getattr(models["A"], field))
        if name not in ("A", "B"):
            for field in ("vis_conv1", "vis_class_emb", "vis_pos_emb", "vis_ln_pre", "vision_prefix"):
                setattr(model, field, getattr(models["B"], field))
        models[name] = model.to(DEVICE).eval()
    del base, trained
    large = load_clip_l336_offline()
    prefix = TextPrefixFrozenL336(large).to(DEVICE, dtype=torch.bfloat16).eval()
    for name in ("E_L336", "D_L336"):
        trained = VQATrainingModelL336(L336_EXPERIMENTS[name], clip_model=large)
        trained.load_state_dict(weights(L336_RUNS_DIR, name))
        models[name] = trained.to(DEVICE).eval()
    large = large.to(DEVICE).eval()
    print(f"已加载 {len(models)} 个模型，模型张量占用 {torch.cuda.memory_allocated()/2**30:.2f} GiB。", flush=True)
    return tokenizer, models, vocabs, large, prefix


def l336_logits(large, prefix, models, pixels, tokens, *, blend=True, maps=True):
    """Use one frozen visual encoder and one frozen text prefix for both classifiers."""
    eos = tokens.argmax(dim=-1)
    with torch.autocast("cuda", dtype=torch.float16):
        vis = extract_l336_visual_tokens(large, pixels).half().bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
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
def infer(image, question):
    if image is None or not (question or "").strip():
        raise gr.Error("请上传图片并输入简短的英文问题。")
    tokenizer, models, vocabs, large, prefix = load_demo()
    tokens = tokenize_question(tokenizer, question)
    px224, _ = preprocess_pil_size(image, 224)
    px336, _ = preprocess_pil_size(image, IMAGE_SIZE_L336)
    logits, attention = l336_logits(large, prefix, models, px336, tokens)
    top = {k: logits_to_topk(t[0], vocabs[3000]) for k, t in logits.items()}
    results = {}
    with torch.autocast("cuda", dtype=torch.float16):
        for name in B32_VARIANTS:
            model = models[name]
            output = model(px224 if model.use_vision else None, tokens)
            results[name] = logits_to_topk(output[0].float(), vocabs[FULL_EXPERIMENTS[name]["vocab_size"]], 1)[0]
    results.update({k: top[k][0] for k in ("D_L336", "E_L336", "blend")})
    return top, results, {k: v[0].float().cpu().numpy() for k, v in attention.items()}


def render_top5_html(top5: list[tuple[str, float]], subtitle: str = "E-L336  ·  前五个候选答案") -> str:
    """Render Top-5 confidence bars as fresh HTML (immune to browser-translate DOM desync)."""
    if not top5:
        return '<div translate="no" class="notranslate" style="padding:14px;color:#64748b;">选择示例或上传图片后，点击「回答问题」。</div>'
    best_ans, best_conf = top5[0]
    rows_html = []
    for rank, (ans, conf) in enumerate(top5, 1):
        pct = conf * 100.0
        bar_w = max(1.0, min(100.0, pct))
        bar_col = "#016b63" if rank == 1 else "#86c8bc"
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
        f'<span style="font-size:16px;font-weight:600;color:#016b63;">({best_conf*100:.1f}%)</span></div>'
        + "".join(rows_html)
        + "</div>"
    )


def predict_single(image, question, mode, choice):
    top, results, attention = infer(image, question)
    rows = [[DISPLAY_NAMES[k], a, f"{s:.1%}"] for k, (a, s) in results.items()]
    return render_top5_html(top[ANSWER_MODES[choice]], choice + "  ·  前五个候选答案"), rows, render_attention_overlay(image, attention[HEATMAP_MODES[mode]])


def predict_pair(left, right, question):
    if left is None or right is None:
        raise gr.Error("请提供两张图片。")
    _, a, _ = infer(left, question)
    _, b, _ = infer(right, question)
    rows = [[DISPLAY_NAMES[k], f"{a[k][0]}  ({a[k][1]:.1%})", f"{b[k][0]}  ({b[k][1]:.1%})",
             "变化" if a[k][0] != b[k][0] else "相同"] for k in a]
    return rows


def export_examples():
    output = PROJECT_DIR / "diagnostics"
    output.mkdir(exist_ok=True)
    cases = json.loads((FULL_RESULTS_DIR / "qualitative_examples.json").read_text(encoding="utf-8"))
    report = []
    for case in cases:
        path = DEMO_SAMPLES_DIR / f"val2014_{case['image_id']:012d}.jpg"
        with Image.open(path) as image:
            top, results, attention = infer(image, case["question"])
            overlay = render_attention_overlay(image, attention["ground_map"])
            overlay.save(output / f"attention_{case['question_id']}.jpg", quality=92)
        record = {k: case[k] for k in ("question_id", "image_id", "question", "reference", "reference_votes")}
        record["predictions"] = {k: dict(answer=a, sigmoid_score=s) for k, (a, s) in results.items()}
        record["top5"] = top
        report.append(record)
        print(case["question"], top["E_L336"][0], top["blend"][0], "reference", case["reference"], flush=True)
    (output / "demo_predictions.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"峰值显存 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)


@torch.inference_mode()
def benchmark():
    """Time the two L336 inference choices with shared frozen modules and no heatmaps."""
    tokenizer, models, _, large, prefix = load_demo()
    example, question = DEMO_EXAMPLES[0]
    with Image.open(example) as image:
        pixels, _ = preprocess_pil_size(image, IMAGE_SIZE_L336)
    tokens = tokenize_question(tokenizer, question)
    runtime = {"gpu": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
               "batch_size": 1, "text_tokens": MAX_TEXT_LEN, "resolution": IMAGE_SIZE_L336,
               "warmup": 15, "repeats": 60, "weight_E": E_WEIGHT,
               "excludes": ["image_decode", "resize", "tokenizer", "heatmaps", "other_models", "web_ui"],
               "resident_demo_GiB": torch.cuda.memory_allocated()/2**30,
               "additional_D_parameters": sum(p.numel() for p in models["D_L336"].parameters())}
    for both, name in [(False, "E_L336"), (True, "blend")]:
        timings = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(runtime["warmup"]+runtime["repeats"]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            l336_logits(large, prefix, models, pixels, tokens, blend=both, maps=False)
            torch.cuda.synchronize()
            if i >= runtime["warmup"]:
                timings.append((time.perf_counter()-start)*1000)
        runtime[name] = {"p50_ms": statistics.median(timings), "peak_with_all_models_GiB": torch.cuda.max_memory_allocated()/2**30,
                         "raw_ms": timings}
        print(name, runtime[name]["p50_ms"], "ms, peak", runtime[name]["peak_with_all_models_GiB"], "GiB", flush=True)
    output = PROJECT_DIR / "diagnostics"
    output.mkdir(exist_ok=True)
    (output / "latency.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")


def build_ui():
    with gr.Blocks(title="图文视觉问答 · 第 15 题", analytics_enabled=False) as demo:
        gr.Markdown("# 图文视觉问答 · VQA\n\n上传图片，用简短的英文提问。模型从固定词表中选出短答案。"
                    "表中的置信度是未经校准的 sigmoid 分数，各选项之和可以超过 100%。")
        with gr.Tab("单图问答"):
            with gr.Row():
                with gr.Column():
                    photo = gr.Image(label="问题图片", type="pil", height=302, sources=["upload", "clipboard"])
                    question = gr.Textbox(label="英文问题", placeholder="How many yellow vases?", max_lines=2)
                    choice = gr.Radio(list(ANSWER_MODES), value=list(ANSWER_MODES)[1], label="首选回答模型")
                    run = gr.Button("回答问题", variant="primary")
                    if DEMO_EXAMPLES:
                        gr.Examples(DEMO_EXAMPLES, [photo, question], label="试试公开验证集中的四道题", cache_examples=False)
                with gr.Column():
                    candidates = gr.HTML(value=render_top5_html([]))
                    comparison = gr.Dataframe(headers=["模型", "首选答案", "置信度"], datatype=["str"]*3,
                                              interactive=False, label="各模型在同一道题上的回答", max_height=410)
            with gr.Accordion("查看 E-L336 分支的空间响应", open=True):
                mode = gr.Radio(list(HEATMAP_MODES), value="语义定位", label="热图来源")
                overlay = gr.Image(label="12×12 图块响应，暖色代表相对较高的权重", interactive=False, height=270)
                gr.Markdown("热图显示模型内部权重，无法单独证明答案正确或物体定位准确。")
            run.click(predict_single, [photo, question, mode, choice], [candidates, comparison, overlay])
            question.submit(predict_single, [photo, question, mode, choice], [candidates, comparison, overlay])
            def update_display(im, q, hm, selected):
                if im is None or not (q or "").strip():
                    return render_top5_html([]), [], None
                return predict_single(im, q, hm, selected)
            for option in (mode, choice):
                option.input(update_display, [photo, question, mode, choice], [candidates, comparison, overlay])
        with gr.Tab("同问换图"):
            gr.Markdown("保持问题不变，观察答案是否随图像改变。示例中的两张车图，人工多数答案依次为 **black** 和 **white**。"
                        "换图后即使答案发生变化，也需要分别核对两张图。")
            pair = DEMO_EXAMPLES[:2] if len(DEMO_EXAMPLES) >= 2 and DEMO_EXAMPLES[0][1] == DEMO_EXAMPLES[1][1] else []
            with gr.Row():
                left = gr.Image(value=pair[0][0] if pair else None, type="pil", label="图片一", height=280)
                right = gr.Image(value=pair[1][0] if pair else None, type="pil", label="图片二", height=280)
            shared = gr.Textbox(label="共同的英文问题", value=pair[0][1] if pair else "")
            compare = gr.Button("比较两张图的回答", variant="primary")
            table = gr.Dataframe(headers=["模型", "图片一", "图片二", "是否变化"], datatype=["str"]*4, interactive=False)
            compare.click(predict_pair, [left, right, shared], table)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-examples", action="store_true", help="生成四道样例的真实预测和热图后退出")
    parser.add_argument("--benchmark", action="store_true", help="测量单模型与融合模型的前向耗时")
    parser.add_argument("--open", action="store_true", help="启动后打开本机演示页")
    parser.add_argument("--port", type=int, help="指定端口，默认从 7860 开始寻找可用端口")
    args = parser.parse_args()
    load_demo()
    if args.benchmark:
        benchmark()
    if args.export_examples:
        export_examples()
    if not args.benchmark and not args.export_examples:
        build_ui().queue(default_concurrency_limit=1).launch(
            server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=args.open, allowed_paths=[str(DEMO_SAMPLES_DIR)])
