"""
Visual presentation & bilingual (ZH/EN) rendering layer for Topic 15: Multimodal VQA v2 Studio.

Provides:
  - Cohesive Emerald/Teal Scientific Studio theme & responsive Light/Dark CSS
    (harmonized with the IEEE paper figure palette, 100% self-contained & offline)
  - Full Chinese / English (zh / en) bilingual dictionary & instant state-preserving renderers
  - Compact top utility bar with segmented pill language toggle (中文 | English)
  - Masthead Hero Banner with live GPU/VRAM telemetry and headline KPI pills
  - Flagship E-L336 Prediction Hero Card with SVG circular confidence gauge + Top-5 bars
  - Live 12x12 Attention Telemetry bar & dynamic colormap legend
  - Controlled 5-Model Progression comparison matrix (A -> C -> D -> E-3000 -> E-L336)
  - Complementary-Pair visual grounding verdict card & matrix
  - Interactive 8-Model Official val2014 Benchmark Dashboard with inline SVG charts
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

import gradio as gr


# Harmonized directly with draw_paper_figures.py for publication-to-demo consistency
MODEL_META: dict[str, dict[str, Any]] = {
    "A": {
        "code": "A",
        "title": {"en": "Question-Only Baseline", "zh": "纯问题基线（无视觉）"},
        "backbone": "Text-B/32",
        "vocab": "1k",
        "val_acc": 40.09,
        "color": "#64748b",
        "tag": {"en": "BLIND PRIOR", "zh": "仅语言先验"},
    },
    "B": {
        "code": "B",
        "title": {"en": "Frozen Global Fusion", "zh": "冻结全局融合"},
        "backbone": "ViT-B/32",
        "vocab": "1k",
        "val_acc": 49.85,
        "color": "#3b71ca",
        "tag": {"en": "FROZEN", "zh": "主干冻结"},
    },
    "C": {
        "code": "C",
        "title": {"en": "Global Fusion + Text-1", "zh": "全局融合 + 文本末层"},
        "backbone": "ViT-B/32",
        "vocab": "1k",
        "val_acc": 53.97,
        "color": "#1b4f72",
        "tag": {"en": "REF BASELINE", "zh": "参考基线"},
    },
    "D": {
        "code": "D",
        "title": {"en": "Norm-FiLM + Recipe", "zh": "归一化 FiLM + 优化策略"},
        "backbone": "ViT-B/32",
        "vocab": "1k",
        "val_acc": 59.69,
        "color": "#d97706",
        "tag": {"en": "+5.72 pp", "zh": "+5.72 pp"},
    },
    "E": {
        "code": "E",
        "title": {"en": "7×7 Spatial XAttn (1k)", "zh": "7×7 空间交叉注意力 (1k)"},
        "backbone": "ViT-B/32",
        "vocab": "1k",
        "val_acc": 62.41,
        "color": "#dc2626",
        "tag": {"en": "SPATIAL 7×7", "zh": "空间 7×7"},
    },
    "E_v3000": {
        "code": "E-3000",
        "title": {"en": "7×7 Spatial XAttn (3k)", "zh": "7×7 空间交叉注意力 (3k)"},
        "backbone": "ViT-B/32",
        "vocab": "3k",
        "val_acc": 63.48,
        "color": "#7c3aed",
        "tag": {"en": "B/32 BEST", "zh": "B/32 最优"},
    },
    "D_L336": {
        "code": "D-L336",
        "title": {"en": "Global Norm-FiLM", "zh": "全局归一化 FiLM"},
        "backbone": "ViT-L/14@336",
        "vocab": "3k",
        "val_acc": 62.17,
        "color": "#0d9488",
        "tag": {"en": "L/14 GLOBAL", "zh": "L/14 全局对照"},
    },
    "E_L336": {
        "code": "E-L336",
        "title": {"en": "MaskCLIP 12×12 Spatial", "zh": "MaskCLIP 12×12 空间注意力"},
        "backbone": "ViT-L/14@336",
        "vocab": "3k",
        "val_acc": 68.11,
        "color": "#059669",
        "tag": {"en": "FLAGSHIP", "zh": "旗舰单模型"},
    },
    "blend": {
        "code": "E+D 融合",
        "title": {"en": "Dev-Selected Blend (0.7E+0.3D)", "zh": "开发集加权融合 (0.7E+0.3D)"},
        "backbone": "ViT-L/14@336",
        "vocab": "3k",
        "val_acc": 68.47,
        "color": "#047857",
        "tag": {"en": "ENSEMBLE BEST", "zh": "融合最优"},
    },
}

COLORMAP_GRADIENTS: dict[str, str] = {
    "Turbo": "linear-gradient(90deg, #30123b 0%, #4662d7 22%, #1ae4b6 45%, #a2fc3c 66%, #faba39 84%, #7a0403 100%)",
    "Inferno": "linear-gradient(90deg, #000004 0%, #420a68 25%, #932667 50%, #dd513a 75%, #fcffa4 100%)",
    "Viridis": "linear-gradient(90deg, #440154 0%, #3b528b 28%, #21918c 56%, #5ec962 80%, #fde725 100%)",
}

HEATMAP_MODE_ITEMS: list[dict[str, Any]] = [
    {"id": "ground_map", "en": "MaskCLIP Grounding", "zh": "MaskCLIP 语义定位"},
    {"id": "learned_map", "en": "Learned Cross-Attn", "zh": "学习型跨模态注意力"},
    {"id": "combined_map", "en": "Combined Blend", "zh": "双路径融合注意力"},
]

PAPER_FIGURES_INFO: list[dict[str, Any]] = [
    {
        "id": "fig1",
        "filename": "fig1_architecture.png",
        "label": {
            "en": "Fig. 1 · E-L336 Architecture & 8-Model Progression",
            "zh": "图 1 · E-L336 模型架构与八模型控制演进",
        },
        "caption": {
            "en": "End-to-end architecture of E-L336: frozen CLIP ViT-L/14@336 full-resize encoder extracting Register-Free MaskCLIP 12×12 value-projected patches, dual-path open-vocabulary grounding + 2-layer 12-head cross-attention, and anti-shortcut 7-stream fusion with Global-Stream Modality Dropout (p = 0.25).",
            "zh": "旗舰模型 E-L336 端到端架构：冻结 CLIP ViT-L/14@336 全图缩放编码器提取无寄存器 MaskCLIP 12×12 值投影特征块，结合开放词汇语义定位与双层 12 头空间交叉注意力，并通过带全局流模态失活 (p = 0.25) 的防捷径 7 流融合头完成预测。",
        },
    },
    {
        "id": "fig2",
        "filename": "fig2_training_curves.png",
        "label": {
            "en": "Fig. 2 · Training & Validation Curves",
            "zh": "图 2 · 训练与验证集收敛曲线",
        },
        "caption": {
            "en": "Controlled dev-set VQA accuracy convergence across the ViT-B/32 and ViT-L/14@336 suites under strict zero-image-overlap splits and an 8 GB VRAM single-GPU budget.",
            "zh": "在严格图像零重叠划分与单卡 8 GB 显存预算下，ViT-B/32 与 ViT-L/14@336 全系列模型在开发集上的 VQA 准确率收敛对比曲线。",
        },
    },
    {
        "id": "fig3",
        "filename": "fig3_answer_and_question_types.png",
        "label": {
            "en": "Fig. 3 · Answer-Type & Question-Bucket Breakdown",
            "zh": "图 3 · 答案类型与细粒度题型分项对比",
        },
        "caption": {
            "en": "Fine-grained official val2014 (214,354 QA) breakdown across Yes/No, Number, Other, What-Color, and How-Many categories—highlighting E-L336's +20.44 pp What-Color jump over global D-L336 (54.56% → 75.00%).",
            "zh": "在完整官方 val2014（214,354 题）上按 Yes/No、Number、Other、What-Color、How-Many 的细粒度拆解——凸显 E-L336 相对全局模型 D-L336 在颜色题上高达 +20.44 pp 的跃升（54.56% → 75.00%）。",
        },
    },
    {
        "id": "fig4",
        "filename": "fig4_scaling_and_pairs.png",
        "label": {
            "en": "Fig. 4 · Data Scaling (37k vs 422k) & Complementary Pairs",
            "zh": "图 4 · 数据规模缩放与官方互补对评测",
        },
        "caption": {
            "en": "Identical 4,504-question scaling comparison revealing the vocabulary crossover (1k > 3k at 37k QA vs. 3k > 1k at 422k QA), alongside paired visual-grounding gains across 95,114 official complementary pairs.",
            "zh": "同一 4,504 题测试切片下的跨规模缩放分析，揭示词表规模交叉现象（37k 数据下 1k > 3k，422k 全量数据下 3k > 1k），以及 95,114 对官方互补对的视觉接地增益。",
        },
    },
    {
        "id": "fig5",
        "filename": "fig5_qualitative_cases.png",
        "label": {
            "en": "Fig. 5 · Qualitative Cases & 12×12 MaskCLIP Attention",
            "zh": "图 5 · 留出测试集定性案例与 12×12 注意力可视化",
        },
        "caption": {
            "en": "Held-out MS COCO val2014 qualitative comparisons with live E-L336 12×12 MaskCLIP attention heatmaps, illustrating spatial localization on small objects and complementary-pair grounding.",
            "zh": "未见过的 MS COCO val2014 留出样本定性对比与 E-L336 实时 12×12 MaskCLIP 注意力热力图，直观展示小目标空间定位与同问换图接地能力。",
        },
    },
    {
        "id": "fig6",
        "filename": "fig6_ablation.png",
        "label": {
            "en": "Fig. 6 · Matched-Init Controlled Ablation (Pilot 6k Images)",
            "zh": "图 6 · 严格同初始化可控消融实验（6,000 图试点集）",
        },
        "caption": {
            "en": "Matched-initialization ablation isolating the semantic grounding stream (−2.71 pp overall, −10.94 pp on What-Color when removed) and global-stream modality dropout across 32,016 held-out questions.",
            "zh": "在相同初始权重与 32,016 道留出题上隔离单个模块贡献：移除语义定位流导致整体下降 2.71 pp、颜色题大降 10.94 pp；同时定量评估全局流模态失活的净影响。",
        },
    },
]


UI_TEXT: dict[str, dict[str, str]] = {
    "zh": {
        "topbar_brand": "第 15 题 · 多模态视觉问答 (VQA v2) · 离线交互演示系统",
        "topbar_lang_lbl": "界面语言",
        "tab1": "实时推理工作台",
        "tab2": "同问换图接地测试",
        "tab3": "八模型评测与论文图表",
        "sec01_t": "图像输入与提问",
        "sec01_s": "336×336 全图无裁剪",
        "sec02_t": "旗舰模型 E-L336 预测",
        "sec02_s": "Top-3k · MaskCLIP",
        "sec02_t_blend": "融合模型 E+D 预测",
        "sec02_s_blend": "0.70E + 0.30D · 68.47%",
        "sec03_t": "实时 12×12 注意力热力图",
        "sec03_s": "E-L336 内部注意力",
        "sec04_t": "八路模型控制演进实时对比",
        "sec04_s": "A → B → C → D → E-3000 → D-L336 → E-L336 → E+D 融合",
        "sec05_t": "未见过的 MS COCO val2014 留出测试样本",
        "sec05_s": "点击任意一行一键载入",
        "q_label": "英文问题（VQA v2 词表需使用英文提问）",
        "q_placeholder": "例如：What color is the bike? / How many vases?",
        "ans_mode_lbl": "主预测模式",
        "btn_run": "▶ 运行全梯队实时推理",
        "btn_reset": "重置",
        "hm_stream_lbl": "注意力流选择 (12×12)",
        "hm_cmap_lbl": "配色",
        "hm_opacity_lbl": "透明度",
        "hm_grid_lbl": "网格",
        "p_sec01_t": "同问换图视觉接地诊断",
        "p_sec01_s": "官方 VQA v2 互补对协议（95,114 对）",
        "p_img1_t": "图像 1",
        "p_img1_s": "输入 A",
        "p_img2_t": "图像 2",
        "p_img2_s": "输入 B",
        "p_q_label": "共享英文问题（同时作用于两张图像）",
        "p_q_placeholder": "输入一个相同的英文问题以检验视觉接地能力",
        "p_btn": "▶ 对比双图接地效果",
        "p_sec03_t": "双图 E-L336 12×12 注意力热力图并排对比",
        "p_sec03_s": "空间聚焦迁移的直观证据",
        "p_hm1_t": "图像 1 · E-L336 注意力",
        "p_hm2_t": "图像 2 · E-L336 注意力",
        "p_sec05_t": "官方 MS COCO val2014 互补对示例",
        "p_sec05_s": "点击载入双图与问题",
        "fig_sec_t": "IEEE 论文高清矢量插图浏览器",
        "fig_sec_s": "由全部已验证实验数据程序化直出",
        "hero_eyebrow": "神经网络与深度学习课程大作业 · 第 15 题",
        "hero_models_loaded": "已加载 6 模型",
        "hero_vram": "显存",
        "hero_title": "多模态视觉问答交互工作台 (VQA v2)",
        "hero_desc": (
            "由 <code>E-L336</code>（68.11%）与开发集加权融合模型 <code>E+D Blend</code>（<strong>68.47%</strong>）驱动 — 基于 <strong>CLIP ViT-L/14@336</strong> 与"
            "<strong>MaskCLIP 12×12 空间交叉注意力</strong>、语义定位及全局流模态失活。离线端到端实时推理。"
        ),
        "kpi1_lbl": "官方 val2014 准确率（214,354 题）",
        "kpi2_lbl": "颜色题准确率（较 D-L336 提升）",
        "kpi3_lbl": "GPU 在线延迟 & 训练峰值显存",
        "kpi4_lbl": "官方互补对双满分（39,019 / 95,114）",
        "kpi4_delta": "39,019 对",
        "empty_title": "已就绪 · 等待实时 GPU 推理",
        "empty_desc": "上传任意图片或点击下方留出 <code>val2014</code> 测试样例，输入英文问题后点击 <strong>运行全梯队实时推理</strong> 即可查看实时结果。",
        "top1_lbl": "Top-1 神经预测答案",
        "conf_ring": "置信度",
        "top5_head": "Top-5 Sigmoid 分数分布（未校准）",
        "q_prefix": "提问：",
        "agree_tpl": "{cnt}/{total} 路一致",
        "vision_override": "视觉纠偏",
        "pred_foot_l": "336×336 端到端推理",
        "pred_foot_r": "零裁剪 · 零阈值",
        "tel_low": "低关注",
        "tel_peak": "高关注",
        "tel_empty": "运行推理后，此处将实时显示 12×12 峰值块坐标、权重倍率与注意力聚焦指数。",
        "tel_patch": "峰值特征块",
        "tel_weight": "峰值权重",
        "tel_focus": "聚焦指数",
        "focus_sharp": "锐利",
        "focus_mid": "聚焦",
        "focus_diff": "分散",
        "prog_empty_hint": "运行推理后，将在此同屏对比八路模型（含纯文本 A vs 冻结融合 B vs 文本微调 C、全局 D-L336 vs 空间 E-L336 及 E+D 融合）的实时预测、置信度与 GPU 延迟：",
        "th_model": "模型梯队（官方 val2014 准确率）",
        "th_top1": "Top-1 答案",
        "th_conf": "置信度",
        "th_runners": "次优候选（Top-2 / Top-3）",
        "th_latency": "GPU 延迟",
        "vocab_lbl": "词表",
        "pair_v_sec": "同问换图视觉接地裁决",
        "pair_v_sub": "同一问题 · 两张不同图像",
        "pair_empty": (
            "上传 <strong>图像 1</strong> 与 <strong>图像 2</strong>（或点击下方官方 <code>val2014</code> 自行车互补对样例）并输入同一英文问题。"
            "纯问题模型 <code>A</code> 无法看到像素，数学上必然输出完全相同的答案；而具备空间定位能力的 <code>E-L336</code> 会同步转移其 <code>12×12</code> 注意力区域并给出视觉接地答案。"
        ),
        "pair_a_hdr": "模型 A · 纯问题基线（视觉盲猜）",
        "pair_a_tag": "🔒 无视觉输入",
        "pair_a_sub": "置信度：{c1:.1f}% vs {c2:.1f}%（结构上必然一致）",
        "pair_l_hdr": "融合模型 E+D · 0.70 E-L336 + 0.30 D-L336",
        "pair_l_sub": "置信度：{c1:.1f}% vs {c2:.1f}% · 下方同步展示 E-L336 双图 12×12 空间热力图",
        "pair_tag_shifted": "✓ 视觉接地分化",
        "pair_tag_same": "= 双图输出相同",
        "pair_mat_sec": "八路模型视觉接地对比矩阵",
        "pair_mat_sub": "图像 1 vs 图像 2",
        "pair_th_model": "模型变体",
        "pair_th_img1": "图像 1 预测",
        "pair_th_img2": "图像 2 预测",
        "pair_th_resp": "是否随视觉变化？",
        "pair_row_yes": "✓ 视觉驱动变化",
        "pair_row_no": "— 输出未变",
        "bench_a_t": "八模型控制演进准确率对比",
        "bench_a_s": "官方完整 val2014 · 214,354 题",
        "bench_b_t": "按题型拆解的空间定位突破",
        "bench_b_s": "颜色题：54.56% → 75.00% (+20.44 pp)",
        "bench_c_t": "完整八模型官方 val2014 评测总榜",
        "bench_c_s": "严格零泄露划分 · RTX 4060 8 GB",
        "svg_base_c": "基准 C ({val:.2f}%)",
        "svg_leg_c": "C (B/32 基准)",
        "svg_leg_dl": "D-L336 (全局对照)",
        "svg_leg_el": "E-L336 (MaskCLIP)",
        "cat_yn": "是非题",
        "cat_num": "数字题",
        "cat_oth": "其他开放题",
        "cat_col": "颜色题",
        "cat_cnt": "计数题",
        "cat_pair": "互补对",
        "ci_1_name": "E+D 融合 − E-L336（开发集融合净增）",
        "ci_1_rng": "完整 val2014 · 95% CI [+0.27, +0.43]",
        "ci_2_name": "E-L336 − D-L336（MaskCLIP 净增益）",
        "ci_3_name": "D − C（Norm-FiLM 与训练策略）",
        "ci_4_name": "E-3000 − C（ViT-B/32 路线总提升）",
        "lb_model": "模型变体",
        "lb_val": "val2014",
        "lb_yn": "Yes/No",
        "lb_num": "Number",
        "lb_oth": "Other",
        "lb_col": "颜色题",
        "lb_cnt": "计数题",
        "lb_pair": "互补对",
        "lb_macs": "计算量",
        "lb_lat": "在线延迟",
        "lb_vram": "训练显存",
        "footer_l": "<strong>多模态视觉问答 (VQA v2)</strong> — 无寄存器 MaskCLIP 12×12 空间交叉注意力与双尺度适配",
        "footer_r": "本地离线交互工作台 · <code>CLIP ViT-B/32</code> &amp; <code>CLIP ViT-L/14@336</code> · 官方十人留一法评测协议",
    },
    "en": {
        "topbar_brand": "Topic 15 · Multimodal VQA v2 · Offline Interactive Studio",
        "topbar_lang_lbl": "Language",
        "tab1": "Live VQA Studio",
        "tab2": "Complementary Pair Grounding",
        "tab3": "8-Model Benchmark & Paper",
        "sec01_t": "Visual Input & Question",
        "sec01_s": "336×336 Full Resize",
        "sec02_t": "Flagship E-L336 Prediction",
        "sec02_s": "Top-3k · MaskCLIP",
        "sec02_t_blend": "Ensemble E+D Prediction",
        "sec02_s_blend": "0.70E + 0.30D · 68.47%",
        "sec03_t": "Live 12×12 Attention Map",
        "sec03_s": "E-L336 Internal",
        "sec04_t": "Controlled 8-Model Live Progression",
        "sec04_s": "A → B → C → D → E-3000 → D-L336 → E-L336 → E+D Blend",
        "sec05_t": "Held-Out Unseen MS COCO val2014 Test Samples",
        "sec05_s": "Click Any Row to Load",
        "q_label": "English Question",
        "q_placeholder": "e.g., What color is the bike? / How many vases?",
        "ans_mode_lbl": "Primary Answer Model",
        "btn_run": "▶ Run Live Inference",
        "btn_reset": "Reset",
        "hm_stream_lbl": "Attention Stream (12×12)",
        "hm_cmap_lbl": "Colormap",
        "hm_opacity_lbl": "Opacity",
        "hm_grid_lbl": "Grid",
        "p_sec01_t": "Same-Question Different-Image Diagnostic",
        "p_sec01_s": "VQA v2 Complementary Pairs (95,114 Official Pairs)",
        "p_img1_t": "Image 1",
        "p_img1_s": "Input A",
        "p_img2_t": "Image 2",
        "p_img2_s": "Input B",
        "p_q_label": "Shared English Question",
        "p_q_placeholder": "One English question applied identically to both images",
        "p_btn": "▶ Compare Image Pair",
        "p_sec03_t": "Side-by-Side E-L336 12×12 Attention Heatmaps",
        "p_sec03_s": "Visual Proof of Spatial Shift",
        "p_hm1_t": "Image 1 · E-L336 Attention",
        "p_hm2_t": "Image 2 · E-L336 Attention",
        "p_sec05_t": "Official MS COCO val2014 Complementary Pair",
        "p_sec05_s": "Click to Load Pair",
        "fig_sec_t": "IEEE Paper Publication Figures Explorer",
        "fig_sec_s": "Vector-Rendered Directly From Verified Results",
        "hero_eyebrow": "Neural Networks & Deep Learning · Topic 15",
        "hero_models_loaded": "6 Models",
        "hero_vram": "VRAM",
        "hero_title": "Multimodal Visual Question Answering Studio",
        "hero_desc": (
            "Powered by <code>E-L336</code> (68.11%) and dev-selected <code>E+D Blend</code> (<strong>68.47%</strong>) — "
            "<strong>CLIP ViT-L/14@336</strong> with <strong>MaskCLIP 12×12 Spatial Cross-Attention</strong>, "
            "semantic grounding &amp; global-stream modality dropout. Fully offline local GPU inference."
        ),
        "kpi1_lbl": "Official VQA v2 val2014 (214,354 QA)",
        "kpi2_lbl": "What-Color Accuracy (vs D-L336)",
        "kpi3_lbl": "Online GPU Latency & Peak Train VRAM",
        "kpi4_lbl": "Complementary Pairs Both-Correct",
        "kpi4_delta": "39,019 pairs",
        "empty_title": "Ready for Live GPU Inference",
        "empty_desc": "Upload any photo or click a held-out <code>val2014</code> sample below, enter an English question, and press <strong>Run Live Inference</strong>.",
        "top1_lbl": "Top-1 Neural Answer",
        "conf_ring": "score",
        "top5_head": "Top-5 Uncalibrated Sigmoid Scores",
        "q_prefix": "Q: ",
        "agree_tpl": "{cnt}/{total} agree",
        "vision_override": "Vision overrides Q-only",
        "pred_foot_l": "336×336 E2E Neural",
        "pred_foot_r": "Zero Crops · Zero Thresholds",
        "tel_low": "Low",
        "tel_peak": "Peak",
        "tel_empty": "Run inference to inspect live 12×12 spatial patch peak coordinates & focus concentration.",
        "tel_patch": "Peak Patch",
        "tel_weight": "Peak Weight",
        "tel_focus": "Focus Index",
        "focus_sharp": "Sharp",
        "focus_mid": "Focused",
        "focus_diff": "Diffuse",
        "prog_empty_hint": "Compare live predictions, sigmoid scores, and GPU latencies side-by-side across all 8 progression rows (A Text-Only vs B Frozen vs C Fine-Tuned, D-L336 vs E-L336, and E+D Blend):",
        "th_model": "Model Tier (Official val2014 Acc)",
        "th_top1": "Top-1",
        "th_conf": "Confidence",
        "th_runners": "Runner-Ups (Top-2 / Top-3)",
        "th_latency": "GPU Latency",
        "vocab_lbl": "Vocab",
        "pair_v_sec": "Visual Grounding Verdict",
        "pair_v_sub": "Same-Question · Different-Image",
        "pair_empty": (
            "Upload <strong>Image 1</strong> and <strong>Image 2</strong> (or click the official <code>val2014</code> bike pair below) and ask the exact same question. "
            "Because model <code>A</code> never sees the pixels, it is mathematically forced to emit the same answer twice — while grounded spatial models shift both their <code>12×12</code> attention focus and their answer."
        ),
        "pair_a_hdr": "Model A · Question-Only (Blind Prior)",
        "pair_a_tag": "🔒 No Vision",
        "pair_a_sub": "Conf: {c1:.1f}% vs {c2:.1f}% (identical by construction)",
        "pair_l_hdr": "Ensemble E+D · 0.70 E-L336 + 0.30 D-L336",
        "pair_l_sub": "Scores: {c1:.1f}% vs {c2:.1f}% · Live E-L336 12×12 maps shown below",
        "pair_tag_shifted": "✓ Visually Grounded Shift",
        "pair_tag_same": "= Identical Output",
        "pair_mat_sec": "8-Model Grounding Matrix",
        "pair_mat_sub": "Image 1 vs Image 2",
        "pair_th_model": "Model Variant",
        "pair_th_img1": "Image 1 Prediction",
        "pair_th_img2": "Image 2 Prediction",
        "pair_th_resp": "Responds to Visual Change?",
        "pair_row_yes": "✓ Visual-Grounded",
        "pair_row_no": "— Same Output",
        "bench_a_t": "8-Model Controlled Accuracy Progression",
        "bench_a_s": "Official val2014 · 214,354 QA",
        "bench_b_t": "Spatial Breakthrough by Question Category",
        "bench_b_s": "What-Color: 54.56% → 75.00%",
        "bench_c_t": "Complete 8-Model Official val2014 Leaderboard",
        "bench_c_s": "Zero-Overlap Splits · RTX 4060 8 GB",
        "svg_base_c": "Baseline C ({val:.2f}%)",
        "svg_leg_c": "C (B/32 Base)",
        "svg_leg_dl": "D-L336 (Global)",
        "svg_leg_el": "E-L336 (MaskCLIP)",
        "cat_yn": "Yes / No",
        "cat_num": "Number",
        "cat_oth": "Other",
        "cat_col": "What Color",
        "cat_cnt": "How Many",
        "cat_pair": "Comp. Pairs",
        "ci_1_name": "E+D Blend − E-L336 (Dev Ensemble)",
        "ci_1_rng": "Full val2014 · 95% CI [+0.27, +0.43]",
        "ci_2_name": "E-L336 − D-L336 (MaskCLIP)",
        "ci_3_name": "D − C (Norm-FiLM Recipe)",
        "ci_4_name": "E-3000 − C (ViT-B/32 Gain)",
        "lb_model": "Model Variant",
        "lb_val": "val2014",
        "lb_yn": "Yes/No",
        "lb_num": "Number",
        "lb_oth": "Other",
        "lb_col": "What Color",
        "lb_cnt": "How Many",
        "lb_pair": "Comp. Pairs",
        "lb_macs": "MACs",
        "lb_lat": "Latency",
        "lb_vram": "Train VRAM",
        "footer_l": "<strong>Multimodal VQA v2</strong> — Register-Free MaskCLIP 12×12 Spatial Cross-Attention &amp; Dual-Scale Adaptation",
        "footer_r": "Offline Local Studio · <code>CLIP ViT-B/32</code> &amp; <code>CLIP ViT-L/14@336</code> · Exact Official 10-Annotator VQA Protocol",
    },
}


def t(lang: str, key: str) -> str:
    return UI_TEXT.get(lang, UI_TEXT["zh"]).get(key, UI_TEXT["en"].get(key, key))


def get_answer_mode_choices(lang: str, e_weight: float = 0.70) -> list[tuple[str, str]]:
    ew = int(round(e_weight * 100))
    dw = 100 - ew
    if lang == "zh":
        return [
            (f"融合模型 E+D ({ew}%E + {dw}%D · 68.47%)", "blend"),
            ("E-L336 单模型 (MaskCLIP · 68.11%)", "E_L336"),
        ]
    return [
        (f"Ensemble E+D ({ew}%E + {dw}%D · 68.47%)", "blend"),
        ("E-L336 Single (MaskCLIP · 68.11%)", "E_L336"),
    ]


def get_heatmap_mode_choices(lang: str) -> list[tuple[str, str]]:
    k = "zh" if lang == "zh" else "en"
    return [(item[k], item["id"]) for item in HEATMAP_MODE_ITEMS]


def get_paper_figure_choices(lang: str) -> list[tuple[str, str]]:
    k = "zh" if lang == "zh" else "en"
    return [(item["label"][k], item["id"]) for item in PAPER_FIGURES_INFO]


def build_theme() -> gr.themes.Base:
    """Create a crisp, clean Light Scientific Studio Gradio 6 theme harmonized with the IEEE paper."""
    sans_stack = [
        "Inter",
        "SF Pro Display",
        "Segoe UI",
        "PingFang SC",
        "Microsoft YaHei",
        "ui-sans-serif",
        "system-ui",
        "sans-serif",
    ]
    mono_stack = [
        "JetBrains Mono",
        "Cascadia Code",
        "Fira Code",
        "Consolas",
        "ui-monospace",
        "monospace",
    ]
    light_tokens = dict(
        body_background_fill="#f5f7fa",
        body_background_fill_dark="#f5f7fa",
        body_text_color="#0f172a",
        body_text_color_dark="#0f172a",
        body_text_color_subdued="#64748b",
        body_text_color_subdued_dark="#64748b",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#ffffff",
        background_fill_secondary="#f8fafc",
        background_fill_secondary_dark="#f8fafc",
        border_color_primary="#e2e8f0",
        border_color_primary_dark="#e2e8f0",
        border_color_accent="#a7f3d0",
        border_color_accent_dark="#a7f3d0",
        block_background_fill="#ffffff",
        block_background_fill_dark="#ffffff",
        block_border_width="1px",
        block_border_color="#e2e8f0",
        block_border_color_dark="#e2e8f0",
        block_radius="14px",
        block_shadow="0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 14px rgba(15, 23, 42, 0.03)",
        block_shadow_dark="0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 14px rgba(15, 23, 42, 0.03)",
        block_label_background_fill="#ecfdf5",
        block_label_background_fill_dark="#ecfdf5",
        block_label_text_color="#047857",
        block_label_text_color_dark="#047857",
        block_title_background_fill="#ecfdf5",
        block_title_background_fill_dark="#ecfdf5",
        block_title_text_color="#047857",
        block_title_text_color_dark="#047857",
        panel_background_fill="#ffffff",
        panel_background_fill_dark="#ffffff",
        panel_border_color="#e2e8f0",
        panel_border_color_dark="#e2e8f0",
        input_background_fill="#f8fafc",
        input_background_fill_dark="#f8fafc",
        input_border_color="#cbd5e1",
        input_border_color_dark="#cbd5e1",
        input_border_color_focus="#059669",
        input_border_color_focus_dark="#059669",
        input_placeholder_color="#94a3b8",
        input_placeholder_color_dark="#94a3b8",
        button_primary_background_fill="linear-gradient(135deg, #059669 0%, #0d9488 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #059669 0%, #0d9488 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #047857 0%, #0f766e 100%)",
        button_primary_background_fill_hover_dark="linear-gradient(135deg, #047857 0%, #0f766e 100%)",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_shadow="0 4px 14px rgba(5, 150, 105, 0.25)",
        button_primary_shadow_dark="0 4px 14px rgba(5, 150, 105, 0.25)",
        button_secondary_background_fill="#f8fafc",
        button_secondary_background_fill_dark="#f8fafc",
        button_secondary_background_fill_hover="#f1f5f9",
        button_secondary_background_fill_hover_dark="#f1f5f9",
        button_secondary_border_color="#cbd5e1",
        button_secondary_border_color_dark="#cbd5e1",
        button_secondary_text_color="#334155",
        button_secondary_text_color_dark="#334155",
        checkbox_background_color="#ffffff",
        checkbox_background_color_dark="#ffffff",
        checkbox_background_color_selected="#059669",
        checkbox_background_color_selected_dark="#059669",
        checkbox_border_color="#cbd5e1",
        checkbox_border_color_dark="#cbd5e1",
        checkbox_label_background_fill="#f8fafc",
        checkbox_label_background_fill_dark="#f8fafc",
        checkbox_label_background_fill_hover="#f1f5f9",
        checkbox_label_background_fill_hover_dark="#f1f5f9",
        checkbox_label_background_fill_selected="linear-gradient(135deg, #059669 0%, #0d9488 100%)",
        checkbox_label_background_fill_selected_dark="linear-gradient(135deg, #059669 0%, #0d9488 100%)",
        checkbox_label_text_color="#334155",
        checkbox_label_text_color_dark="#334155",
        checkbox_label_text_color_selected="#ffffff",
        checkbox_label_text_color_selected_dark="#ffffff",
        slider_color="#059669",
        slider_color_dark="#059669",
        table_text_color="#0f172a",
        table_text_color_dark="#0f172a",
        table_border_color="#e2e8f0",
        table_border_color_dark="#e2e8f0",
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#ffffff",
        table_odd_background_fill="#f8fafc",
        table_odd_background_fill_dark="#f8fafc",
        table_row_focus="#ecfdf5",
        table_row_focus_dark="#ecfdf5",
    )
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.emerald,
        secondary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.slate,
        spacing_size=gr.themes.sizes.spacing_md,
        radius_size=gr.themes.sizes.radius_lg,
        text_size=gr.themes.sizes.text_md,
        font=sans_stack,
        font_mono=mono_stack,
    ).set(**light_tokens)


CUSTOM_CSS = r"""
:root,
.dark,
body.dark {
  --vqa-bg: #f5f7fa;
  --vqa-card: #ffffff;
  --vqa-card-subtle: #f8fafc;
  --vqa-border: #e2e8f0;
  --vqa-border-strong: #cbd5e1;
  --vqa-text: #0f172a;
  --vqa-text-2: #334155;
  --vqa-muted: #64748b;
  --vqa-track: #edf2f7;
  --vqa-accent: #059669;
  --vqa-accent-dark: #047857;
  --vqa-accent-soft: #ecfdf5;
  --vqa-accent-border: #a7f3d0;
  --vqa-chip-bg: #f1f5f9;
  --vqa-chip-text: #334155;
  --vqa-row-hover: #f8fafc;
  --vqa-flagship-bg: linear-gradient(90deg, rgba(5, 150, 105, 0.08) 0%, rgba(13, 148, 136, 0.03) 100%);
  --vqa-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.04);
  --vqa-mono: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, ui-monospace, monospace;
}

/* Crisp clean light canvas */
html,
body,
.gradio-container {
  background-color: #f5f7fa !important;
  color: var(--vqa-text) !important;
}

body {
  background-image: none !important;
}

/* Global container polish */
.gradio-container {
  max-width: 1420px !important;
  margin: 0 auto !important;
  padding: 12px 22px 32px 22px !important;
  background: transparent !important;
}

/* Crisp opaque light dropdown menus */
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container .wrap-inner,
.gradio-container .secondary-wrap {
  color: var(--vqa-text) !important;
}

ul.options,
.options,
[role="listbox"],
.gradio-container ul.options,
.gradio-container [role="listbox"] {
  background: #ffffff !important;
  background-color: #ffffff !important;
  opacity: 1 !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 10px !important;
  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12) !important;
  z-index: 9999 !important;
}

ul.options li,
ul.options .item,
[role="listbox"] [role="option"],
.gradio-container ul.options li.item {
  background: #ffffff !important;
  color: #1e293b !important;
}

ul.options li:hover,
ul.options li.active,
ul.options li.selected,
[role="listbox"] [role="option"]:hover,
[role="listbox"] [role="option"][aria-selected="true"] {
  background: #ecfdf5 !important;
  color: #047857 !important;
}

/* Clean paper figure framing */
.vqa-paper-fig .image-container,
.vqa-paper-fig [data-testid="image"] {
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 12px !important;
  padding: 6px !important;
}

/* Top utility bar & segmented bilingual toggle */
.vqa-topbar {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-end !important;
  margin-bottom: 8px !important;
}

.vqa-topbar-brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--vqa-muted);
  letter-spacing: 0.01em;
}

.vqa-topbar-dot {
  width: 8px;
  height: 8px;
  border-radius: 3px;
  background: linear-gradient(135deg, #059669 0%, #0d9488 100%);
}

.vqa-lang-wrap {
  display: flex !important;
  justify-content: flex-end !important;
  align-items: center !important;
}

.vqa-lang-toggle {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
  margin-left: auto !important;
}

.vqa-lang-toggle fieldset {
  display: flex !important;
  justify-content: flex-end !important;
  width: auto !important;
  margin-left: auto !important;
}

.vqa-lang-toggle .wrap {
  display: inline-flex !important;
  flex-wrap: nowrap !important;
  gap: 4px !important;
  padding: 3px !important;
  border-radius: 999px !important;
  background: var(--vqa-card) !important;
  border: 1px solid var(--vqa-border) !important;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
  margin-left: auto !important;
}

.vqa-lang-toggle input[type="radio"] {
  display: none !important;
}

.vqa-lang-toggle label {
  margin: 0 !important;
  padding: 5px 14px !important;
  border-radius: 999px !important;
  border: none !important;
  background: transparent !important;
  color: var(--vqa-muted) !important;
  font-size: 12.5px !important;
  font-weight: 700 !important;
  cursor: pointer !important;
  box-shadow: none !important;
  transition: all 0.16s ease !important;
}

.vqa-lang-toggle label:hover {
  color: var(--vqa-text) !important;
}

.vqa-lang-toggle label.selected {
  background: linear-gradient(135deg, #059669 0%, #0d9488 100%) !important;
  color: #ffffff !important;
  box-shadow: 0 2px 8px rgba(5, 150, 105, 0.28) !important;
}

/* Clean pill navigation tabs */
.vqa-tabs > .tab-nav,
.vqa-tabs [role="tablist"] {
  border-bottom: none !important;
  gap: 8px !important;
  padding: 6px !important;
  background: var(--vqa-card) !important;
  border: 1px solid var(--vqa-border) !important;
  border-radius: 14px !important;
  box-shadow: var(--vqa-shadow) !important;
  margin-bottom: 16px !important;
}

.vqa-tabs [role="tab"] {
  border: none !important;
  border-radius: 10px !important;
  padding: 10px 18px !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  color: var(--vqa-muted) !important;
  transition: all 0.18s ease !important;
}

.vqa-tabs [role="tab"]:hover {
  color: var(--vqa-text) !important;
  background: var(--vqa-card-subtle) !important;
}

.vqa-tabs [role="tab"][aria-selected="true"],
.vqa-tabs [role="tab"].selected {
  background: linear-gradient(135deg, #059669 0%, #0891b2 100%) !important;
  color: #ffffff !important;
  border-bottom: none !important;
  box-shadow: 0 4px 14px rgba(16, 185, 129, 0.30) !important;
}

.vqa-tabs [role="tab"]::after,
.vqa-tabs [role="tab"]::before {
  display: none !important;
}

/* Panel containers */
.vqa-panel {
  background: var(--vqa-card) !important;
  backdrop-filter: blur(14px) !important;
  -webkit-backdrop-filter: blur(14px) !important;
  border: 1px solid var(--vqa-border) !important;
  border-radius: 16px !important;
  padding: 16px !important;
  box-shadow: var(--vqa-shadow) !important;
  transition: border-color 0.2s ease !important;
}

.vqa-panel:hover {
  border-color: rgba(52, 211, 153, 0.28) !important;
}

/* Primary action button */
.vqa-run-btn {
  min-height: 46px !important;
  font-weight: 700 !important;
  font-size: 14px !important;
  white-space: nowrap !important;
  padding-left: 14px !important;
  padding-right: 14px !important;
  letter-spacing: 0.01em !important;
  border-radius: 12px !important;
  transition: transform 0.12s ease, box-shadow 0.18s ease !important;
}

.vqa-run-btn:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 18px rgba(5, 150, 105, 0.34) !important;
}

.vqa-clear-btn {
  min-height: 46px !important;
  border-radius: 12px !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
}

/* Quick question prompt chips */
.vqa-chip-row {
  gap: 6px !important;
  flex-wrap: wrap !important;
  margin-top: 2px !important;
}

.vqa-chip-btn {
  min-width: auto !important;
  flex: 0 1 auto !important;
  padding: 5px 11px !important;
  font-size: 12px !important;
  font-weight: 500 !important;
  border-radius: 999px !important;
  border: 1px solid var(--vqa-border-strong) !important;
  background: var(--vqa-card-subtle) !important;
  color: var(--vqa-text-2) !important;
  box-shadow: none !important;
  transition: all 0.15s ease !important;
}

.vqa-chip-btn:hover {
  border-color: var(--vqa-accent) !important;
  color: var(--vqa-accent-dark) !important;
  background: var(--vqa-accent-soft) !important;
}

/* Compact heatmap control strip */
.vqa-hm-controls {
  background: var(--vqa-card-subtle) !important;
  border: 1px solid var(--vqa-border) !important;
  border-radius: 12px !important;
  padding: 10px 12px !important;
  margin-top: 8px !important;
  gap: 8px !important;
}

.vqa-hm-controls .block,
.vqa-hm-controls .form {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}

/* Prevent Gradio block chrome from adding double-box borders inside clean panels */
.vqa-panel > .block,
.vqa-panel > .form {
  border-color: var(--vqa-border) !important;
  box-shadow: none !important;
}

/* Equal-height middle prediction panel */
.vqa-pred-col > .html-container,
.vqa-pred-col > .prose,
.vqa-pred-col > div {
  flex: 1 1 auto !important;
  height: 100% !important;
  display: flex !important;
  flex-direction: column !important;
}

.vqa-pred-col .vqa-card {
  flex: 1 1 auto !important;
  height: 100% !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  border-radius: 0 !important;
  display: flex !important;
  flex-direction: column !important;
  justify-content: space-between !important;
}

/* Align control rows neatly to bottom baseline */
.vqa-align-end {
  align-items: flex-end !important;
}

/* Make radio buttons crisp and clearly visible when unselected */
.vqa-fig-radio input[type="radio"] {
  border: 1.5px solid var(--vqa-border-strong) !important;
  background-color: var(--vqa-card) !important;
}

.vqa-fig-radio label {
  border: 1px solid var(--vqa-border) !important;
  border-radius: 10px !important;
  background: var(--vqa-card-subtle) !important;
  transition: all 0.15s ease !important;
}

.vqa-fig-radio label:hover {
  border-color: var(--vqa-accent) !important;
}

.vqa-fig-radio label.selected {
  border-color: transparent !important;
  background: linear-gradient(135deg, #059669 0%, #0d9488 100%) !important;
  color: #ffffff !important;
}

/* Clean image sub-labels above images instead of overlapping pills */
.vqa-img-cap {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 700;
  color: var(--vqa-text-2);
  margin: 0 0 6px 2px;
}

.vqa-img-cap span.sub {
  font-family: var(--vqa-mono);
  font-size: 11px;
  font-weight: 500;
  color: var(--vqa-muted);
}

/* Polish Gradio Examples gallery thumbnails & hover rows */
.vqa-panel table.table,
.vqa-panel .gallery {
  border-radius: 10px !important;
}

.vqa-panel .gallery img,
.vqa-panel table img {
  border-radius: 8px !important;
  object-fit: cover !important;
}

/* Section eyebrow headers */
.vqa-sec-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
  gap: 8px;
}

.vqa-sec-title {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 13.5px;
  font-weight: 700;
  color: var(--vqa-text);
  letter-spacing: 0.01em;
}

.vqa-sec-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  border-radius: 7px;
  background: var(--vqa-accent-soft);
  border: 1px solid var(--vqa-accent-border);
  color: var(--vqa-accent-dark);
  font-family: var(--vqa-mono);
  font-size: 11px;
  font-weight: 700;
}

.vqa-sec-sub {
  font-size: 11.5px;
  color: var(--vqa-muted);
  font-family: var(--vqa-mono);
}

/* Masthead Hero Banner */
.vqa-hero {
  position: relative;
  overflow: hidden;
  border-radius: 18px;
  padding: 20px 26px 18px 26px;
  margin-bottom: 14px;
  color: #f8fafc;
  background:
    radial-gradient(circle at 88% 18%, rgba(16, 185, 129, 0.30) 0%, transparent 42%),
    radial-gradient(circle at 12% 88%, rgba(13, 148, 136, 0.24) 0%, transparent 45%),
    linear-gradient(135deg, #071e22 0%, #064e3b 52%, #0f172a 100%);
  border: 1px solid rgba(52, 211, 153, 0.24);
  box-shadow: 0 10px 28px rgba(6, 78, 59, 0.16);
}

.vqa-hero::before {
  content: "";
  position: absolute;
  inset: 0;
  background-image: radial-gradient(rgba(255, 255, 255, 0.08) 1px, transparent 1px);
  background-size: 20px 20px;
  pointer-events: none;
  mask-image: linear-gradient(180deg, rgba(0,0,0,0.85), rgba(0,0,0,0.1));
}

.vqa-hero-top {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 9px;
}

.vqa-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  background: rgba(255, 255, 255, 0.10);
  border: 1px solid rgba(255, 255, 255, 0.16);
  color: #a7f3d0;
}

.vqa-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 11.5px;
  font-family: var(--vqa-mono);
  background: rgba(15, 23, 42, 0.55);
  border: 1px solid rgba(148, 163, 184, 0.25);
  color: #e2e8f0;
}

.vqa-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7);
  animation: vqa-pulse 2.2s infinite;
}

@keyframes vqa-pulse {
  0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.75); }
  70% { box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }
  100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
}

.vqa-hero-main {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 18px;
}

.vqa-hero-title {
  margin: 0 0 6px 0;
  font-size: 24px;
  font-weight: 800;
  line-height: 1.2;
  letter-spacing: -0.02em;
  color: #ffffff !important;
}

.vqa-hero-desc {
  margin: 0;
  font-size: 13.5px;
  line-height: 1.55;
  color: rgba(241, 245, 249, 0.90) !important;
  max-width: 820px;
}

.vqa-hero-desc strong,
.vqa-hero strong {
  color: #ffffff !important;
  font-weight: 700 !important;
}

.vqa-hero-desc code {
  background: rgba(255, 255, 255, 0.16);
  color: #a7f3d0 !important;
  padding: 1px 6px;
  border-radius: 5px;
  font-family: var(--vqa-mono);
  font-size: 12.2px;
  font-weight: 700;
}

.vqa-kpi-strip {
  position: relative;
  display: grid;
  grid-template-columns: repeat(4, minmax(140px, 1fr));
  gap: 10px;
  margin-top: 15px;
}

@media (max-width: 900px) {
  .vqa-kpi-strip {
    grid-template-columns: repeat(2, minmax(130px, 1fr));
  }
}

.vqa-kpi {
  background: rgba(255, 255, 255, 0.08);
  backdrop-filter: blur(8px);
  border: 1px solid rgba(255, 255, 255, 0.13);
  border-radius: 12px;
  padding: 10px 14px;
}

.vqa-kpi-val {
  font-size: 21px;
  font-weight: 800;
  font-family: var(--vqa-mono);
  font-variant-numeric: tabular-nums;
  color: #ffffff;
  line-height: 1.15;
}

.vqa-kpi-val span.delta {
  font-size: 11px;
  font-weight: 700;
  color: #6ee7b7;
  margin-left: 5px;
  vertical-align: middle;
}

.vqa-kpi-lbl {
  font-size: 11.5px;
  color: rgba(226, 232, 240, 0.80);
  margin-top: 3px;
}

/* Custom HTML Cards */
.vqa-card {
  background: var(--vqa-card);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--vqa-border);
  border-radius: 15px;
  padding: 16px 18px;
  box-shadow: var(--vqa-shadow);
  color: var(--vqa-text);
}

/* Prediction Hero Card */
.vqa-pred-hero {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 14px 16px;
  border-radius: 13px;
  background: var(--vqa-flagship-bg);
  border: 1px solid var(--vqa-accent-border);
  margin-bottom: 14px;
}

.vqa-pred-label {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--vqa-accent-dark);
  margin-bottom: 4px;
}

.vqa-pred-answer {
  font-size: 32px;
  font-weight: 800;
  line-height: 1.1;
  letter-spacing: -0.02em;
  color: var(--vqa-text);
  word-break: break-word;
}

.vqa-pred-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 9px;
}

.vqa-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  font-family: var(--vqa-mono);
  background: var(--vqa-card);
  border: 1px solid var(--vqa-border);
  color: var(--vqa-text-2);
}

.vqa-badge.emerald {
  background: var(--vqa-accent-soft);
  border-color: var(--vqa-accent-border);
  color: var(--vqa-accent-dark);
}

/* Top-5 Distribution Bars */
.vqa-top5-row {
  margin: 8px 0;
}

.vqa-top5-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 13px;
  margin-bottom: 4px;
}

.vqa-rank-pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 20px;
  border-radius: 6px;
  font-size: 11px;
  font-weight: 700;
  font-family: var(--vqa-mono);
  margin-right: 7px;
  background: var(--vqa-chip-bg);
  color: var(--vqa-muted);
}

.vqa-rank-pill.r1 {
  background: #059669;
  color: #ffffff;
}

.vqa-bar-track {
  width: 100%;
  height: 8px;
  border-radius: 999px;
  background: var(--vqa-track);
  overflow: hidden;
}

.vqa-bar-fill {
  height: 100%;
  border-radius: 999px;
  animation: vqa-grow 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
}

@keyframes vqa-grow {
  from { width: 0%; opacity: 0.55; }
}

/* Attention Telemetry Bar */
.vqa-telemetry {
  margin-top: 8px;
  padding: 10px 12px;
  border-radius: 12px;
  background: var(--vqa-card-subtle);
  border: 1px solid var(--vqa-border);
  font-size: 12px;
}

.vqa-tel-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-bottom: 8px;
}

.vqa-tel-item {
  background: var(--vqa-card);
  border: 1px solid var(--vqa-border);
  border-radius: 9px;
  padding: 6px 9px;
}

.vqa-tel-k {
  font-size: 10.5px;
  color: var(--vqa-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.vqa-tel-v {
  font-size: 12.5px;
  font-weight: 700;
  font-family: var(--vqa-mono);
  color: var(--vqa-text);
  margin-top: 2px;
}

.vqa-cbar-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 10.5px;
  font-family: var(--vqa-mono);
  color: var(--vqa-muted);
}

.vqa-cbar {
  flex: 1;
  height: 7px;
  border-radius: 999px;
  border: 1px solid rgba(15, 23, 42, 0.08);
}

/* Styled Data Matrix Tables */
.vqa-table-wrap {
  width: 100%;
  overflow-x: auto;
}

.vqa-table {
  width: 100%;
  border-collapse: separate !important;
  border-spacing: 0 !important;
  border: none !important;
  font-size: 13px;
}

.vqa-table th {
  text-align: left;
  padding: 10px 12px;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--vqa-muted);
  border: none !important;
  border-bottom: 1px solid var(--vqa-border) !important;
  background: var(--vqa-card-subtle) !important;
  white-space: nowrap;
}

.vqa-table th:first-child {
  border-top-left-radius: 9px;
}

.vqa-table th:last-child {
  border-top-right-radius: 9px;
}

.vqa-table td {
  padding: 11px 12px;
  border: none !important;
  border-bottom: 1px solid var(--vqa-border) !important;
  color: var(--vqa-text);
  vertical-align: middle;
}

.vqa-table tbody tr:last-child td {
  border-bottom: none !important;
}

.vqa-table tbody tr:hover td {
  background: var(--vqa-row-hover);
}

.vqa-table tbody tr.is-flagship td {
  background: var(--vqa-flagship-bg);
}

.vqa-table tbody tr.is-flagship td:first-child {
  box-shadow: inset 3px 0 0 #059669;
}

.vqa-model-cell {
  display: flex;
  align-items: center;
  gap: 9px;
}

.vqa-model-dot {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  flex-shrink: 0;
}

.vqa-model-name {
  font-weight: 700;
  color: var(--vqa-text);
  font-size: 13px;
}

.vqa-model-sub {
  font-size: 11px;
  color: var(--vqa-muted);
  font-family: var(--vqa-mono);
}

.vqa-mini-tag {
  display: inline-block;
  font-size: 10px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 5px;
  margin-left: 5px;
  letter-spacing: 0.03em;
  vertical-align: middle;
}

.vqa-ans-chip {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: 8px;
  font-weight: 700;
  font-size: 13px;
  background: var(--vqa-chip-bg);
  color: var(--vqa-text);
}

.vqa-ans-chip.flagship {
  background: #059669;
  color: #ffffff;
}

.vqa-ans-chip.agree {
  background: var(--vqa-accent-soft);
  color: var(--vqa-accent-dark);
  border: 1px solid var(--vqa-accent-border);
}

.vqa-conf-cell {
  min-width: 108px;
}

.vqa-conf-val {
  font-family: var(--vqa-mono);
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  font-weight: 700;
  margin-bottom: 3px;
}

.vqa-runner-chip {
  display: inline-block;
  font-size: 11.5px;
  padding: 2px 7px;
  border-radius: 6px;
  background: var(--vqa-card-subtle);
  border: 1px solid var(--vqa-border);
  color: var(--vqa-text-2);
  margin: 1px 3px 1px 0;
  white-space: nowrap;
}

.vqa-lat-pill {
  font-family: var(--vqa-mono);
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  color: var(--vqa-text-2);
  background: var(--vqa-card-subtle);
  border: 1px solid var(--vqa-border);
  padding: 3px 8px;
  border-radius: 7px;
  white-space: nowrap;
}

/* Progression footer breadcrumb */
.vqa-prog-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px dashed var(--vqa-border);
  font-size: 11.5px;
  font-family: var(--vqa-mono);
  color: var(--vqa-muted);
}

.vqa-prog-node {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border-radius: 7px;
  background: var(--vqa-card-subtle);
  border: 1px solid var(--vqa-border);
  color: var(--vqa-text-2);
}

/* Pair Verdict Banner */
.vqa-pair-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-top: 10px;
}

@media (max-width: 760px) {
  .vqa-pair-grid {
    grid-template-columns: 1fr;
  }
}

.vqa-pair-box {
  padding: 13px 15px;
  border-radius: 12px;
  border: 1px solid var(--vqa-border);
  background: var(--vqa-card-subtle);
}

.vqa-pair-box.flagship {
  background: var(--vqa-flagship-bg);
  border-color: var(--vqa-accent-border);
}

.vqa-pair-answers {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 7px;
  font-size: 18px;
  font-weight: 800;
}

.vqa-status-tag {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 700;
  white-space: nowrap;
}

.vqa-status-tag.grounded {
  background: var(--vqa-accent-soft);
  color: var(--vqa-accent-dark);
  border: 1px solid var(--vqa-accent-border);
}

.vqa-status-tag.same {
  background: var(--vqa-chip-bg);
  color: var(--vqa-muted);
  border: 1px solid var(--vqa-border);
}

/* Empty State */
.vqa-empty {
  text-align: center;
  padding: 28px 18px;
  border: 1.5px dashed var(--vqa-border-strong);
  border-radius: 13px;
  background: var(--vqa-card-subtle);
  color: var(--vqa-muted);
}

.vqa-empty-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 44px;
  height: 44px;
  border-radius: 12px;
  background: var(--vqa-accent-soft);
  color: var(--vqa-accent-dark);
  margin-bottom: 10px;
}

/* Benchmark Dashboard Layout */
.vqa-bench-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 16px;
}

@media (max-width: 980px) {
  .vqa-bench-grid {
    grid-template-columns: 1fr;
  }
}

.vqa-ci-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-top: 14px;
}

@media (max-width: 900px) {
  .vqa-ci-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.vqa-ci-card {
  padding: 11px 13px;
  border-radius: 11px;
  background: var(--vqa-card-subtle);
  border: 1px solid var(--vqa-border);
}

.vqa-ci-gain {
  font-size: 19px;
  font-weight: 800;
  font-family: var(--vqa-mono);
  color: var(--vqa-accent-dark);
}

.vqa-ci-name {
  font-size: 12px;
  font-weight: 700;
  color: var(--vqa-text);
  margin-top: 2px;
}

.vqa-ci-range {
  font-size: 11px;
  font-family: var(--vqa-mono);
  color: var(--vqa-muted);
  margin-top: 2px;
}

/* Footer */
.vqa-footer {
  margin-top: 22px;
  padding: 12px 16px;
  border-radius: 12px;
  background: var(--vqa-card);
  border: 1px solid var(--vqa-border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--vqa-muted);
}

.vqa-footer code {
  font-family: var(--vqa-mono);
  font-size: 11.5px;
  color: var(--vqa-text-2);
}

/* Hide Gradio default footer cleanly */
footer {
  display: none !important;
}
"""


def render_topbar_brand(lang: str = "zh") -> str:
    return (
        f'<div translate="no" class="notranslate vqa-topbar-brand">'
        f'  <span class="vqa-topbar-dot"></span>'
        f'  <span>{html.escape(t(lang, "topbar_brand"))}</span>'
        f'</div>'
    )


def render_hero_banner(device_label: str = "", vram_gb: float | None = None, num_models: int = 5, lang: str = "zh") -> str:
    """Render a clean, minimal masthead banner containing only the main title and brief introduction."""
    return f"""
    <div translate="no" class="notranslate vqa-hero">
      <div class="vqa-hero-main">
        <div>
          <h1 class="vqa-hero-title">{html.escape(t(lang, 'hero_title'))}</h1>
          <p class="vqa-hero-desc">{t(lang, 'hero_desc')}</p>
        </div>
      </div>
    </div>
    """


def render_section_header(num: str, title: str, subtitle: str = "") -> str:
    sub_html = f'<span class="vqa-sec-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    return (
        f'<div translate="no" class="notranslate vqa-sec-head">'
        f'  <span class="vqa-sec-title"><span class="vqa-sec-num">{html.escape(num)}</span>{html.escape(title)}</span>'
        f'  {sub_html}'
        f'</div>'
    )


def render_image_caption(title: str, sub: str = "") -> str:
    sub_html = f'<span class="sub">{html.escape(sub)}</span>' if sub else ""
    return f'<div translate="no" class="notranslate vqa-img-cap"><span>{html.escape(title)}</span>{sub_html}</div>'


def _render_confidence_ring(conf: float, lang: str = "zh") -> str:
    """Crisp emerald-to-teal SVG circular progress gauge for flagship Top-1 confidence."""
    pct = max(0.0, min(100.0, conf * 100.0))
    r = 29.0
    circ = 2.0 * 3.14159265 * r
    dash = circ * (pct / 100.0)
    return (
        f'<div style="position:relative;width:76px;height:76px;flex-shrink:0;">'
        f'  <svg width="76" height="76" viewBox="0 0 76 76">'
        f'    <defs>'
        f'      <linearGradient id="vqaRingGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'        <stop offset="0%" stop-color="#059669"/>'
        f'        <stop offset="100%" stop-color="#0d9488"/>'
        f'      </linearGradient>'
        f'    </defs>'
        f'    <circle cx="38" cy="38" r="{r:.1f}" fill="none" stroke="var(--vqa-track)" stroke-width="6.5"/>'
        f'    <circle cx="38" cy="38" r="{r:.1f}" fill="none" stroke="url(#vqaRingGrad)" stroke-width="6.5" '
        f'      stroke-linecap="round" stroke-dasharray="{dash:.2f} {circ:.2f}" transform="rotate(-90 38 38)"/>'
        f'  </svg>'
        f'  <div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;">'
        f'    <span style="font-family:var(--vqa-mono);font-size:14px;font-weight:800;color:var(--vqa-text);">{pct:.1f}%</span>'
        f'    <span style="font-size:9.5px;color:var(--vqa-muted);text-transform:uppercase;letter-spacing:.04em;">{html.escape(t(lang, "conf_ring"))}</span>'
        f'  </div>'
        f'</div>'
    )


def render_prediction_card(
    top5: list[tuple[str, float]],
    latency_ms: float | None = None,
    device_name: str = "cuda",
    agree_cnt: int | None = None,
    vision_overrides_a: bool = False,
    question: str = "",
    lang: str = "zh",
    primary_mode: str = "blend",
    e_weight: float = 0.70,
    total_models: int = 8,
) -> str:
    """Render the Primary (Ensemble E+D or E-L336) Hero Prediction + Top-5 Sigmoid Distribution card."""
    is_blend = primary_mode == "blend"
    hdr_t = t(lang, "sec02_t_blend") if is_blend else t(lang, "sec02_t")
    if is_blend:
        ew = int(round(e_weight * 100))
        dw = 100 - ew
        hdr_s = f"{ew}%E + {dw}%D · 68.47%"
    else:
        hdr_s = t(lang, "sec02_s")

    if not top5:
        return (
            '<div translate="no" class="notranslate vqa-card">'
            '<div>'
            + render_section_header("02", hdr_t, hdr_s)
            + '<div class="vqa-empty">'
            + '  <div class="vqa-empty-icon">'
            + '    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            + '      <circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/><path d="M11 8v6"/><path d="M8 11h6"/>'
            + '    </svg>'
            + '  </div>'
            + f'  <div style="font-size:14px;font-weight:700;color:var(--vqa-text);margin-bottom:5px;">{html.escape(t(lang, "empty_title"))}</div>'
            + f'  <div style="font-size:12.5px;line-height:1.55;">{t(lang, "empty_desc")}</div>'
            + '</div>'
            + '</div>'
            + '<div style="margin-top:12px;padding-top:9px;border-top:1px dashed var(--vqa-border);font-size:11px;color:var(--vqa-muted);display:flex;justify-content:space-between;gap:8px;font-family:var(--vqa-mono);white-space:nowrap;">'
            + f'  <span>{html.escape(t(lang, "pred_foot_l"))}</span><span>{html.escape(t(lang, "pred_foot_r"))}</span>'
            + '</div>'
            + '</div>'
        )

    best_ans, best_conf = top5[0]
    bar_colors = [
        "linear-gradient(90deg, #059669 0%, #10b981 100%)",
        "linear-gradient(90deg, #0d9488 0%, #2dd4bf 100%)",
        "#64748b",
        "#94a3b8",
        "#cbd5e1",
    ]
    rows_html = []
    for idx, (ans, conf) in enumerate(top5):
        rank = idx + 1
        pct = conf * 100.0
        bar_w = max(1.5, min(100.0, pct))
        fw = "700" if rank == 1 else "500"
        pill_cls = "vqa-rank-pill r1" if rank == 1 else "vqa-rank-pill"
        fill = bar_colors[min(idx, len(bar_colors) - 1)]
        rows_html.append(
            f'<div class="vqa-top5-row">'
            f'  <div class="vqa-top5-meta">'
            f'    <span style="font-weight:{fw};color:var(--vqa-text);">'
            f'      <span class="{pill_cls}">{rank}</span>{html.escape(ans)}'
            f'    </span>'
            f'    <span style="font-family:var(--vqa-mono);font-variant-numeric:tabular-nums;font-weight:{fw};color:{"var(--vqa-accent-dark)" if rank == 1 else "var(--vqa-muted)"};">{pct:.1f}%</span>'
            f'  </div>'
            f'  <div class="vqa-bar-track">'
            f'    <div class="vqa-bar-fill" style="width:{bar_w:.1f}%;background:{fill};"></div>'
            f'  </div>'
            f'</div>'
        )

    short_dev = "GPU" if "RTX" in device_name or "GTX" in device_name or "cuda" in device_name.lower() else device_name
    lat_badge = f'<span class="vqa-badge emerald">⚡ {latency_ms:.1f} ms · {html.escape(short_dev)}</span>' if latency_ms is not None else ""
    agree_text = ""
    if agree_cnt is not None:
        agree_text = t(lang, "agree_tpl").format(cnt=agree_cnt, total=total_models)
        if vision_overrides_a:
            agree_text += " · " + t(lang, "vision_override")
    agree_badge = f'<span class="vqa-badge">{html.escape(agree_text)}</span>' if agree_text else ""
    q_line = (
        f'<div style="font-size:12px;color:var(--vqa-muted);margin-bottom:8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
        f'{html.escape(t(lang, "q_prefix"))}<em style="color:var(--vqa-text-2);">{html.escape(question.strip())}</em></div>'
        if question.strip()
        else ""
    )

    return (
        '<div translate="no" class="notranslate vqa-card">'
        '<div>'
        + render_section_header("02", hdr_t, hdr_s)
        + q_line
        + '<div class="vqa-pred-hero">'
        + '  <div style="min-width:0;">'
        + f'    <div class="vqa-pred-label">{html.escape(t(lang, "top1_lbl"))}</div>'
        + f'    <div class="vqa-pred-answer">{html.escape(best_ans)}</div>'
        + f'    <div class="vqa-pred-badges">{lat_badge}{agree_badge}</div>'
        + '  </div>'
        + _render_confidence_ring(best_conf, lang=lang)
        + '</div>'
        + f'<div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:var(--vqa-muted);margin-bottom:6px;">{html.escape(t(lang, "top5_head"))}</div>'
        + "".join(rows_html)
        + '</div>'
        + '<div style="margin-top:12px;padding-top:9px;border-top:1px dashed var(--vqa-border);font-size:11px;color:var(--vqa-muted);display:flex;justify-content:space-between;gap:8px;font-family:var(--vqa-mono);white-space:nowrap;">'
        + f'  <span>{html.escape(t(lang, "pred_foot_l"))}</span><span>{html.escape(t(lang, "pred_foot_r"))}</span>'
        + '</div>'
        + '</div>'
    )


def render_attention_telemetry(
    stats: dict[str, Any] | None,
    cmap_name: str = "Turbo",
    lang: str = "zh",
) -> str:
    """Render compact quantitative telemetry + colorbar legend underneath the 12x12 heatmap."""
    grad = COLORMAP_GRADIENTS.get(cmap_name, COLORMAP_GRADIENTS["Turbo"])
    if not stats:
        return (
            '<div translate="no" class="notranslate vqa-telemetry">'
            '  <div class="vqa-cbar-row">'
            f'    <span style="white-space:nowrap;">{html.escape(t(lang, "tel_low"))}</span>'
            f'    <div class="vqa-cbar" style="background:{grad};"></div>'
            f'    <span style="white-space:nowrap;">{html.escape(t(lang, "tel_peak"))}</span>'
            '  </div>'
            f'  <div style="font-size:11.5px;color:var(--vqa-muted);margin-top:6px;text-align:center;">{html.escape(t(lang, "tel_empty"))}</div>'
            '</div>'
        )

    peak_r = stats["peak_row"]
    peak_c = stats["peak_col"]
    peak_pct = stats["peak_pct"]
    peak_mult = stats["peak_vs_uniform"]
    focus = stats["focus_score"]
    focus_tag = t(lang, "focus_sharp") if focus >= 0.40 else (t(lang, "focus_mid") if focus >= 0.18 else t(lang, "focus_diff"))

    return (
        '<div translate="no" class="notranslate vqa-telemetry">'
        '  <div class="vqa-tel-grid">'
        '    <div class="vqa-tel-item">'
        f'      <div class="vqa-tel-k">{html.escape(t(lang, "tel_patch"))}</div>'
        f'      <div class="vqa-tel-v">R{peak_r} · C{peak_c}</div>'
        '    </div>'
        '    <div class="vqa-tel-item">'
        f'      <div class="vqa-tel-k">{html.escape(t(lang, "tel_weight"))}</div>'
        f'      <div class="vqa-tel-v">{peak_pct:.1f}% <span style="font-size:10.5px;font-weight:600;color:var(--vqa-accent-dark);">({peak_mult:.1f}×)</span></div>'
        '    </div>'
        '    <div class="vqa-tel-item">'
        f'      <div class="vqa-tel-k">{html.escape(t(lang, "tel_focus"))}</div>'
        f'      <div class="vqa-tel-v">{focus:.2f} <span style="font-size:10.5px;font-weight:600;color:var(--vqa-muted);">· {html.escape(focus_tag)}</span></div>'
        '    </div>'
        '  </div>'
        '  <div class="vqa-cbar-row">'
        f'    <span style="white-space:nowrap;">{html.escape(t(lang, "tel_low"))}</span>'
        f'    <div class="vqa-cbar" style="background:{grad};"></div>'
        f'    <span style="white-space:nowrap;">{html.escape(t(lang, "tel_peak"))} ({html.escape(cmap_name)})</span>'
        '  </div>'
        '</div>'
    )


def render_progression_table(
    records: list[dict[str, Any]],
    lang: str = "zh",
    primary_mode: str = "blend",
) -> str:
    """Render the Controlled 8-Row Progression HTML Matrix (A -> B -> C -> D -> E-3000 -> D-L336 -> E-L336 -> E+D Blend)."""
    lk = "zh" if lang == "zh" else "en"
    if not records:
        nodes = ["A", "B", "C", "D", "E_v3000", "D_L336", "E_L336", "blend"]
        chips = []
        for idx, k in enumerate(nodes):
            m = MODEL_META[k]
            arrow = ' <span style="opacity:.45;">→</span> ' if idx < len(nodes) - 1 else ""
            chips.append(
                f'<span class="vqa-prog-node">'
                f'<span class="vqa-model-dot" style="background:{m["color"]};width:8px;height:8px;"></span>'
                f'<strong>{m["code"]}</strong> {m["val_acc"]:.2f}%</span>{arrow}'
            )
        return (
            '<div translate="no" class="notranslate vqa-card">'
            + render_section_header("04", t(lang, "sec04_t"), t(lang, "sec04_s"))
            + f'<div style="font-size:12.5px;color:var(--vqa-muted);padding:6px 2px 4px 2px;">{html.escape(t(lang, "prog_empty_hint"))}</div>'
            + f'<div class="vqa-prog-strip" style="border-top:none;margin-top:4px;padding-top:4px;">{"".join(chips)}</div>'
            + '</div>'
        )

    primary_rec = next((r for r in records if r["variant"] == primary_mode), records[-1])
    flagship_ans = primary_rec["top1_ans"]
    body_rows = []
    for rec in records:
        key = rec["variant"]
        meta = MODEL_META[key]
        is_flag = key == primary_rec["variant"]
        ans = rec["top1_ans"]
        conf = rec["top1_conf"]
        pct = conf * 100.0
        ms = rec["latency_ms"]
        runners = rec["runners"]

        if is_flag:
            ans_cls = "vqa-ans-chip flagship"
        elif ans == flagship_ans:
            ans_cls = "vqa-ans-chip agree"
        else:
            ans_cls = "vqa-ans-chip"

        tag_bg = "#059669" if is_flag else (meta["color"] + "22")
        tag_fg = "#ffffff" if is_flag else meta["color"]
        runners_html = "".join(
            f'<span class="vqa-runner-chip">{html.escape(a)} <span style="opacity:.7;">{c*100:.0f}%</span></span>'
            for a, c in runners
        )
        tr_cls = ' class="is-flagship"' if is_flag else ""
        body_rows.append(
            f'<tr{tr_cls}>'
            f'  <td>'
            f'    <div class="vqa-model-cell">'
            f'      <span class="vqa-model-dot" style="background:{meta["color"]};"></span>'
            f'      <div>'
            f'        <div class="vqa-model-name">{html.escape(meta["code"])} · {html.escape(meta["title"][lk])}'
            f'          <span class="vqa-mini-tag" style="background:{tag_bg};color:{tag_fg};">{html.escape(meta["tag"][lk])}</span>'
            f'        </div>'
            f'        <div class="vqa-model-sub">{html.escape(meta["backbone"])} · {html.escape(t(lang, "vocab_lbl"))} {meta["vocab"]} · val2014 {meta["val_acc"]:.2f}%</div>'
            f'      </div>'
            f'    </div>'
            f'  </td>'
            f'  <td><span class="{ans_cls}">{html.escape(ans)}</span></td>'
            f'  <td class="vqa-conf-cell">'
            f'    <div class="vqa-conf-val">{pct:.1f}%</div>'
            f'    <div class="vqa-bar-track" style="height:6px;">'
            f'      <div class="vqa-bar-fill" style="width:{max(2.0, min(100.0, pct)):.1f}%;background:{meta["color"]};"></div>'
            f'    </div>'
            f'  </td>'
            f'  <td>{runners_html}</td>'
            f'  <td style="text-align:right;"><span class="vqa-lat-pill">{ms:.1f} ms</span></td>'
            f'</tr>'
        )

    return (
        '<div translate="no" class="notranslate vqa-card">'
        + render_section_header("04", t(lang, "sec04_t"), t(lang, "sec04_s"))
        + '<div class="vqa-table-wrap">'
        + '<table class="vqa-table">'
        + '  <thead><tr>'
        + f'    <th>{html.escape(t(lang, "th_model"))}</th>'
        + f'    <th>{html.escape(t(lang, "th_top1"))}</th>'
        + f'    <th>{html.escape(t(lang, "th_conf"))}</th>'
        + f'    <th>{html.escape(t(lang, "th_runners"))}</th>'
        + f'    <th style="text-align:right;">{html.escape(t(lang, "th_latency"))}</th>'
        + '  </tr></thead>'
        + f'  <tbody>{"".join(body_rows)}</tbody>'
        + '</table>'
        + '</div>'
        + '</div>'
    )


def render_pair_verdict_and_table(
    question: str = "",
    pair_records: list[dict[str, Any]] | None = None,
    lang: str = "zh",
) -> tuple[str, str]:
    """Render the Tab 2 Complementary Pair verdict banner and styled 5-model grounding matrix."""
    lk = "zh" if lang == "zh" else "en"
    if not pair_records:
        empty_v = (
            '<div translate="no" class="notranslate vqa-card">'
            + render_section_header("02", t(lang, "pair_v_sec"), t(lang, "pair_v_sub"))
            + f'<div style="font-size:13px;color:var(--vqa-muted);line-height:1.6;">{t(lang, "pair_empty")}</div>'
            + '</div>'
        )
        return empty_v, ""

    rec_a = next((r for r in pair_records if r["variant"] == "A"), pair_records[0])
    rec_l = next((r for r in pair_records if r["variant"] == "blend"), next((r for r in pair_records if r["variant"] == "E_L336"), pair_records[-1]))
    l_changed = rec_l["ans1"] != rec_l["ans2"]
    l_badge = (
        f'<span class="vqa-status-tag grounded">{html.escape(t(lang, "pair_tag_shifted"))}</span>'
        if l_changed
        else f'<span class="vqa-status-tag same">{html.escape(t(lang, "pair_tag_same"))}</span>'
    )

    verdict_html = (
        '<div translate="no" class="notranslate vqa-card">'
        + render_section_header("02", t(lang, "pair_v_sec"), f'{t(lang, "q_prefix")}{question.strip()}')
        + '<div class="vqa-pair-grid">'
        + '  <div class="vqa-pair-box">'
        + '    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
        + f'      <span style="font-size:12px;font-weight:700;color:var(--vqa-muted);">{html.escape(t(lang, "pair_a_hdr"))}</span>'
        + f'      <span class="vqa-status-tag same">{html.escape(t(lang, "pair_a_tag"))}</span>'
        + '    </div>'
        + '    <div class="vqa-pair-answers">'
        + f'      <span>{html.escape(rec_a["ans1"])}</span>'
        + '      <span style="font-size:13px;font-weight:500;color:var(--vqa-muted);">vs</span>'
        + f'      <span>{html.escape(rec_a["ans2"])}</span>'
        + '    </div>'
        + f'    <div style="font-size:11.5px;color:var(--vqa-muted);margin-top:4px;font-family:var(--vqa-mono);">{html.escape(t(lang, "pair_a_sub").format(c1=rec_a["conf1"]*100, c2=rec_a["conf2"]*100))}</div>'
        + '  </div>'
        + '  <div class="vqa-pair-box flagship">'
        + '    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
        + f'      <span style="font-size:12px;font-weight:700;color:var(--vqa-accent-dark);">{html.escape(t(lang, "pair_l_hdr"))}</span>'
        + f'      {l_badge}'
        + '    </div>'
        + '    <div class="vqa-pair-answers">'
        + f'      <span style="color:var(--vqa-accent-dark);">{html.escape(rec_l["ans1"])}</span>'
        + '      <span style="font-size:13px;font-weight:500;color:var(--vqa-muted);">vs</span>'
        + f'      <span style="color:var(--vqa-accent-dark);">{html.escape(rec_l["ans2"])}</span>'
        + '    </div>'
        + f'    <div style="font-size:11.5px;color:var(--vqa-text-2);margin-top:4px;font-family:var(--vqa-mono);">{html.escape(t(lang, "pair_l_sub").format(c1=rec_l["conf1"]*100, c2=rec_l["conf2"]*100))}</div>'
        + '  </div>'
        + '</div>'
        + '</div>'
    )

    rows = []
    for rec in pair_records:
        key = rec["variant"]
        meta = MODEL_META[key]
        is_flag = key == rec_l["variant"]
        changed = rec["ans1"] != rec["ans2"]
        status = (
            f'<span class="vqa-status-tag grounded">{html.escape(t(lang, "pair_row_yes"))}</span>'
            if changed
            else f'<span class="vqa-status-tag same">{html.escape(t(lang, "pair_row_no"))}</span>'
        )
        tr_cls = ' class="is-flagship"' if is_flag else ""
        rows.append(
            f'<tr{tr_cls}>'
            f'  <td>'
            f'    <div class="vqa-model-cell">'
            f'      <span class="vqa-model-dot" style="background:{meta["color"]};"></span>'
            f'      <div>'
            f'        <div class="vqa-model-name">{html.escape(meta["code"])} · {html.escape(meta["title"][lk])}</div>'
            f'        <div class="vqa-model-sub">{html.escape(meta["backbone"])} · val2014 {meta["val_acc"]:.2f}%</div>'
            f'      </div>'
            f'    </div>'
            f'  </td>'
            f'  <td><span class="vqa-ans-chip {"flagship" if is_flag else ""}">{html.escape(rec["ans1"])}</span>'
            f'      <span style="font-family:var(--vqa-mono);font-size:11.5px;color:var(--vqa-muted);margin-left:6px;">{rec["conf1"]*100:.1f}%</span></td>'
            f'  <td><span class="vqa-ans-chip {"flagship" if is_flag else ""}">{html.escape(rec["ans2"])}</span>'
            f'      <span style="font-family:var(--vqa-mono);font-size:11.5px;color:var(--vqa-muted);margin-left:6px;">{rec["conf2"]*100:.1f}%</span></td>'
            f'  <td style="text-align:right;">{status}</td>'
            f'</tr>'
        )

    table_html = (
        '<div translate="no" class="notranslate vqa-card">'
        + render_section_header("04", t(lang, "pair_mat_sec"), t(lang, "pair_mat_sub"))
        + '<div class="vqa-table-wrap">'
        + '<table class="vqa-table">'
        + '  <thead><tr>'
        + f'    <th>{html.escape(t(lang, "pair_th_model"))}</th>'
        + f'    <th>{html.escape(t(lang, "pair_th_img1"))}</th>'
        + f'    <th>{html.escape(t(lang, "pair_th_img2"))}</th>'
        + f'    <th style="text-align:right;">{html.escape(t(lang, "pair_th_resp"))}</th>'
        + '  </tr></thead>'
        + f'  <tbody>{"".join(rows)}</tbody>'
        + '</table>'
        + '</div>'
        + '</div>'
    )
    return verdict_html, table_html


def _load_verified_benchmark_rows(project_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Dynamically load verified 8-model metrics & bootstrap CIs from full_results/ & full_results_l336/."""
    rows: list[dict[str, Any]] = []
    b32_cmp = project_dir / "full_results" / "comparison_table.csv"
    b32_eff = project_dir / "full_results" / "efficiency.csv"
    l336_cmp = project_dir / "full_results_l336" / "comparison_l336.csv"
    l336_eff = project_dir / "full_results_l336" / "efficiency_l336.csv"
    b32_ci = project_dir / "full_results" / "bootstrap_ci.json"
    l336_metrics = project_dir / "full_results_l336" / "metrics_l336.json"

    eff_map: dict[str, dict[str, float]] = {}
    if b32_eff.exists():
        with b32_eff.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                eff_map[r["variant"]] = {
                    "macs_g": float(r["macs_per_sample"]) / 1e9,
                    "latency_ms": float(r["latency_p50_ms"]),
                    "vram_gib": float(r["peak_train_vram_mib"]) / 1024.0,
                }
    if l336_eff.exists():
        with l336_eff.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                eff_map[r["variant"]] = {
                    "macs_g": float(r["macs_g"]),
                    "latency_ms": float(r["online_latency_ms"]),
                    "vram_gib": float(r["peak_train_vram_gib"]),
                }

    if b32_cmp.exists():
        with b32_cmp.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                v = r["variant"]
                e = eff_map.get(v, {})
                rows.append({
                    "variant": v,
                    "vocab": int(r["vocab"]),
                    "dev": float(r["dev_vqa_pct"]),
                    "val": float(r["val2014_vqa_pct"]),
                    "yes_no": float(r["yes_no_pct"]),
                    "number": float(r["number_pct"]),
                    "other": float(r["other_pct"]),
                    "what_color": float(r["what_color_pct"]),
                    "how_many": float(r["how_many_pct"]),
                    "pairs_pct": float(r["pairs_pct"]),
                    "pairs_cnt": int(r["pairs_both_correct"]),
                    "macs_g": e.get("macs_g", 0.0),
                    "latency_ms": e.get("latency_ms", 0.0),
                    "vram_gib": e.get("vram_gib", 0.0),
                })

    if l336_cmp.exists():
        with l336_cmp.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                v = r["variant"]
                e = eff_map.get(v, {})
                rows.append({
                    "variant": v,
                    "vocab": 3000,
                    "dev": float(r["dev_vqa_acc"]),
                    "val": float(r["val2014_vqa_acc"]),
                    "yes_no": float(r["yes_no"]),
                    "number": float(r["number"]),
                    "other": float(r["other"]),
                    "what_color": float(r["what_color"]),
                    "how_many": float(r["how_many"]),
                    "pairs_pct": float(r["pairs_both_pct"]),
                    "pairs_cnt": int(r["pairs_both_cnt"]),
                    "macs_g": e.get("macs_g", 0.0),
                    "latency_ms": e.get("latency_ms", 0.0),
                    "vram_gib": e.get("vram_gib", 0.0),
                })

    cis: dict[str, Any] = {}
    p1_cmp = project_dir / "p1_results" / "comparison.csv"
    if p1_cmp.exists():
        with p1_cmp.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("cohort") == "val2014/blend" and r.get("model") == "blend":
                    e_eff = eff_map.get("E_L336", {})
                    rows.append({
                        "variant": "blend",
                        "vocab": 3000,
                        "dev": 68.18,
                        "val": float(r["overall"]),
                        "yes_no": float(r["yes/no"]),
                        "number": float(r["number"]),
                        "other": float(r["other"]),
                        "what_color": float(r["what_color"]),
                        "how_many": float(r["how_many"]),
                        "pairs_pct": float(r["pairs_both_full_pct"]),
                        "pairs_cnt": int(round(float(r["pairs_both_full_pct"]) * int(r["pairs"]) / 100.0)),
                        "macs_g": e_eff.get("macs_g", 196.6),
                        "latency_ms": e_eff.get("latency_ms", 33.5),
                        "vram_gib": e_eff.get("vram_gib", 3.00),
                    })
                    if r.get("difference_pp"):
                        cis["blend_minus_E_L336"] = {
                            "difference_pp": float(r["difference_pp"]),
                            "ci95_low_pp": float(r["ci95_low_pp"]),
                            "ci95_high_pp": float(r["ci95_high_pp"]),
                        }

    cis_files = {}
    if b32_ci.exists():
        cis_files.update(json.loads(b32_ci.read_text(encoding="utf-8")))
    if l336_metrics.exists():
        m = json.loads(l336_metrics.read_text(encoding="utf-8"))
        if "bootstrap_E_L336_minus_D_L336" in m:
            cis_files["E_L336_minus_D_L336"] = m["bootstrap_E_L336_minus_D_L336"]
    cis_files.update(cis)
    return rows, cis_files


def _build_progression_svg(rows: list[dict[str, Any]], lang: str = "zh") -> str:
    """Crisp inline vector SVG bar chart of the 8-model controlled progression."""
    if not rows:
        return ""
    w, h = 580, (312 if len(rows) >= 9 else 290)
    pad_l, pad_r, pad_t, pad_b = 112, 58, 22, 24
    chart_w = w - pad_l - pad_r
    row_h = (h - pad_t - pad_b) / len(rows)
    bar_h = min(20.0, row_h * 0.62)
    max_v = 78.0

    grid_parts = []
    for tick in [20, 40, 50, 60, 70]:
        x = pad_l + (tick / max_v) * chart_w
        grid_parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" y2="{h - pad_b}" '
            f'stroke="var(--vqa-border)" stroke-dasharray="3 3" stroke-width="1"/>'
            f'<text x="{x:.1f}" y="{h - 6}" text-anchor="middle" font-size="10" '
            f'fill="var(--vqa-muted)" font-family="var(--vqa-mono)">{tick}%</text>'
        )

    c_row = next((r for r in rows if r["variant"] == "C"), None)
    ref_line = ""
    if c_row:
        cx = pad_l + (c_row["val"] / max_v) * chart_w
        ref_lbl = t(lang, "svg_base_c").format(val=c_row["val"])
        ref_line = (
            f'<line x1="{cx:.1f}" y1="{pad_t - 8}" x2="{cx:.1f}" y2="{h - pad_b}" '
            f'stroke="#1b4f72" stroke-dasharray="4 3" stroke-width="1.3" opacity="0.65"/>'
            f'<text x="{cx:.1f}" y="{pad_t - 10}" text-anchor="middle" font-size="9.5" font-weight="700" '
            f'fill="#1b4f72" font-family="var(--vqa-mono)">{html.escape(ref_lbl)}</text>'
        )

    bar_parts = []
    for idx, r in enumerate(rows):
        meta = MODEL_META[r["variant"]]
        cy = pad_t + idx * row_h + row_h / 2
        bw = (r["val"] / max_v) * chart_w
        is_flag = r["variant"] == "E_L336"
        fw = "800" if is_flag else "600"
        bar_parts.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="{fw}" '
            f'fill="var(--vqa-text)" font-family="var(--vqa-mono)">{html.escape(meta["code"])}</text>'
            f'<rect x="{pad_l}" y="{cy - bar_h / 2:.1f}" width="{chart_w:.1f}" height="{bar_h:.1f}" rx="5" fill="var(--vqa-track)"/>'
            f'<rect x="{pad_l}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="5" fill="{meta["color"]}" '
            f'opacity="{"1.0" if is_flag else "0.88"}"/>'
            f'<text x="{pad_l + bw + 7:.1f}" y="{cy + 4:.1f}" font-size="11.5" font-weight="{fw}" '
            f'fill="{"var(--vqa-accent-dark)" if is_flag else "var(--vqa-text)"}" font-family="var(--vqa-mono)">{r["val"]:.2f}%</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;max-height:305px;">'
        + "".join(grid_parts)
        + ref_line
        + "".join(bar_parts)
        + "</svg>"
    )


def _build_capability_svg(rows: list[dict[str, Any]], lang: str = "zh") -> str:
    """Grouped vertical SVG comparison: Baseline C vs Global D-L336 vs Flagship E-L336 across capabilities."""
    by_v = {r["variant"]: r for r in rows}
    if not all(k in by_v for k in ("C", "D_L336", "E_L336")):
        return ""

    metrics = [
        (t(lang, "cat_yn"), "yes_no"),
        (t(lang, "cat_num"), "number"),
        (t(lang, "cat_oth"), "other"),
        (t(lang, "cat_col"), "what_color"),
        (t(lang, "cat_cnt"), "how_many"),
        (t(lang, "cat_pair"), "pairs_pct"),
    ]
    series = [
        (t(lang, "svg_leg_c"), by_v["C"], "#1b4f72"),
        (t(lang, "svg_leg_dl"), by_v["D_L336"], "#0d9488"),
        (t(lang, "svg_leg_el"), by_v["E_L336"], "#059669"),
    ]

    w, h = 580, (312 if len(rows) >= 9 else 290)
    pad_l, pad_r, pad_t, pad_b = 42, 14, 34, 42
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    group_w = cw / len(metrics)
    bw = 17.0
    gap = 4.0

    legend_parts = []
    lx = pad_l
    for label, _, col in series:
        legend_parts.append(
            f'<rect x="{lx}" y="8" width="11" height="11" rx="3" fill="{col}"/>'
            f'<text x="{lx + 15}" y="17.5" font-size="10.5" font-weight="600" fill="var(--vqa-text-2)">{html.escape(label)}</text>'
        )
        lx += 142

    grid_parts = []
    for tick in [0, 25, 50, 75, 100]:
        y = pad_t + ch - (tick / 100.0) * ch
        grid_parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="var(--vqa-border)" stroke-dasharray="3 3" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{y + 3.5:.1f}" text-anchor="end" font-size="9.5" '
            f'fill="var(--vqa-muted)" font-family="var(--vqa-mono)">{tick}%</text>'
        )

    bars = []
    for g_idx, (m_lbl, m_key) in enumerate(metrics):
        gx = pad_l + g_idx * group_w + group_w / 2
        total_w = 3 * bw + 2 * gap
        start_x = gx - total_w / 2

        if m_key == "what_color":
            bars.append(
                f'<rect x="{start_x - 6:.1f}" y="{pad_t - 2:.1f}" width="{total_w + 12:.1f}" height="{ch + 4:.1f}" '
                f'rx="8" fill="rgba(5, 150, 105, 0.08)" stroke="rgba(5, 150, 105, 0.28)" stroke-dasharray="3 2"/>'
            )

        for s_idx, (_, rec, col) in enumerate(series):
            val = rec[m_key]
            bh = (val / 100.0) * ch
            bx = start_x + s_idx * (bw + gap)
            by = pad_t + ch - bh
            bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3.5" fill="{col}"/>'
            )
            if s_idx == 2:
                bars.append(
                    f'<text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9.5" '
                    f'font-weight="800" fill="var(--vqa-accent-dark)" font-family="var(--vqa-mono)">{val:.1f}</text>'
                )

        bars.append(
            f'<text x="{gx:.1f}" y="{h - 16}" text-anchor="middle" font-size="10.8" font-weight="600" '
            f'fill="var(--vqa-text)">{html.escape(m_lbl)}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;max-height:305px;">'
        + "".join(legend_parts)
        + "".join(grid_parts)
        + "".join(bars)
        + "</svg>"
    )


def render_benchmark_dashboard(project_dir: Path, lang: str = "zh") -> str:
    """Render the complete Tab 3 Benchmark Dashboard directly from verified project artifacts."""
    lk = "zh" if lang == "zh" else "en"
    rows, cis = _load_verified_benchmark_rows(project_dir)
    if not rows:
        return '<div class="vqa-card">No benchmark CSV files found in full_results/ or full_results_l336/.</div>'

    svg_prog = _build_progression_svg(rows, lang=lang)
    svg_cap = _build_capability_svg(rows, lang=lang)

    ci_cards_data = [
        (
            t(lang, "ci_1_name"),
            f"+{cis['blend_minus_E_L336']['difference_pp']:.2f} pp" if "blend_minus_E_L336" in cis else "+0.35 pp",
            f"95% CI [{cis['blend_minus_E_L336']['ci95_low_pp']:+.2f}, {cis['blend_minus_E_L336']['ci95_high_pp']:+.2f}]"
            if "blend_minus_E_L336" in cis
            else t(lang, "ci_1_rng"),
        ),
        (
            t(lang, "ci_2_name"),
            f"+{cis['E_L336_minus_D_L336']['difference_pp']:.2f} pp" if "E_L336_minus_D_L336" in cis else "+5.95 pp",
            f"95% CI [{cis['E_L336_minus_D_L336']['ci95_low_pp']:+.2f}, {cis['E_L336_minus_D_L336']['ci95_high_pp']:+.2f}]"
            if "E_L336_minus_D_L336" in cis
            else "95% CI [+5.78, +6.13]",
        ),
        (
            t(lang, "ci_3_name"),
            f"+{cis['D_minus_C']['difference_pp']:.2f} pp" if "D_minus_C" in cis else "+5.72 pp",
            f"95% CI [{cis['D_minus_C']['ci95_low_pp']:+.2f}, {cis['D_minus_C']['ci95_high_pp']:+.2f}]"
            if "D_minus_C" in cis
            else "95% CI [+5.54, +5.90]",
        ),
        (
            t(lang, "ci_4_name"),
            f"+{cis['E3000_minus_C']['difference_pp']:.2f} pp" if "E3000_minus_C" in cis else "+9.51 pp",
            f"95% CI [{cis['E3000_minus_C']['ci95_low_pp']:+.2f}, {cis['E3000_minus_C']['ci95_high_pp']:+.2f}]"
            if "E3000_minus_C" in cis
            else "95% CI [+9.31, +9.71]",
        ),
    ]
    ci_html = "".join(
        f'<div class="vqa-ci-card">'
        f'  <div class="vqa-ci-gain">{html.escape(gain)}</div>'
        f'  <div class="vqa-ci-name">{html.escape(name)}</div>'
        f'  <div class="vqa-ci-range">{html.escape(rng)}</div>'
        f'</div>'
        for name, gain, rng in ci_cards_data
    )

    t_rows = []
    for r in rows:
        meta = MODEL_META[r["variant"]]
        is_flag = r["variant"] in ("E_L336", "blend")
        tr_cls = ' class="is-flagship"' if is_flag else ""
        t_rows.append(
            f'<tr{tr_cls}>'
            f'  <td>'
            f'    <div class="vqa-model-cell">'
            f'      <span class="vqa-model-dot" style="background:{meta["color"]};"></span>'
            f'      <div>'
            f'        <div class="vqa-model-name">{html.escape(meta["code"])} · {html.escape(meta["title"][lk])}</div>'
            f'        <div class="vqa-model-sub">{html.escape(meta["backbone"])} · K={r["vocab"]:,}</div>'
            f'      </div>'
            f'    </div>'
            f'  </td>'
            f'  <td style="font-family:var(--vqa-mono);font-weight:{"800" if is_flag else "700"};color:{"var(--vqa-accent-dark)" if is_flag else "var(--vqa-text)"};">{r["val"]:.2f}%</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["yes_no"]:.2f}%</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["number"]:.2f}%</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["other"]:.2f}%</td>'
            f'  <td style="font-family:var(--vqa-mono);font-weight:{"800" if is_flag else "600"};">{r["what_color"]:.2f}%</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["how_many"]:.2f}%</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["pairs_pct"]:.2f}%</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["macs_g"]:.1f} G</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["latency_ms"]:.1f} ms</td>'
            f'  <td style="font-family:var(--vqa-mono);">{r["vram_gib"]:.2f} GiB</td>'
            f'</tr>'
        )

    return f"""
    <div translate="no" class="notranslate">
      <div class="vqa-bench-grid">
        <div class="vqa-card">
          {render_section_header("A", t(lang, "bench_a_t"), t(lang, "bench_a_s"))}
          {svg_prog}
        </div>
        <div class="vqa-card">
          {render_section_header("B", t(lang, "bench_b_t"), t(lang, "bench_b_s"))}
          {svg_cap}
        </div>
      </div>

      <div class="vqa-card" style="margin-bottom:16px;">
        {render_section_header("C", t(lang, "bench_c_t"), t(lang, "bench_c_s"))}
        <div class="vqa-table-wrap">
          <table class="vqa-table">
            <thead>
              <tr>
                <th>{html.escape(t(lang, "lb_model"))}</th>
                <th>{html.escape(t(lang, "lb_val"))}</th>
                <th>{html.escape(t(lang, "lb_yn"))}</th>
                <th>{html.escape(t(lang, "lb_num"))}</th>
                <th>{html.escape(t(lang, "lb_oth"))}</th>
                <th>{html.escape(t(lang, "lb_col"))}</th>
                <th>{html.escape(t(lang, "lb_cnt"))}</th>
                <th>{html.escape(t(lang, "lb_pair"))}</th>
                <th>{html.escape(t(lang, "lb_macs"))}</th>
                <th>{html.escape(t(lang, "lb_lat"))}</th>
                <th>{html.escape(t(lang, "lb_vram"))}</th>
              </tr>
            </thead>
            <tbody>{"".join(t_rows)}</tbody>
          </table>
        </div>
        <div class="vqa-ci-grid">{ci_html}</div>
      </div>
    </div>
    """


def render_paper_figure_caption(fig_id: str, lang: str = "zh") -> str:
    lk = "zh" if lang == "zh" else "en"
    info = next((x for x in PAPER_FIGURES_INFO if x["id"] == fig_id), PAPER_FIGURES_INFO[0])
    return (
        '<div translate="no" class="notranslate" style="padding:10px 14px;border-radius:10px;'
        'background:var(--vqa-card-subtle);border:1px solid var(--vqa-border);font-size:13px;line-height:1.6;color:var(--vqa-text-2);">'
        f'<strong style="color:var(--vqa-text);">{html.escape(info["label"][lk])}</strong> — {html.escape(info["caption"][lk])}'
        '</div>'
    )


def render_footer(lang: str = "zh") -> str:
    return f"""
    <div translate="no" class="notranslate vqa-footer">
      <div>{t(lang, 'footer_l')}</div>
      <div>{t(lang, 'footer_r')}</div>
    </div>
    """
