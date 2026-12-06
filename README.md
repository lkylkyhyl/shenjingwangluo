# Topic 15: Multimodal Visual Question Answering (VQA v2)

**Register-Free MaskCLIP Spatial Cross-Attention and Dual-Scale Adaptation for Memory-Efficient Visual Question Answering**

An end-to-end, reproducible course project for *Neural Networks and Deep Learning (Topic 15: Multimodal VQA)* evaluated on both a 37k low-data subset and the **complete official VQA v2 `val2014` benchmark (214,354 questions, 40,504 images, 95,114 official complementary pairs)** under a strict single-consumer **8 GB VRAM** budget (NVIDIA GeForce RTX 4060 Laptop GPU).

---

## 1. Key Results on Official VQA v2 `val2014` (214,354 QA)

All metrics use exact **official ten-annotator leave-one-out VQA accuracy** (including all out-of-vocabulary questions in the evaluation denominator), paired image-cluster bootstrap 95% confidence intervals over all 40,504 images, and strict zero-image-overlap train/dev/test splits.

| Model | Backbone | Vocab ($K$) | Dev VQA | **Official `val2014`** | Yes/No | Number | Other | What color | How many | Comp. Pairs (`/ 95,114`) | MACs (G) | GPU Latency | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A`: Question-Only | Text-B/32 | 1,000 | 40.06% | 40.09% | 66.22% | 29.74% | 22.93% | 36.84% | 34.38% | 7,680 (8.1%) | 1.22 | 7.65 ms | 698 MiB |
| `B`: Frozen Global Fusion | ViT-B/32 | 1,000 | 50.04% | 49.85% | 69.17% | 35.60% | 38.92% | 51.40% | 41.52% | 19,848 (20.9%) | 5.63 | 14.36 ms | 778 MiB |
| `C`: Global Fusion + Text-1 | ViT-B/32 | 1,000 | 53.68% | 53.97% | 70.85% | 37.96% | 45.37% | 52.91% | 43.64% | 20,918 (22.0%) | 5.63 | 15.99 ms | 706 MiB |
| `D`: Norm-FiLM + Recipe | ViT-B/32 | 1,000 | 59.45% | 59.69% | 80.42% | 40.70% | 48.94% | 56.99% | 46.55% | 29,859 (31.4%) | 5.64 | 17.90 ms | 862 MiB |
| `E`: $7{\times}7$ Spatial XAttn | ViT-B/32 | 1,000 | 62.77% | 62.41% | 81.46% | 42.15% | 53.27% | 73.49% | 48.48% | 33,358 (35.1%) | 5.84 | 20.77 ms | 2,138 MiB |
| `E-3000`: $7{\times}7$ Spatial (3k) | ViT-B/32 | 3,000 | 63.24% | 63.48% | 81.51% | 42.88% | 55.21% | 73.94% | 49.17% | 33,919 (35.7%) | 5.84 | 20.55 ms | 2,167 MiB |
| `D-L336`: Global Norm-FiLM | ViT-L/14@336 | 3,000 | 62.00% | 62.17% | 81.57% | 43.94% | 52.24% | 54.56% | 50.25% | 32,380 (34.0%) | 195.83 | 31.06 ms | 1,252 MiB |
| **`E-L336`: MaskCLIP $12{\times}12$** | **ViT-L/14@336** | **3,000** | **67.89%** | **68.11%** | **85.29%** | **49.63%** | **59.94%** | **75.00%** | **56.95%** | **39,019 (41.0%)** | **196.59** | **33.54 ms** | **3,074 MiB** |

### Core Technical Highlights
1. **Normalized FiLM Fusion & Optimization Dynamics (`D`, +5.72 pp over `C`):** Fixes L2-normalized multiplicative norm collapse ($\|v \odot q\|_2 \approx 1/\sqrt{d} \ll 1$) with symmetric FiLM gating, empirical prior-bias initialization ($b_c = \log\frac{p_c}{1-p_c}$), sum-over-classes Soft-BCE, and warmup + cosine decay.
2. **Spatial Cross-Attention & Vocabulary Crossover (`E` / `E-3000`, +9.51 pp over `C`):** Retains all 50 ViT-B/32 visual tokens with 2-layer cross-attention and dual-tower top-2-block tuning; cross-scale comparison on the identical 4,504 held-out questions uncovers a vocabulary-size crossover ($1\text{k} > 3\text{k}$ at 37k QA vs. $3\text{k} > 1\text{k}$ at 422k QA).
3. **Overcoming ViT-Large Register Collapse via Register-Free MaskCLIP (`E-L336`, 68.11%, +14.15 pp over `C`, +5.95 pp over `D-L336`):**
   - Raw Layer-24/23 ViT-L/14@336 patches suffer from **ViT register collapse** (0.0% spatial hit rate on peripheral targets). Extracting Block-23 **MaskCLIP Value-Projected** $24{\times}24 \rightarrow 12{\times}12$ patches restores sharp spatial alignment while keeping all 24 vision blocks frozen.
   - Combines **direct full-image $336{\times}336$ resize** (no center crop), **parameter-free open-vocabulary semantic grounding** (learnable temperature $\tau \rightarrow 60.0$ anchored to frozen CLIP text $q_{\text{clip}}$), **2-layer 12-head cross-attention strictly over the 144 spatial patches**, and **Global-Stream Modality Dropout ($p=0.25$)** to eliminate dominant-color shortcuts.

---

## 2. Environment Setup

### Hardware & Software Tested
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.8; peak training VRAM is `2.17 GiB` for `E-3000` and `3.00 GiB` for `E-L336`)
- **Host RAM:** 16 GB (chunked FP16 streaming avoids loading full caches into RAM)
- **Disk Space:** ~55 GB recommended for official MS COCO 2014 zips + ViT-B/32 & ViT-L/14@336 caches (configured in `full_config.py` and `l336_config.py`, defaulting to `D:/vqa_full_data`)
- **Python:** 3.13 (compatible with Python 3.10+)

### Installation
```bash
# 1. Install PyTorch with CUDA support (adjust CUDA index URL to match your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Install remaining dependencies
pip install -r requirements.txt
```

Pretrained OpenCLIP weights (`ViT-B-32-quickgelu` / `openai` and `ViT-L-14-336-quickgelu` / `openai`) download automatically via `open-clip-torch` / Hugging Face Hub on first run (and work fully offline once cached).

---

## 3. Data Acquisition & Splits

We use the public **VQA v2** annotations/questions and **MS COCO 2014** images:
- Official VQA v2 metadata: `https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/` (`v2_Questions_{Train,Val}_mscoco.zip`, `v2_Annotations_{Train,Val}_mscoco.zip`, `v2_Complementary_Pairs_Val_mscoco.zip`)
- Official MS COCO 2014 images: `http://images.cocodataset.org/zips/train2014.zip` (~13 GB) and `val2014.zip` (~6.2 GB)

Edit `FULL_DATA_DIR` in `full_config.py` and `l336_config.py` if you prefer a storage directory other than `D:/vqa_full_data`, then run the resumable multi-connection downloader:

```bash
python download_full_vqa.py
```

**Strict Zero-Leakage Splits (verified programmatically via `image_id` set-intersection assertions):**
- **Full VQA v2:** 82,783 `train2014` images split (seed 42) into **78,783 train images (422,295 QA)** and **4,000 dev images (21,462 QA)**; locked test set = **complete official `val2014` (40,504 images, 214,354 QA, 95,114 pairs)**.
- **Small-Scale Subset (37k):** 6,898 `train2014` images (36,984 QA), 869 `val2014` val images (5,024 QA), and 869 `val2014` test images (4,504 QA, exact subset of official `val2014`).

---

## 4. End-to-End Reproduction Guide

### A. Quick Launch: Interactive Live Web Demo (Uses Included Git LFS Checkpoints)
All eight full-scale VQA v2 `best.pt` checkpoints (`full_runs/` and `full_runs_l336/`) are tracked via **Git LFS**. Make sure Git LFS is enabled (`git lfs install && git lfs pull`), then launch the offline Gradio web application directly:

```bash
python demo_app.py
```
Open **`http://127.0.0.1:7860`** in your browser to test:
- Any uploaded photo or held-out unseen MS COCO `val2014` image with free-form English questions
- Real-time 5-model controlled progression (`A → C → D → E-3000 → E-L336`)
- Live internal **`12×12` MaskCLIP Grounding Attention Heatmap** overlay from `E-L336`
- Same-question complementary-pair visual grounding test (Tab 2)

### B. Reproduce Full VQA v2 — Flagship ViT-L/14@336 MaskCLIP Suite (`D-L336`, `E-L336`)
Requires `download_full_vqa.py` and `prepare_full_cache.py` (which creates the shared train/dev/val2014 index & Top-3,000 vocabularies):

```bash
# 1. Extract resumable 4,000-image FP16 MaskCLIP 12x12 + CLS chunks (32 chunks, ~27.5 GB, ~51 min on RTX 4060)
#    Tip: add --preflight-only first to verify Register-Free MaskCLIP parity & zero register collapse
python prepare_l336_cache.py --batch-size 64 --workers 8

# 2. Train controlled global control D-L336 (35.8 min) and flagship E-L336 (71.8 min)
python train_l336.py --variants D_L336 E_L336

# 3. Evaluate on all 214,354 official val2014 QA, 95,114 pairs, 4,504 scaling slice, bootstrap CIs & online latency
python evaluate_l336.py
```

### C. Reproduce Full VQA v2 — ViT-B/32 Progression Suite (`A`, `B`, `C`, `D`, `E`, `E-3000`)
```bash
# 1. Build splits, Top-1000/Top-3000 vocabularies, compact sparse targets & chunked layer-10 visual cache (~8.5 min)
python prepare_full_cache.py

# 2. Train all six ViT-B/32 models (can pass any subset via --variants)
python train_full.py --variants A B C D E E_v3000

# 3. Full evaluation on 214,354 official val2014 QA + paired bootstrap + efficiency profiling
python evaluate_full.py
```

### D. Reproduce Small-Scale 37k Data-Scaling Suite (`A`–`E-3000`)
```bash
python extract_cache.py
python train_experiments.py --variants A B C D E E_v3000
python evaluate_all.py
```

### E. Regenerate Paper Figures & Compile IEEE Conference PDF
All figures in `paper/figures/` are generated programmatically directly from the verified evaluation outputs (`full_results/`, `full_results_l336/`, `results/`, `full_runs/`, `full_runs_l336/`):

```bash
# 1. Regenerate all 5 vector PDF/PNG figures (including 12x12 MaskCLIP attention overlays in Fig. 5)
python draw_paper_figures.py

# 2. Compile IEEE LaTeX paper (with tectonic, pdflatex+bibtex, or Overleaf)
cd paper
tectonic -X compile vqa_ieee_paper.tex
```
> **Note before submission:** Update the author name, student ID, department, and email placeholders at lines 26–29 of [`paper/vqa_ieee_paper.tex`](paper/vqa_ieee_paper.tex) before compiling your final PDF.

---

## 5. Repository Structure

```text
.
├── README.md                    # Project overview, verified metrics, and reproduction instructions
├── requirements.txt             # Python package dependencies
├── demo_app.py                  # Interactive offline Gradio demo (A, C, D, E-3000, E-L336 + 12x12 attention)
├── vqa_scoring.py               # Exact official VQA v2 normalization, 10-annotator scoring & paired bootstrap
│
├── l336_config.py               # Hyperparameters & paths for ViT-L/14@336 suite (D-L336, E-L336)
├── l336_models.py               # Register-Free MaskCLIP extraction, Open-Vocab Grounding, XAttn & Online models
├── prepare_l336_cache.py        # Preflight checks + resumable FP16 chunked 336x336 MaskCLIP feature extractor
├── train_l336.py                # Mixed-precision BF16 trainer for D-L336 & E-L336
├── evaluate_l336.py             # Official 214k val2014 evaluator, bootstrap CI, MACs, online latency & 12x12 maps
│
├── full_config.py               # Hyperparameters & paths for Full VQA v2 ViT-B/32 suite (A..E-3000)
├── models.py                    # ViT-B/32 model definitions (A..E-3000), FiLM head, 7x7 XAttn & Online wrappers
├── download_full_vqa.py         # Resumable multi-connection official VQA v2 + MS COCO 2014 downloader
├── prepare_full_cache.py        # Full split generator, vocab builder & chunked FP16 layer-10 cache extractor
├── train_full.py                # Full VQA v2 trainer for A..E-3000 (3.00 GiB / 2.17 GiB peak VRAM)
├── evaluate_full.py             # Official 214k val2014 evaluator for A..E-3000
│
├── config.py                    # Hyperparameters & paths for Small-Scale 37k scaling study
├── extract_cache.py             # Small-scale 37k cache extractor
├── train_experiments.py         # Small-scale 37k trainer for A..E-3000
├── evaluate_all.py              # Small-scale 4,504 test evaluator
│
├── draw_paper_figures.py        # Vector figure generator (Figs. 1–5) directly from verified JSON/CSV artifacts
├── paper/
│   ├── vqa_ieee_paper.tex       # 9-page English IEEE Conference LaTeX source
│   ├── vqa_ieee_paper.pdf       # Compiled publication-ready IEEE PDF (zero Overfull hbox warnings)
│   ├── references.bib           # 19 BibTeX references
│   └── figures/                 # Vector PDF + preview PNG figures (fig1..fig5)
├── full_runs/                   # Saved ViT-B/32 checkpoints (A..E-3000) & training histories
├── full_runs_l336/              # Saved ViT-L/14@336 checkpoints (D-L336, E-L336) & training histories
├── full_results/                # Verified ViT-B/32 official val2014 JSON/CSV evaluation reports
├── full_results_l336/           # Verified ViT-L/14@336 official val2014 JSON/CSV reports & 12x12 attention maps
├── runs/ & results/             # Small-scale 37k checkpoints & evaluation reports
└── demo_samples/                # Curated held-out val2014 demo images & metadata
```
