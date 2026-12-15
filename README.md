# 第 15 题 · 图文视觉问答（VQA v2）

给一张图片，用简短的英文提问，系统从固定答案词表中选择短答案并显示置信度。可以试问颜色、数量和物体类别，也可以用同一句话问两张不同的图片。

[英文论文 PDF](paper/vqa_ieee_paper.pdf) · [Overleaf 源码包](vqa_ieee_paper_overleaf.zip) · [实验结果表](p1_results/comparison.csv) · [课堂演示提纲](课堂演示.md) · [单图截图](diagnostics/demo_single.png) · [同问换图截图](diagnostics/demo_pair.png)

**主要结果**　在 VQA v2 公开验证集的 40,504 张图、214,354 道题上，E-L336 得到 68.1133%，融合模型得到 **68.4669%**。采用同一轮评估的预测，两者相差 **+0.3536 个百分点**。融合对数量题有帮助，颜色题平均下降 0.39 个百分点。演示默认使用融合，可切换为 E-L336 单模型。

## 直接演示

- 在已配置好的 Windows 电脑上双击 [run_demo.cmd](run_demo.cmd)，首次加载需等待模型进入显存。网页只监听本机，默认从 `http://127.0.0.1:7860` 开始选择可用端口。关闭命令窗口即可停服。
- 进入「单图问答」，点一张示例图或上传新图，输入问题后点击「回答问题」。下方的 12×12 热图来自 E-L336 分支。两种模式的前五名均展示未校准的 sigmoid 分数，各项之和可能超过 100%。
- 进入「同问换图」，点「比较两张图的回答」。同一句 `What color is the bike?` 对应两个人工多数答案 `black` 和 `white`。观察答案是否变化，再分别核对对错。
- 演示只需示例图、词表、模型和依赖。无需 COCO 图片压缩包、训练缓存或网络推理。答辩前建议关闭其他占用大量显存的程序。

### 在新电脑上安装

本次实验使用 Python 3.13.2、PyTorch 2.6.0+cu126 和 8 GB RTX 4070 Laptop GPU。演示和新实验需要支持 BF16 的 NVIDIA 显卡与合适的 CUDA 驱动。下面是 Windows PowerShell 命令，在解压后的项目根目录执行。设置当前窗口的 PATH 后，后续命令均使用项目虚拟环境。

```powershell
py -3.13 -m venv .venv
$env:Path = (Resolve-Path .\.venv\Scripts).Path + ";" + $env:Path
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python download_weights.py
python download_backbones.py
python demo_app.py --open
```

**提交包**包含代码、训练日志、预测、图表、论文及演示截图。两个下载脚本分别补齐约 614 MB 的原项目权重和约 2.32 GB 的 CLIP 主干。**含权重的演示包**已包含这两部分，两个脚本会校验并跳过匹配文件。两种包均需安装 Python 依赖。直接使用 Git 工作副本时也可通过 `git lfs pull` 获取原项目权重。

权重来源为 [原项目 52087cd](https://github.com/lkylkyhyl/shenjingwangluo/tree/52087cda27465e5c8fda46b0f549c821608f270c)。[权重清单](demo_assets/checkpoints.json)保存每个文件的 SHA-256 和大小。[主干下载脚本](download_backbones.py)固定公开版本和 SHA-256。演示加载 7 个模型，并由其中的 D-L336 和 E-L336 计算融合结果。另一个 B/32 E 检查点用于历史对照。

## 实验说明

### 题目要求的两组对比

下表来自原项目的[历史实验](full_results/summary.md)，均用 Top-1000 答案词表，A、B、C 的分类头初始参数哈希相同。A 组只使用问题，B 组加入冻结的图像特征，C 组再微调最后一个文本 Transformer 块。

| 对照 | 公开验证集 VQA Accuracy | 相邻差值 |
| --- | ---: | ---: |
| A · 仅问题 | 40.09% | — |
| B · 冻结图文编码器 | 49.85% | +9.76 个百分点 |
| C · 仅解冻文本末层 | 53.97% | +4.12 个百分点 |

图像提供了仅靠问题无法获得的信息。C 组还说明，在图像编码器保持冻结时，少量文本微调也能提高准确率。其他历史模型同时改变了结构、输入分辨率、词表或训练方法。[B/32 结果](full_results/comparison_table.csv)与 [L336 结果](full_results_l336/comparison_l336.csv)保留原始统计口径。历史 D-L336 到 E-L336 的约 5.95 个百分点包含多项变化，单个模块的贡献见下方消融。

### P1 · 在开发集选择融合权重

D-L336 使用全局图像向量。E-L336 还使用 12×12 的空间图块、跨模态注意力和语义定位。两者共用冻结的图像编码器、文本前缀和有序的 3,000 类词表。本次直接加载原项目全量训练得到的权重，在 21,462 道开发题上比较包含纯 E 的 8 个候选设置。[开发集记录](p1_results/pilot/blend/dev.json)显示最佳为 `0.70 × E logits + 0.30 × D logits`。先加权原始分类输出，再取最大值对应的答案。

| 评价项 | 样本量 | D-L336 | E-L336 | 融合 | 融合相对 E 的变化（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 总体 | 214,354 题 | 62.18% | 68.11% | **68.47%** | +0.35 |
| 是非 | 80,541 题 | 81.59% | 85.29% | 85.68% | +0.39 |
| 数字 | 28,134 题 | 43.91% | 49.61% | 50.10% | +0.50 |
| 其他 | 105,679 题 | 52.25% | 59.95% | 60.24% | +0.29 |
| How many | 23,356 题 | 50.23% | 56.94% | 57.37% | +0.43 |
| What color / colour | 20,529 题 | 54.55% | 74.97% | 74.58% | −0.39 |
| 互补题两题都满分 | 95,114 对 | 34.06% | 41.04% | 41.23% | +0.19 |

- 差值在舍入前计算。按图像进行 2,000 次配对 bootstrap，总分差的 95% 区间为 [+0.27, +0.43] 个百分点。区间只反映当前预测在不同评估图像样本上的波动。
- 第一批为 6,000 张图、32,016 道题，其后只对剩余 34,504 张图、182,338 道题进行推理。两批按题号合并。完整结果已包含第一批，不能把两者当成两次独立复现。
- 融合改变了 22,066 道题的答案，其中 7,275 道得分提高，6,191 道降低，8,600 道得分相同。历史公开验证结果曾用于提出融合思路，所以这里报告探索性结果。没有使用竞赛隐藏测试服务器。
- [延迟记录](diagnostics/latency.json)采用 batch 1、336×336、32 个文本 token、15 次预热、60 次计时。前向中位耗时从 90.49 ms 增至 92.45 ms，7 个演示模型同时驻留时的峰值分配显存从 3.08 增至 3.13 GiB。统计不含图片解码、分词、热图、其他对照模型和网页开销。

[全量逐题预测](p1_results/val2014/blend/predictions.csv.gz) · [全量统计与置信区间](p1_results/val2014/blend/comparison.json) · [初始子集统计](p1_results/pilot/blend/comparison.json)

### P1 · 两个单因素消融

三组均从相同初始化训练 8 轮，使用同一批 8,000 张训练图片、相同的问题顺序、学习率和 batch 128，分别按开发集得分选取最佳轮次。三组共用全训练分区统计出的 3,000 类词表。评估使用相同的 6,000 张图片、32,016 道题。训练数据规模与上表不同，差值在本表内部计算。

| 设置 | 最佳轮次 | 总分 | 颜色题 | 相对本表基准的差值与 95% 区间（百分点） |
| --- | ---: | ---: | ---: | ---: |
| E-L336 基准 | 8 | 57.04% | 62.03% | — |
| 关闭全局特征 dropout | 7 | 56.90% | 61.53% | −0.15 [−0.44, +0.14] |
| 移除语义定位分支 | 8 | 54.33% | 51.09% | −2.71 [−3.16, −2.29] |

移除语义定位后，颜色题下降 10.94 个百分点，说明这条分支在此训练规模下尤其有用。关闭全局特征 dropout 的差值区间跨过零，单次随机种子的证据不足以确定其效果。保留原有设置。完成特征缓存后，三组训练共约 18 分钟，峰值分配显存 5.04 GiB。

[消融统计](p1_results/pilot/ablation/comparison.json) · [消融逐题预测](p1_results/pilot/ablation/predictions.csv.gz) · [开发集曲线和权重选择](paper/figures/fig6_ablation.png) · [原模型训练曲线](paper/figures/fig2_training_curves.png)

## 数据、词表与评分

- 数据来自 [VQA v2](https://visualqa.org/download.html) 和 [MS COCO 2014](https://cocodataset.org/#download)。把同一张图的问题放在同一分区。将 `train2014` 图片 ID 排序，用 NumPy 默认随机数生成器和种子 42 打乱，前 78,783 图用于训练，最后 4,000 图用于开发。`val2014` 的 40,504 图用于公开评估。部分代码中的 `test` 指该公开评估分区。
- 只统计训练分区每题的 10 份规范化人工答案。删除空字符串，按频次降序、同频按字典序选前 1,000 或 3,000 类。推理时核验词表顺序。所有答案都在词表外的训练题不参与梯度更新。422,295 道训练候选题分别保留 402,559 和 413,527 道。子集训练取同一排列前 8,000 图，42,539 道题中保留 41,647 道。子集评估用种子 43 从公开验证集抽取 6,000 张图。
- 评估保留全部题目。十人留一法下，当回答与 0、1、2、3、至少 4 份标注一致时，分别得 0、0.3、0.6、0.9、1 分。VQA Accuracy 为平均得分乘 100%。`*_tenths` 保存整数 0、3、6、9、10。数字题还包括时间、号码等，`How many` 更直接地衡量计数。按开头统计的问题类型会与按答案类别统计的分组重叠。
- [参考评分代码](https://github.com/GT-Vision-Lab/VQA/blob/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py)对清理空白后十人一致的答案保留原文。历史脚本统一规范化全部答案。此差异导致 3,000 类词表下全体标注均为词表外的题数从历史的 4,796 变为 4,808。新评估采用前一种规则。E-L336 复评有 830 道题得分与旧数组不同，评分规则、推理精度、运行环境和批次安排都可能影响结果。融合增益始终用本轮 E-L336 比较。
- 历史错误分析见 [diagnostics.json](diagnostics/diagnostics.json)。参考答案为 1 或 2 的计数题上，E-L336 得 72.56%，6 及以上时只有 20.99%。在两边均有词内满分答案、且满分答案集合无交集的 57,862 对同问换图中，历史 D-L336 和 E-L336 的双满分率分别为 40.64% 和 51.34%。筛选参考了标注，应单列分母。

## 复查结果或复现实验

### 仅复核已有结果，不启动模型

```powershell
python -m pip install numpy pandas
python summarize_p1.py
```

脚本核对题号、图像、子集复用、词表、训练初始化、开发集选型、分项均值及配对置信区间，生成 [comparison.csv](p1_results/comparison.csv)。若要对照十份人工投票逐项复算，再执行以下两条命令。下载脚本还需 `requests`，已包含在 requirements.txt。

```powershell
python download_full_vqa.py --metadata-only
python summarize_p1.py --annotations
```

完整检查还会验证题目前缀及互补对，生成 [consistency.json](p1_results/consistency.json)。共核对 739,110 条模型回答，包含全量三列预测与消融三列预测。初始融合子集逐行对照全量文件，仅计一次。`python analyze_existing_scores.py` 可从原项目得分数组和人工标注重建历史分组诊断。

### 从公开数据重做融合与消融

只需展示或核对已有结果时可跳过本节。关闭演示服务后再训练。建议在新 PowerShell 窗口中使用项目虚拟环境，并指定一个空间足够的新数据目录。数据目录优先取 `VQA_DATA_DIR`，其次取本机的 `.vqa-data-dir` 文本文件，最后使用项目的 `data`。下例将新结果独立保存，保留原有检查点和论文数据。

```powershell
$env:Path = (Resolve-Path .\.venv\Scripts).Path + ";" + $env:Path
$env:VQA_DATA_DIR = Join-Path (Get-Location) "data\repro"
$env:VQA_P1_RESULTS_DIR = Join-Path $env:VQA_DATA_DIR "p1_results"
python download_full_vqa.py --metadata-only
python p1_data.py --metadata
python fetch_dev_images.py --splits train dev test
python p1_data.py --extract train dev test --batch-size 32
python blend_l336.py --pilot --evaluate
python download_full_vqa.py --val-only
python complete_val.py
python train_l336.py --pilot
python blend_l336.py --pilot --ablations
python summarize_p1.py --annotations
```

`p1_l336_v1` 保存子集划分、视觉特征、训练检查点和剩余验证集的批次预测。下载、特征提取和验证集补齐均支持继续未完成的部分。若只做消融，可跳过融合、`--val-only`、`complete_val.py` 和需要三组结果齐全的汇总脚本。`--force` 会重新训练相应变体。变更权重、划分或词表时应使用新缓存目录。

### 从头训练全量模型

该步骤用到两个 COCO 图片压缩包和两套特征缓存，建议预留至少 75 GB 空间。新开终端，先安装依赖和两套主干，另设 `VQA_EXPERIMENT_DIR`，避免训练程序直接复用随附的最佳模型。先构建 B/32 的题目索引和标签缓存，再构建 L336 缓存。

```powershell
$env:Path = (Resolve-Path .\.venv\Scripts).Path + ";" + $env:Path
$env:VQA_DATA_DIR = Join-Path (Get-Location) "data\full"
$env:VQA_EXPERIMENT_DIR = Join-Path $env:VQA_DATA_DIR "new_runs"
python download_full_vqa.py
python prepare_full_cache.py
python prepare_l336_cache.py --batch-size 32
python train_full.py
python evaluate_full.py
python train_l336.py
python evaluate_l336.py
python blend_l336.py --evaluate
```

`full_runs`、`full_results` 以及对应的 `_l336` 目录分别存放模型与结果。新评估会保存题号和原始答案。原项目中另有 36,984 道训练候选题的早期实验，`results` 和 `runs` 保留其历史记录。早期缓存工具需要原始 `processed` 分区的三个 parquet 文件、`images_240.npy` 及其索引，这些文件未随原仓库提供。当前的全量流程、P1 子集和演示可独立运行。历史 4,504 题切片已保留题号。

### 论文与图表

[英文 IEEE 论文](paper/vqa_ieee_paper.pdf)共 8 页，随附 [LaTeX 源文件](paper/vqa_ieee_paper.tex)、[文献](paper/references.bib)和图表。上传 [Overleaf 源码包](vqa_ieee_paper_overleaf.zip)后以 `vqa_ieee_paper.tex` 为主文件编译。作者栏使用课程和题目名称，提交前可按学校要求填写个人信息。

在没有配置输出目录覆盖的终端运行 `python draw_paper_figures.py` 可由随附结果重画图表。若已安装 Tectonic，可进入 `paper` 文件夹后运行 `tectonic -X compile vqa_ieee_paper.tex`。`python demo_app.py --export-examples` 可导出样例预测和热图，`python demo_app.py --benchmark` 可测量单模型和融合前向用时。上述命令会更新对应输出文件。
