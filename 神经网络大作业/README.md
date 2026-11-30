# 第 15 题　分类式图文视觉问答

本项目用 VQA v2 的固定子集训练三组短答案分类模型。A 仅使用问题，B 加入冻结的 CLIP 图像特征，C 在 B 的结构上解冻 CLIP 文本塔最后一个 Transformer 块。三个分类头以相同权重起步，使用同一词表、训练样本顺序和有效批量。模型用调参集选轮次，最终用留出集的 15,939 道题统一评分。[实施方案](vqa_plan_8gb.md) · [VQA v2 数据](https://visualqa.org/download.html) · [CLIP 论文](https://proceedings.mlr.press/v139/radford21a.html)

## 实验产物

- [完整结果与对照](results/4ab8e9f7c3fc7509/summary.md)
- [训练曲线](results/4ab8e9f7c3fc7509/training_curves.png) · [分类型准确率](results/4ab8e9f7c3fc7509/accuracy_by_answer_type.png) · [同问换图与错误案例](results/4ab8e9f7c3fc7509/heldout_examples.png)
- [指标和配对置信区间](results/4ab8e9f7c3fc7509/metrics.json) · [显存预检](results/4ab8e9f7c3fc7509/preflight.json) · [逐轮训练记录](results/4ab8e9f7c3fc7509/training_history.csv)

正式运行编号为 `4ab8e9f7c3fc7509`。工作区的结果目录包含逐题预测、总体与题型指标、推理计时和运行配置。原始图片、标注、特征缓存和模型检查点放在 `D:\vqa_data`。每组的 `best.pt` 和续跑用的 `latest.pt` 位于 `D:\vqa_data\runs\4ab8e9f7c3fc7509` 下的 `A`、`B`、`C` 子目录。

## 运行环境

实测环境为 Windows、Python 3.13.2、PyTorch 2.6.0+cu126、TorchVision 0.21.0+cu126、Transformers 4.49.0 和 RTX 4070 Laptop GPU。其他依赖见 `requirements.txt`。本机已有该 CUDA 环境，直接用 `py -3.13`。如果另建环境，先从 PyTorch 的 CUDA 12.6 wheel 索引安装上述 torch 和 torchvision，再安装 `requirements.txt`。[PyTorch 历史版本安装说明](https://pytorch.org/get-started/previous-versions/)

## 复现实验

在项目目录的 PowerShell 中运行以下命令。所有命令接受 `--data-root` 和 `--config`，也可通过 `VQA_DATA_DIR` 指定数据目录。模型下载固定到 `experiment.json` 里的 Hugging Face 提交版本。

```powershell
py -3.13 -u prepare_data.py all
py -3.13 -u extract_features.py model
py -3.13 -u extract_features.py preflight
py -3.13 -u extract_features.py text --batch-size 256
py -3.13 -u extract_features.py images --batch-size 32
py -3.13 -u train.py --variant A
py -3.13 -u train.py --variant B
py -3.13 -u train.py --variant C
py -3.13 -u evaluate.py
```

数据脚本从 COCO 的官方 S3 图像存储逐张下载入选图片，重复运行会跳过已就绪的文件。训练在每轮结束后保存模型、优化器和缩放器状态。中断后重跑同一条训练命令，会从最新完整轮次继续。评估读取三组最佳检查点并验证分类头的初始权重哈希和最佳轮次。

三组各训练 10 轮，使用 AdamW 和 FP16 混合精度。实测预检后，C 采用单批 64，和 A、B 的有效批量一致。若在另一台机器上需要缩小显存占用，可在另存的配置中将 `text_micro_batch` 设为 8，再通过 `--config` 在三组训练和评估中统一使用该配置。训练损失对 1,000 个候选的软标签采用 BCE，每个样本只预测一个答案。

## 10 轮与 20 轮复验

三个模型都从各自的第 10 轮模型、优化器和缩放器状态续训至第 20 轮。续训配置只增加轮数。两种训练预算各自按原调参集选检查点，再统一评估第二批 3,000 张图上的 16,077 道题。第二批图像与原三份划分互斥。[查看复验结果](results/val2014_43_3000_3000/comparison.md)

```powershell
foreach ($variant in @('C', 'A', 'B')) {
    py -3.13 -u train.py --config experiment_20epochs.json --continue-from experiment.json --variant $variant
}
py -3.13 -u prepare_data.py all --config evaluation_second_holdout.json --splits heldout
py -3.13 -u extract_features.py all --config evaluation_second_holdout.json --splits heldout
py -3.13 -u evaluate.py --heldout-config evaluation_second_holdout.json
py -3.13 -u evaluate.py --config experiment_20epochs.json --heldout-config evaluation_second_holdout.json
```

用下面的演示命令加载续训模型时，加上 `--config experiment_20epochs.json`。

## 演示

下面两个命令已在留出集图片上实测，C 分别回答 `yes` 和 `no`。替换图片路径和英文问题即可演示新样本。输出包含得分最高的候选答案及各自的 sigmoid 分值。使用 `--variant B` 可演示冻结版。留出集示例的图片 ID、原问题和人工答案在 `heldout_examples.json` 中。

```powershell
py -3.13 demo.py --image 'D:\vqa_data\images\val2014\COCO_val2014_000000005513.jpg' --question 'Is it cloudy today?' --top-k 3
py -3.13 demo.py --image 'D:\vqa_data\images\val2014\COCO_val2014_000000424601.jpg' --question 'Is it cloudy today?' --top-k 3
```

## 计分与统计口径

- 答案词表从训练图像对应的十人回答按总票数选 Top 1,000。没有词内答案的训练题跳过，调参集与留出集的全部问题参与计分。逐题评估使用官方答案规范化和十人留一法，`vqa_score` 在 0 到 1 之间，准确率为该分数的百分制平均。[官方评测与代码](https://visualqa.org/evaluation.html)
- 同问换图采用官方验证集配对，两题都进入留出集的无序题对共 540 个。分母固定，只有两张图对应问题都得满分才算一对成功。题型明细按 `question_type` 统计，Yes/no、Number、Other 使用 `answer_type`。[VQA v2 配对与字段](https://visualqa.org/download.html) · [VQA v2 论文](https://arxiv.org/abs/1612.00837)
- 推理延迟从内存中的图像和问题开始，包含预处理、编码和输出。单样本 MACs 以一次乘加为 1 MAC，计入矩阵乘与卷积。显存使用 PyTorch 的 `max_memory_allocated` 统计，结果同时提供保留显存峰值。

VQA 标注来自 VQA Consortium，COCO 原图使用其各自许可。数据脚本保留来源和归档哈希以便引用与复核。[标注许可](https://visualqa.org/terms.html) · [COCO 使用条款](https://cocodataset.org/#termsofuse)
