"""After all training is locked, score the complete held-out set and export the results."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np
import torch

from vqa.experiments import BatchData, VARIANTS, load_checkpoint, predict_batches, run_identity
from vqa.files import (
    PROJECT, atomic_path, features_path, image_path, log, parser, prepared_path, read_json, read_rows,
    sha256_file, write_json,
)
from vqa.model import OnlineModel, device_for_run, load_clip, load_processor, parameter_count, read_image
from vqa.plots import answer_type_figure, case_figure, training_figure


def write_csv(path, rows):
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def vqa_accuracy(scores):
    return 10.0 * float(np.mean(scores))


def stratified(rows, scores, field):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row[field]].append(i)
    return {
        name: {"questions": len(indices), "vqa_accuracy": vqa_accuracy(scores[indices])}
        for name, indices in sorted(groups.items())
    }


def paired_bootstrap(image_ids, first, second, trials=4000):
    """Resample image clusters with replacement, carrying along all their questions."""
    groups, inverse = np.unique(image_ids, return_inverse=True)
    delta = 10.0 * (second.astype(np.int16) - first.astype(np.int16))
    per_image_delta = np.bincount(inverse, weights=delta)
    per_image_count = np.bincount(inverse)
    rng = np.random.default_rng(42)
    distributions = []
    for start in range(0, trials, 100):
        draws = rng.integers(0, len(groups), size=(min(100, trials - start), len(groups)))
        distributions.extend(per_image_delta[draws].sum(axis=1) / per_image_count[draws].sum(axis=1))
    return {
        "difference_pp": float(delta.mean()),
        "ci95_pp": np.quantile(distributions, (0.025, 0.975)).tolist(),
        "image_bootstrap_replicates": trials,
    }


def macs_for(config, clip, use_vision):
    """Dense conv and matmul MACs, counting both attention products at full sequence length."""
    def transformer_macs(settings, length):
        width = settings.hidden_size
        attention = 4 * length * width**2 + 2 * length**2 * width
        mlp = 2 * length * width * settings.intermediate_size
        return (attention + mlp) * settings.num_hidden_layers

    text = clip.config.text_config
    vision = clip.config.vision_config
    embed = config["model"]["feature_dim"]
    hidden = config["model"]["hidden_dim"]
    macs = transformer_macs(text, config["model"]["token_length"]) + text.hidden_size * embed
    macs += (3 * embed + config["data"]["vocab_size"]) * hidden
    if use_vision:
        patches = (vision.image_size // vision.patch_size)**2
        macs += patches * 3 * vision.patch_size**2 * vision.hidden_size
        macs += transformer_macs(vision, patches + 1) + vision.hidden_size * embed
    return macs


def predictions_rows(rows, vocabulary, classes, scores, confidence):
    return [{
        "question_id": row["question_id"],
        "image_id": row["image_id"],
        "question": row["question"],
        "question_type": row["question_type"],
        "answer_type": row["answer_type"],
        "reference": row["reference"],
        "prediction": vocabulary[index],
        "confidence": round(float(probability), 7),
        "vqa_score": int(score) / 10,
    } for row, index, score, probability in zip(rows, classes, scores, confidence)]


def select_cases(rows, pair_indices, prediction_rows, scores):
    def show(index, section):
        row = rows[index]
        return {
            "section": section,
            "question_id": row["question_id"], "image_id": row["image_id"],
            "question": row["question"], "reference": row["reference"], "answers": row["answers"],
            "reference_votes": row["answers"].count(row["reference"]),
            "predictions": {
                variant: {"answer": saved[index]["prediction"], "confidence": saved[index]["confidence"],
                          "score": saved[index]["vqa_score"]}
                for variant, saved in prediction_rows.items()
            },
        }

    complete_c = [
        (left, right) for left, right in pair_indices
        if rows[left]["question"] == rows[right]["question"]
        and scores["C"][left] == scores["C"][right] == 10
        and prediction_rows["C"][left]["prediction"] != prediction_rows["C"][right]["prediction"]
        and scores["A"][left] + scores["A"][right] < 20
    ]
    left, right = (complete_c or pair_indices)[0]
    counting_errors = [
        i for i, row in enumerate(rows)
        if row["question"].lower().startswith("how many") and row["reference"].isdigit()
        and scores["C"][i] == 0 and len(row["question"]) < 80
    ]
    failed = max(counting_errors, key=lambda i: (
        rows[i]["answers"].count(rows[i]["reference"]), scores["B"][i],
    ))
    return [show(left, "Same question · image 1"), show(right, "Same question · image 2"),
            show(failed, "Counting error")]


def export_summary(path, result, efficiency, stats, config):
    results = result["variants"]
    diffs = result["comparisons"]
    settings = config["train"]
    offset = stats["data"].get("heldout_offset", 0)
    split_note = "留出集来自 VQA v2 官方验证集的固定子集。"
    if offset:
        end = offset + stats["splits"]["heldout"]["images"]
        split_note += f"按固定种子打乱图像后，取第 {offset + 1:,} 至第 {end:,} 张。"
    lines = [
        "# 第 15 题图文视觉问答实验结果", "",
        f"实验编号 `{result['run_id']}`。每组训练 {settings['epochs']} 轮，以调参验证分数选最佳轮次。",
        f"训练使用 {stats['splits']['train']['covered_questions']:,} 道词表内有人工答案的题。"
        f"调参集 {stats['splits']['dev']['questions']:,} 题，留出集 {stats['splits']['heldout']['questions']:,} 题，均完整计分。",
        f"三组有效批量为 {settings['batch_size']}，C 的实际单批为 {settings['text_micro_batch']}。",
        split_note + "下列准确率使用十人留一的官方 VQA 计分。", "",
        "| 模型 | 最佳轮次 | 调参集 % | 留出集 % | Yes/no % | Number % | Other % | 同问换图双满分 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"A": "仅问题", "B": "冻结图文融合", "C": "图文融合微调文本末层"}
    for name, item in results.items():
        group = item["by_answer_type"]
        lines.append(
            f"| {name} {names[name]} | {item['best_epoch']} | {item['best_dev_accuracy']:.2f} | {item['vqa_accuracy']:.2f} | "
            f"{group['yes/no']['vqa_accuracy']:.2f} | {group['number']['vqa_accuracy']:.2f} | "
            f"{group['other']['vqa_accuracy']:.2f} | {item['both_correct_pairs']}/{result['pairs']} |"
        )
    lines.extend(["", "## 两组对照", ""])
    for key, name in (("B_minus_A", "加入图像"), ("C_minus_B", "解冻文本末层")):
        difference = diffs[key]
        low, high = difference["ci95_pp"]
        lines.append(f"- **{name}** {difference['difference_pp']:+.2f} 个百分点。"
                     f"按图像成对重采样得到的 95% 区间为 [{low:+.2f}, {high:+.2f}]。")
    other_gain = results["C"]["by_answer_type"]["other"]["vqa_accuracy"] - results["B"]["by_answer_type"]["other"]["vqa_accuracy"]
    number_gain = results["C"]["by_answer_type"]["number"]["vqa_accuracy"] - results["B"]["by_answer_type"]["number"]["vqa_accuracy"]
    lines.extend([
        "",
        f"微调带来的整体提升主要来自 Other 类。它比冻结版高 {other_gain:.2f} 个百分点，"
        f"Number 类高 {number_gain:.2f} 个百分点。同问换图双满分分别为 "
        f"A {results['A']['both_correct_pairs']} 对、B {results['B']['both_correct_pairs']} 对、"
        f"C {results['C']['both_correct_pairs']} 对，两个图文模型在这一诊断的成绩接近。",
    ])
    lines.extend(["", "| 问题类型 | 题数 | A % | B % | C % |", "|---|---:|---:|---:|---:|"])
    for prefix, name in (("what color", "What color"), ("how many", "How many")):
        values = [item["question_prefix_diagnostics"][prefix] for item in results.values()]
        lines.append(
            f"| {name} | {values[0]['questions']:,} | "
            + " | ".join(f"{value['vqa_accuracy']:.2f}" for value in values)
            + " |"
        )
    oracle = result["oracle"]
    lines.extend([
        "",
        f"固定答案词表的得分上限为 {oracle['fixed_vocab_accuracy']:.2f}%。"
        f"使用全部人工答案时为 {oracle['all_references_accuracy']:.2f}%，上限相差 {oracle['vocab_cost_pp']:.2f} 个百分点。",
        "",
        "## 复杂度和效率", "",
        "| 模型 | 部署参数 | 可训练参数 | 单样本 MACs | 推理中位数 ms | 训练峰值 MiB | 训练用时 min |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in efficiency:
        lines.append(
            f"| {row['variant']} | {row['deployment_parameters']:,} | {row['trainable_parameters']:,} | "
            f"{row['macs_per_sample']:,} | {row['latency_p50_ms']:.2f} | {row['train_peak_allocated_mib']:.0f} | "
            f"{row['training_seconds'] / 60:.2f} |"
        )
    lines.extend([
        "",
        "MACs 按 224 × 224 图像、32 个 token 的单样本路径统计矩阵乘和卷积，注意力以稠密矩阵乘计。"
        "A 只部署文本塔和分类头。延迟为从内存中的图像和问题到答案的 100 次测量中位数，先预热 20 次。"
        "训练用时合计记录每轮训练步，训练峰值为 PyTorch allocated 显存。",
        "",
        "[训练曲线](training_curves.png) · [分类型图表](accuracy_by_answer_type.png) · [留出集案例](heldout_examples.png) · "
        "[完整指标](metrics.json) · [问题类型明细](accuracy_by_question_type.csv)", "",
    ])
    with atomic_path(path) as temporary:
        temporary.write_text("\n".join(lines), encoding="utf-8")


def evaluate(root, config, target, heldout_config=None):
    identity, run_path = run_identity(root, config)
    training_data = prepared_path(root, config)
    evaluation_config = heldout_config if heldout_config is not None else config
    if evaluation_config["model"] != config["model"]:
        raise ValueError("The evaluation configuration must use the training run's model settings.")
    prepared = prepared_path(root, evaluation_config)
    split_ids = read_json(prepared / "image_ids.json")
    if prepared != training_data:
        for name in ("train.jsonl", "dev.jsonl", "vocabulary.json"):
            if sha256_file(prepared / name) != sha256_file(training_data / name):
                raise ValueError(f"Alternate evaluation changed the training artefact {name}.")
        primary_ids = read_json(training_data / "image_ids.json")
        if set(split_ids["heldout"]) & set(primary_ids["train"] + primary_ids["dev"] + primary_ids["heldout"]):
            raise ValueError("The alternate held-out images must be disjoint from the original splits.")
        settings = evaluation_config["data"]
        seed = settings["heldout_split_seed"]
        offset = settings.get("heldout_offset", 0)
        target = target / f"val2014_{seed}_{offset}_{len(split_ids['heldout'])}"
    output = target / identity
    vocabulary = read_json(prepared / "vocabulary.json")
    stats = read_json(prepared / "stats.json")
    rows = read_rows(prepared / "heldout.jsonl")
    pairs = read_json(prepared / "heldout_pairs.json")
    indices = {row["question_id"]: i for i, row in enumerate(rows)}
    pair_indices = [(indices[left], indices[right]) for left, right in pairs]
    histories = {name: read_json(run_path / name / "history.json") for name in VARIANTS}
    if any(len(history) != config["train"]["epochs"] for history in histories.values()):
        raise RuntimeError("All training runs must finish before evaluating the held-out split.")
    checkpoints = {name: load_checkpoint(run_path / name / "best.pt") for name in VARIANTS}
    metadata = {name: read_json(run_path / name / "run.json") for name in VARIANTS}
    if len({item["head_initialization_sha256"] for item in metadata.values()}) != 1:
        raise ValueError("The runs did not start from identical classification head weights.")
    for name, history in histories.items():
        best = max(history, key=lambda row: row["dev_vqa_accuracy"])
        checkpoint = checkpoints[name]
        if checkpoint["run_id"] != identity or checkpoint["variant"] != name or checkpoint["epoch"] != best["epoch"]:
            raise ValueError(f"Best-checkpoint metadata mismatch for {name}.")
    log(f"Evaluating {identity}: {len(rows):,} questions and {len(pairs)} complementary pairs")
    output.mkdir(parents=True, exist_ok=True)
    device = device_for_run()
    clip = load_clip(root, config)
    processor = load_processor(root, config)
    sample = rows[0]
    image = read_image(image_path(root, "val2014", sample["image_id"]))
    diagnostic_indices = {
        prefix: [i for i, row in enumerate(rows) if row["question_type"].startswith(prefix)]
        for prefix in ("what color", "how many")
    }
    metrics, predictions, all_scores, latency = {}, {}, {}, {}
    efficiency = []
    batch = config["train"]["batch_size"]
    for name, checkpoint in checkpoints.items():
        online = OnlineModel(clip, processor, config, checkpoint, device, vocabulary)
        data = BatchData(root, evaluation_config, "heldout", name, device)
        classes, confidence, scores = predict_batches(data, online.head, online.text if name == "C" else None, batch, True)
        all_scores[name] = scores
        del data
        predictions[name] = predictions_rows(rows, vocabulary, classes, scores, confidence)
        write_csv(output / f"predictions_{name}.csv", predictions[name])
        metrics[name] = {
            "description": VARIANTS[name],
            "questions": len(rows),
            "best_epoch": checkpoint["epoch"],
            "best_dev_accuracy": checkpoint["dev_vqa_accuracy"],
            "vqa_accuracy": vqa_accuracy(scores),
            "by_answer_type": stratified(rows, scores, "answer_type"),
            "by_question_type": stratified(rows, scores, "question_type"),
            "question_prefix_diagnostics": {
                prefix: {"questions": len(items), "vqa_accuracy": vqa_accuracy(scores[items])}
                for prefix, items in diagnostic_indices.items()
            },
            "both_correct_pairs": sum(int(scores[left] == scores[right] == 10) for left, right in pair_indices),
        }
        metrics[name]["both_correct_pair_rate"] = metrics[name]["both_correct_pairs"] / len(pairs)
        latency[name] = online.latency(image, sample["question"])
        deployment = parameter_count(online.text) + parameter_count(online.head)
        if online.vision is not None:
            deployment += parameter_count(online.vision)
            online.vision.cpu()
        online.text.cpu()
        efficiency.append({
            "variant": name,
            "deployment_parameters": deployment,
            "trainable_parameters": checkpoint["trainable_parameters"],
            "macs_per_sample": macs_for(config, clip, online.vision is not None),
            "latency_p50_ms": median(latency[name]),
            "train_peak_allocated_mib": max(row["peak_allocated_mib"] for row in histories[name]),
            "train_peak_reserved_mib": max(row["peak_reserved_mib"] for row in histories[name]),
            "training_seconds": sum(row["train_seconds"] for row in histories[name]),
        })
        log(f"{name}: held-out {metrics[name]['vqa_accuracy']:.3f}%, both correct "
            f"{metrics[name]['both_correct_pairs']}/{len(pairs)}, latency {efficiency[-1]['latency_p50_ms']:.2f} ms")
        del online
        torch.cuda.empty_cache()

    fixed = vqa_accuracy([max((pair[1] for pair in row["scores"]), default=0) for row in rows])
    any_answer = vqa_accuracy([row["oracle_any"] for row in rows])
    result = {
        "run_id": identity,
        "split": "held-out subset of VQA v2 official val2014",
        "heldout_selection": {
            "seed": stats["data"]["heldout_split_seed"],
            "offset": stats["data"].get("heldout_offset", 0),
            "images": len(split_ids["heldout"]),
        },
        "questions": len(rows),
        "pairs": len(pairs),
        "variants": metrics,
        "comparisons": {
            "B_minus_A": paired_bootstrap([row["image_id"] for row in rows], all_scores["A"], all_scores["B"]),
            "C_minus_B": paired_bootstrap([row["image_id"] for row in rows], all_scores["B"], all_scores["C"]),
        },
        "oracle": {"fixed_vocab_accuracy": fixed, "all_references_accuracy": any_answer, "vocab_cost_pp": any_answer - fixed},
        "efficiency": efficiency,
        "latency_input": {
            "image_id": sample["image_id"], "question_id": sample["question_id"],
            "question": sample["question"], "batch_size": 1, "warmup": 20, "repeats": 100,
        },
    }
    write_json(output / "metrics.json", result)
    write_json(output / "latency_samples_ms.json", latency)
    write_json(output / "preflight.json", read_json(training_data / "preflight.json"))
    write_json(output / "dataset_stats.json", stats)
    write_json(output / "split_image_ids.json", split_ids)
    write_json(output / "answer_vocabulary.json", vocabulary)
    write_json(output / "heldout_pairs.json", pairs)
    write_json(output / "run_details.json", metadata)
    truncation = {}
    for split in ("train", "dev", "heldout"):
        source_config = evaluation_config if split == "heldout" else config
        with np.load(features_path(root, source_config) / f"{split}_text.npz") as cached:
            truncation[split] = int(cached["truncated"])
    write_json(output / "token_truncation.json", truncation)
    write_csv(output / "accuracy_overall.csv", [{
        "variant": name, "best_epoch": item["best_epoch"], "dev_accuracy_percent": item["best_dev_accuracy"],
        "heldout_accuracy_percent": item["vqa_accuracy"], "questions": item["questions"],
        "yes_no_accuracy_percent": item["by_answer_type"]["yes/no"]["vqa_accuracy"],
        "number_accuracy_percent": item["by_answer_type"]["number"]["vqa_accuracy"],
        "other_accuracy_percent": item["by_answer_type"]["other"]["vqa_accuracy"],
        "both_correct_pairs": item["both_correct_pairs"],
        "total_pairs": len(pairs),
    } for name, item in metrics.items()])
    write_csv(output / "accuracy_by_question_type.csv", [
        {"variant": name, "question_type": category, **values}
        for name, item in metrics.items() for category, values in item["by_question_type"].items()
    ])
    write_csv(output / "efficiency.csv", efficiency)
    write_csv(output / "training_history.csv", [
        {"variant": name, **entry} for name, history in histories.items() for entry in history
    ])
    cases = select_cases(rows, pair_indices, predictions, all_scores)
    write_json(output / "heldout_examples.json", cases)
    training_figure(output / "training_curves.png", histories)
    answer_type_figure(output / "accuracy_by_answer_type.png", metrics)
    case_figure(output / "heldout_examples.png", root, cases)
    export_summary(output / "summary.md", result, efficiency, stats, config)
    log(f"Exported predictions, tables and figures to {output}")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--output", type=Path, default=PROJECT / "results")
    cli.add_argument("--heldout-config", type=Path, metavar="CONFIG",
                     help="Score the selected checkpoints on a separate, disjoint held-out split")
    args = cli.parse_args()
    heldout = read_json(args.heldout_config) if args.heldout_config is not None else None
    evaluate(args.data_root, read_json(args.config), args.output, heldout)
