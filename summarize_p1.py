"""Recheck the saved P1 predictions on CPU. No images, checkpoints or GPU are loaded."""
import argparse
from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from full_config import ASSETS_DIR, FULL_DOWNLOADS_DIR, P1_RESULTS_DIR
from vqa_io import iter_zip_array, read_zip_single_json
from vqa_scoring import normalize_vqa_answer, paired_image_bootstrap, strip_answer

ROOT = P1_RESULTS_DIR
BASE = "E_L336"
FUSION = (BASE, "D_L336", "blend")
ABLATION = (BASE, "E_L336_no_drop", "E_L336_no_ground")
GROUPS = ("overall", "yes/no", "number", "other", "how_many", "what_color", "pairs_both_full_pct")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, description):
    if not condition:
        raise ValueError(description)


def check_runs(manifest, stats):
    folder = ROOT / "pilot/ablation"
    init = set()
    for model in ABLATION:
        meta = read(folder / f"{model}_run_meta.json")
        hist = read(folder / f"{model}_history.json")
        require(meta["manifest"] == manifest and meta["variant"] == model, f"Wrong split or model: {model}")
        require([x["epoch"] for x in hist] == list(range(1, meta["config"]["epochs"] + 1)), model)
        init.update(x["initial_model_sha256"] for x in hist)
        best = max(hist, key=lambda x: x["dev_vqa_accuracy"])
        require(best["epoch"] == stats["models"][model]["epoch"], f"Non-dev checkpoint: {model}")
    require(len(init) == 1, "Different ablation initializations")
    return init.pop()


def check_frame(key, models, vocab, rows):
    folder = ROOT / key
    info = read(folder / "comparison.json")
    summary = info["val2014"]
    path = folder / "predictions.csv.gz"
    frame = pd.read_csv(path, index_col="question_id", keep_default_na=False,
                        dtype={m + "_answer": str for m in models})
    n, images = (214354, 40504) if key.startswith("val2014") else (32016, 6000)
    require(len(frame) == n and frame.image_id.nunique() == images, f"{key}: split size")
    require(frame.index.is_unique and frame.index.is_monotonic_increasing, f"{key}: question IDs")
    require(frame.answer_type.isin(GROUPS[1:4]).all(), f"{key}: answer types")
    for model in models:
        scores = frame[model + "_tenths"]
        require(scores.isin([0, 3, 6, 9, 10]).all(), f"{key}/{model}: invalid score")
        require(frame[model + "_answer"].isin(vocab).all(), f"{key}/{model}: out-of-vocabulary output")
        for group in GROUPS[:4]:
            s = scores if group == "overall" else scores[frame.answer_type == group]
            require(len(s) == summary[group]["n"], f"{key}/{group}: wrong denominator")
            np.testing.assert_allclose(10 * s.mean(), summary[group][model], rtol=0, atol=1e-9)
        ci = {}
        if model != BASE:
            ci = summary["delta_vs_E_pp"][model]
            repeat = paired_image_bootstrap(frame.image_id.to_numpy(), frame[BASE + "_tenths"].to_numpy(),
                                            scores.to_numpy(), trials=ci["trials"])
            for field in repeat:
                np.testing.assert_allclose(repeat[field], ci[field], rtol=0, atol=1e-9)
        rows.append(dict(cohort=key, model=model, questions=n, images=images,
                         **{k: summary[k][model] for k in GROUPS}, pairs=summary["pairs_both_full_pct"]["n"],
                         **ci))
    print(f"{key}  {n:,} questions  {images:,} images  OK", flush=True)
    return frame, info, sha256(path.read_bytes()).hexdigest()


def check_annotations(full, ablation, summaries, vocab):
    """Independently average the ten leave-one-out scores, without the compact lookup table."""
    predictions = {qid: (im, kind, list(zip(values[::2], values[1::2])))
                   for qid, im, kind, *values in full.itertuples(name=None)}
    for qid, im, kind, *values in ablation.itertuples(name=None):
        predictions[qid][2].extend(zip(values[::2], values[1::2]))
    counts = Counter()
    for ann in iter_zip_array(FULL_DOWNLOADS_DIR / "v2_Annotations_Val_mscoco.zip", "annotations"):
        qid = ann["question_id"]
        image_id, kind, saved = predictions.pop(qid)
        require(ann["image_id"] == image_id and kind == ann["answer_type"], f"Annotation mismatch: {qid}")
        answers = [strip_answer(item["answer"]) for item in ann["answers"]]
        require(len(answers) == 10, f"Missing votes: {qid}")
        clean = normalize_vqa_answer if len(set(answers)) > 1 else strip_answer
        votes = [clean(a) for a in answers]
        if vocab.isdisjoint(votes):
            counts["all_votes_oov"] += 1
        for answer, score in saved:
            pred = clean(answer)
            matches = votes.count(pred)
            units = sum(min(3, matches - (v == pred)) for v in votes)
            require(units == 3 * score, f"Score mismatch: {qid}, {answer}")
            counts["checked_model_answers"] += 1
    require(not predictions, "Incomplete annotation coverage")
    questions = {q["question_id"]: (q["image_id"], q["question"].strip().lower())
                 for q in iter_zip_array(FULL_DOWNLOADS_DIR / "v2_Questions_Val_mscoco.zip", "questions")}
    require(set(questions) == set(full.index), "Official question IDs differ")
    require(all(questions[qid][0] == im for qid, im in full.image_id.items()), "Question/image mismatch")
    raw_pairs = read_zip_single_json(FULL_DOWNLOADS_DIR / "v2_Complementary_Pairs_Val_mscoco.zip")
    for frame, models, metrics in summaries:
        pos = {qid: i for i, qid in enumerate(frame.index)}
        pairs = np.array(sorted({tuple(sorted((pos[a], pos[b]))) for a, b in raw_pairs
                                 if a != b and a in pos and b in pos}))
        require(len(pairs) == metrics["pairs_both_full_pct"]["n"], "Complementary pairs differ")
        for model in models:
            scores = frame[model + "_tenths"].to_numpy()
            pair_pct = (scores[pairs] == 10).all(axis=1).mean() * 100
            np.testing.assert_allclose(pair_pct, metrics["pairs_both_full_pct"][model], rtol=0, atol=1e-9)
            for key, prefix in (("how_many", "how many"), ("what_color", ("what color", "what colour"))):
                mask = np.array([questions[qid][1].startswith(prefix) for qid in frame.index])
                require(mask.sum() == metrics[key]["n"], f"Question count mismatch: {key}")
                np.testing.assert_allclose(10 * scores[mask].mean(), metrics[key][model], rtol=0, atol=1e-9)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", action="store_true", help="Also verify votes, question types and pairs from VQA metadata.")
    args = parser.parse_args()
    manifest = read(ROOT / "pilot/manifest.json")
    vocab = read(ASSETS_DIR / "vocab_3000.json")
    require(sha256("\n".join(vocab).encode()).hexdigest() == manifest["vocab_sha256"], "Vocabulary mismatch")
    rows, digests = [], {}
    full, f, digests["val2014/blend"] = check_frame("val2014/blend", FUSION, vocab, rows)
    pilot, p, digests["pilot/blend"] = check_frame("pilot/blend", FUSION, vocab, rows)
    abl, a, digests["pilot/ablation"] = check_frame("pilot/ablation", ABLATION, vocab, rows)
    pd.testing.assert_frame_equal(full.loc[pilot.index], pilot)
    pd.testing.assert_frame_equal(pilot[["image_id", "answer_type"]], abl[["image_id", "answer_type"]])
    rest = full.drop(pilot.index)
    require(set(rest.image_id).isdisjoint(pilot.image_id), "Pilot and remaining images overlap")
    require(len(rest) == f["new_questions"] and len(pilot) == f["reused_pilot_questions"], "Wrong split counts")
    for model in FUSION:
        np.testing.assert_allclose(10 * rest[model + "_tenths"].mean(), f["remaining_questions"][model])
    dev = read(ROOT / "pilot/blend/dev.json")
    require(dev == f["selection"] and all(p[k] == val for k, val in dev.items()), "Dev selection changed")
    grid = dev["dev_by_E_weight"]
    require(float(max(grid, key=grid.get)) == dev["selected_E_weight"], "Selected weight is not dev-optimal")
    changed = full.E_L336_answer != full.blend_answer
    diff = full.blend_tenths - full.E_L336_tenths
    require((diff[~changed] == 0).all(), "Same answer received different credit")
    audit = dict(predictions_sha256=digests, initial_model_sha256=check_runs(manifest, a),
                 changed_answers=int(changed.sum()), improved=int((diff > 0).sum()),
                 regressed=int((diff < 0).sum()), changed_equal_score=int((changed & (diff == 0)).sum()))
    if args.annotations:
        summaries = [(full, FUSION, f["val2014"]), (pilot, FUSION, p["val2014"]), (abl, ABLATION, a["val2014"])]
        audit["annotations"] = check_annotations(full, abl, summaries, set(vocab))
    print(json.dumps(audit, indent=2))
    pd.DataFrame(rows).to_csv(ROOT / "comparison.csv", index=False, float_format="%.6f", encoding="utf-8-sig")
    if args.annotations:
        (ROOT / "consistency.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
