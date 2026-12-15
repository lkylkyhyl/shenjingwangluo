"""Official VQA v2 answer normalization, ten-annotator leave-one-out scoring, and diagnostics."""

from collections import Counter, defaultdict
from functools import lru_cache
import re

import numpy as np

# Official VQA v2 ten-annotator leave-one-out score in tenths:
# avg over leaving 1 annotator out of min(matches_in_other_9 / 3, 1.0)
# matches in 10: 0 -> 0.0, 1 -> 0.3, 2 -> 0.6, 3 -> 0.9, >=4 -> 1.0
SCORE_TENTHS = (0, 3, 6, 9, 10, 10, 10, 10, 10, 10, 10)

CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "couldn'tve": "couldn't've", "couldnt've": "couldn't've",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't",
    "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't",
    "havent": "haven't", "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've",
    "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's",
    "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm", "Ive": "I've",
    "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've",
    "itll": "it'll", "let's": "let's", "maam": "ma'am", "mightnt": "mightn't",
    "mightnt've": "mightn't've", "mightn'tve": "mightn't've", "mightve": "might've",
    "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't", "notve": "not've",
    "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't",
    "shed've": "she'd've", "she'dve": "she'd've", "she's": "she's",
    "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll", "somebodys": "somebody's", "someoned": "someone'd",
    "someoned've": "someone'd've", "someone'dve": "someone'd've",
    "someonell": "someone'll", "someones": "someone's", "somethingd": "something'd",
    "somethingd've": "something'd've", "something'dve": "something'd've",
    "somethingll": "something'll", "thats": "that's", "thered": "there'd",
    "thered've": "there'd've", "there'dve": "there'd've", "therere": "there're",
    "theres": "there's", "theyd": "they'd", "theyd've": "they'd've",
    "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're",
    "theyve": "they've", "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've",
    "we'dve": "we'd've", "weve": "we've", "werent": "weren't", "whatll": "what'll",
    "whatre": "what're", "whats": "what's", "whatve": "what've", "whens": "when's",
    "whered": "where'd", "wheres": "where's", "whereve": "where've",
    "whod": "who'd", "whod've": "who'd've", "who'dve": "who'd've", "wholl": "who'll",
    "whos": "who's", "whove": "who've", "whyll": "why'll", "whyre": "why're",
    "whys": "why's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", "yall": "y'all",
    "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", "youd": "you'd",
    "youd've": "you'd've", "you'dve": "you'd've", "youll": "you'll",
    "youre": "you're", "youve": "you've",
}

MANUAL_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10",
}

ARTICLES = {"a", "an", "the"}

PUNCT = [
    ";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
    ">", "<", "@", "`", ",", "?", "!",
]

COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")


def strip_answer(ans: str) -> str:
    return str(ans).replace("\n", " ").replace("\t", " ").strip()


@lru_cache(maxsize=200_000)
def normalize_vqa_answer(answer: str) -> str:
    """Official VQA v2 answer normalization matching vqaEval.py."""
    original = strip_answer(answer)
    has_num_comma = bool(COMMA_STRIP.search(original))
    text = original
    for p in PUNCT:
        remove = (p + " " in original) or (" " + p in original) or has_num_comma
        text = text.replace(p, "" if remove else " ")
    text = PERIOD_STRIP.sub("", text, count=32)
    words = text.lower().split()
    out = []
    for w in words:
        w = MANUAL_MAP.get(w, w)
        if w not in ARTICLES:
            out.append(CONTRACTIONS.get(w, w))
    return " ".join(out)


def training_answer_counts(answers) -> Counter:
    counts = Counter(normalize_vqa_answer(a) for a in answers)
    counts.pop("", None)
    return counts


def evaluation_answer_counts(answers) -> Counter:
    """The reference evaluator skips normalization on unanimous stripped answers."""
    raw = [strip_answer(a) for a in answers]
    if len(raw) != 10:
        raise ValueError(f"Expected ten human answers, received {len(raw)}")
    if len(set(raw)) == 1:
        return Counter(raw)
    return Counter(normalize_vqa_answer(a) for a in raw)


def build_vocabulary_from_train(train_answers_series, vocab_size: int) -> list[str]:
    """Build Top-K answer vocabulary from all 10 normalized votes in train split."""
    votes = Counter()
    for ans_list in train_answers_series:
        votes.update(training_answer_counts(ans_list))
    ranked = sorted(votes.keys(), key=lambda a: (-votes[a], a))
    if len(ranked) < vocab_size:
        raise ValueError(f"Only {len(ranked)} distinct answers available, requested {vocab_size}")
    return ranked[:vocab_size]


def prepare_soft_targets(answers_series, vocab: list[str], *, training: bool = True) -> tuple[list[list[tuple[int, int]]], np.ndarray]:
    """
    Returns:
      sparse_tenths: per-question list of (class_idx, score_in_tenths 0..10)
      oracle_any: per-question max possible score (in tenths) over ALL human answers
    """
    ans2idx = {a: i for i, a in enumerate(vocab)}
    sparse_list = []
    oracle_any = np.zeros(len(answers_series), dtype=np.int16)

    for i, ans_list in enumerate(answers_series):
        norm_counts = (training_answer_counts if training else evaluation_answer_counts)(ans_list)
        if norm_counts:
            max_cnt = max(norm_counts.values())
            oracle_any[i] = SCORE_TENTHS[min(max_cnt, 10)]
        norm_counts.pop("", None)
        entries = []
        for ans, cnt in norm_counts.items():
            idx = ans2idx.get(ans)
            if idx is not None:
                entries.append((idx, SCORE_TENTHS[min(cnt, 10)]))
        entries.sort()
        sparse_list.append(entries)
    return sparse_list, oracle_any


def score_prediction_tenths(pred_ans: str, gt_answers) -> int:
    """Official VQA v2 ten-annotator leave-one-out score in tenths (0..10)."""
    raw = [strip_answer(a) for a in gt_answers]
    counts = evaluation_answer_counts(raw)
    prediction = strip_answer(pred_ans) if len(set(raw)) == 1 else normalize_vqa_answer(pred_ans)
    return SCORE_TENTHS[counts[prediction]]


def build_same_question_pairs(records: list[dict]) -> list[tuple[int, int]]:
    """
    Build deterministic same-question different-image opposite-answer pairs on eval set.
    Selects up to one canonical pair per distinct question (maximally distinct consensus answers)
    so no single high-frequency question dominates the pair metric.
    """
    by_q = defaultdict(list)
    for idx, rec in enumerate(records):
        q_norm = rec["question"].strip().lower()
        ref = normalize_vqa_answer(rec["mc_answer"])
        by_q[q_norm].append((idx, int(rec["id_image"]), ref))

    pairs = []
    for q_norm in sorted(by_q.keys()):
        items = by_q[q_norm]
        if len(items) < 2:
            continue
        # Pick the first deterministic pair with distinct image_id and distinct reference answer
        chosen = None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i][1] != items[j][1] and items[i][2] != items[j][2]:
                    chosen = (items[i][0], items[j][0])
                    break
            if chosen is not None:
                break
        if chosen is not None:
            pairs.append(chosen)
    return pairs


def paired_image_bootstrap(image_ids: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, trials: int = 4000) -> dict:
    """
    Paired image-cluster bootstrap (B - A in percentage points).
    scores_a, scores_b are in tenths (0..10), so 10.0 * mean gives percentage (0..100).
    """
    groups, inverse = np.unique(image_ids, return_inverse=True)
    delta = 10.0 * (scores_b.astype(np.float64) - scores_a.astype(np.float64))
    per_img_delta = np.bincount(inverse, weights=delta)
    per_img_count = np.bincount(inverse)

    rng = np.random.default_rng(42)
    dists = []
    for start in range(0, trials, 200):
        batch = min(200, trials - start)
        draws = rng.integers(0, len(groups), size=(batch, len(groups)))
        dists.extend((per_img_delta[draws].sum(axis=1) / per_img_count[draws].sum(axis=1)).tolist())

    lo, hi = np.quantile(dists, (0.025, 0.975))
    return {
        "difference_pp": float(delta.mean()),
        "ci95_low_pp": float(lo),
        "ci95_high_pp": float(hi),
        "trials": trials,
    }


def evaluate_full_metrics(
    pred_indices: np.ndarray,
    vocab: list[str],
    records: list[dict],
    pairs: list[tuple[int, int]],
) -> tuple[dict, np.ndarray]:
    """Compute official VQA v2 Accuracy, per-answer-type, per-question-prefix, Macro-F1, and pair score."""
    from sklearn.metrics import f1_score

    n = len(records)
    vocab_set = set(vocab)
    scores_tenths = np.zeros(n, dtype=np.int16)
    top1_hits = np.zeros(n, dtype=np.float32)

    invocab_scores = []
    invocab_y_true = []
    invocab_y_pred = []

    by_atype = defaultdict(list)
    by_qbucket = defaultdict(list)

    for i, rec in enumerate(records):
        pred_ans = vocab[int(pred_indices[i])]
        gt_ans = rec["answers"]
        mc_norm = normalize_vqa_answer(rec["mc_answer"])
        atype = rec["answer_type"]
        q_low = rec["question"].strip().lower()

        s = score_prediction_tenths(pred_ans, gt_ans)
        scores_tenths[i] = s
        top1_hits[i] = 1.0 if pred_ans == mc_norm else 0.0
        by_atype[atype].append(s)

        if q_low.startswith(("what color", "what colour")):
            qbucket = "what_color"
        elif q_low.startswith("how many"):
            qbucket = "how_many"
        elif atype == "yes/no":
            qbucket = "yes_no"
        elif q_low.startswith(("what is", "what are", "what kind", "what type", "which")):
            qbucket = "object_attr"
        elif q_low.startswith(("where", "who")):
            qbucket = "where_who"
        else:
            qbucket = "other_q"
        by_qbucket[qbucket].append(s)

        if mc_norm in vocab_set:
            invocab_scores.append(s)
            invocab_y_true.append(mc_norm)
            invocab_y_pred.append(pred_ans)

    macro_f1 = (
        float(f1_score(invocab_y_true, invocab_y_pred, average="macro", zero_division=0)) * 100.0
        if invocab_y_true
        else 0.0
    )

    both_correct = sum(1 for l, r in pairs if scores_tenths[l] == 10 and scores_tenths[r] == 10)
    both_diff_pred_correct = sum(
        1
        for l, r in pairs
        if scores_tenths[l] == 10
        and scores_tenths[r] == 10
        and pred_indices[l] != pred_indices[r]
    )

    metrics = {
        "questions": n,
        "vqa_accuracy": float(scores_tenths.mean()) * 10.0,
        "top1_accuracy": float(top1_hits.mean()) * 100.0,
        "invocab_vqa_accuracy": float(np.mean(invocab_scores)) * 10.0 if invocab_scores else 0.0,
        "invocab_macro_f1": macro_f1,
        "invocab_questions": len(invocab_scores),
        "by_answer_type": {
            k: {"questions": len(v), "vqa_accuracy": float(np.mean(v)) * 10.0}
            for k, v in sorted(by_atype.items())
        },
        "by_question_bucket": {
            k: {"questions": len(v), "vqa_accuracy": float(np.mean(v)) * 10.0}
            for k, v in sorted(by_qbucket.items())
        },
        "pairs_total": len(pairs),
        "pairs_both_correct": both_correct,
        "pairs_both_correct_pct": (100.0 * both_correct / len(pairs)) if pairs else 0.0,
        "pairs_both_correct_diff_pred": both_diff_pred_correct,
    }
    return metrics, scores_tenths
