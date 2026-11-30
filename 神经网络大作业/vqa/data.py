"""Download the public VQA v2 assets and build fixed image-disjoint splits."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
from threading import local
from time import monotonic
import zipfile

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .files import (
    SPLIT_SOURCES, atomic_path, image_path, log, prepared_path,
    read_json, sha256_file, write_json, write_rows,
)
from .scoring import AnswerNormalizer, OfficialScorer, SCORE_TENTHS


VQA_BUCKET = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/"
COCO_BUCKET = "https://s3.amazonaws.com/images.cocodataset.org"
REFERENCE_NAME = "vqaEval.py"
REFERENCE_URL = "https://raw.githubusercontent.com/GT-Vision-Lab/VQA/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py"
QUESTION_ARCHIVES = {
    "train2014": "v2_Questions_Train_mscoco.zip",
    "val2014": "v2_Questions_Val_mscoco.zip",
}
ANNOTATION_ARCHIVES = {
    "train2014": "v2_Annotations_Train_mscoco.zip",
    "val2014": "v2_Annotations_Val_mscoco.zip",
}
PAIR_ARCHIVE = "v2_Complementary_Pairs_Val_mscoco.zip"
METADATA_URLS = {
    **{name: VQA_BUCKET + name for name in (*QUESTION_ARCHIVES.values(), *ANNOTATION_ARCHIVES.values(), PAIR_ARCHIVE)},
    REFERENCE_NAME: REFERENCE_URL,
}


def http_session():
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "Course-VQA-v2/1.0"
    return session


def download_metadata(root):
    folder = root / "downloads"

    def fetch(item):
        name, url = item
        target = folder / name
        if target.exists() and (name == REFERENCE_NAME or zipfile.is_zipfile(target)):
            log(f"Metadata ready: {name}")
            return
        with http_session() as session, session.get(url, timeout=(15, 90), stream=True) as response:
            response.raise_for_status()
            with atomic_path(target) as temporary:
                with temporary.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        file.write(chunk)
                if name.endswith(".zip") and not zipfile.is_zipfile(temporary):
                    raise ValueError(f"Received an incomplete ZIP: {url}")
        log(f"Downloaded metadata: {name}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, METADATA_URLS.items()))


def json_member(archive):
    return next(name for name in archive.namelist() if name.endswith(".json") and not name.startswith("__MACOSX"))


def read_zip_json(path):
    with zipfile.ZipFile(path) as archive, archive.open(json_member(archive)) as file:
        return json.load(file)


def iter_zip_array(path, key):
    """Parse one top-level JSON array without loading the full annotation tree."""
    key_pattern = re.compile(rf'"{re.escape(key)}"\s*:\s*\[')
    decoder = json.JSONDecoder()
    chunk_size = 256 * 1024
    with zipfile.ZipFile(path) as archive, archive.open(json_member(archive)) as entry:
        with io.TextIOWrapper(entry, encoding="utf-8") as file:
            buffer = file.read(chunk_size)
            match = key_pattern.search(buffer)
            if match is None:
                raise ValueError(f"Could not find the {key} array in {path.name}")
            offset = match.end()
            while True:
                while offset < len(buffer) and buffer[offset] in " \r\n\t,":
                    offset += 1
                if offset < len(buffer) and buffer[offset] == "]":
                    return
                try:
                    record, end = decoder.raw_decode(buffer, offset)
                except json.JSONDecodeError:
                    chunk = file.read(chunk_size)
                    if not chunk:
                        raise
                    buffer = buffer[offset:] + chunk
                    offset = 0
                    continue
                yield record
                offset = end


def select_split_ids(root, config):
    archives = root / "downloads"
    settings = config["data"]
    pools = {}
    for source, seed in (("train2014", settings["train_split_seed"]), ("val2014", settings["heldout_split_seed"])):
        unique_ids = sorted({q["image_id"] for q in iter_zip_array(archives / QUESTION_ARCHIVES[source], "questions")})
        pools[source] = np.random.default_rng(seed).permutation(unique_ids).tolist()
    train_n = settings["train_images"]
    dev_n = settings["dev_images"]
    heldout_n = settings["heldout_images"]
    heldout_offset = settings.get("heldout_offset", 0)
    if heldout_offset < 0:
        raise ValueError("Held-out image offset must be nonnegative.")
    ids = {
        "train": pools["train2014"][:train_n],
        "dev": pools["train2014"][train_n:train_n + dev_n],
        "heldout": pools["val2014"][heldout_offset:heldout_offset + heldout_n],
    }
    if [len(ids[name]) for name in SPLIT_SOURCES] != [train_n, dev_n, heldout_n]:
        raise ValueError("Requested more distinct images than available")
    if len(set(ids["train"] + ids["dev"] + ids["heldout"])) != train_n + dev_n + heldout_n:
        raise ValueError("An image occurs in multiple splits")
    return ids


def prepare(root, config):
    archives = root / "downloads"
    output = prepared_path(root, config)
    ids = select_split_ids(root, config)
    image_split = {image_id: split for split, members in ids.items() for image_id in members}
    normalizer = AnswerNormalizer((archives / REFERENCE_NAME).read_text(encoding="utf-8"))
    rows = {name: {} for name in SPLIT_SOURCES}
    vocabulary_votes = Counter()
    for source in QUESTION_ARCHIVES:
        questions = iter_zip_array(archives / QUESTION_ARCHIVES[source], "questions")
        for question in questions:
            split = image_split.get(question["image_id"])
            if split is not None:
                rows[split][question["question_id"]] = question
        annotations = iter_zip_array(archives / ANNOTATION_ARCHIVES[source], "annotations")
        for annotation in annotations:
            split = image_split.get(annotation["image_id"])
            if split is None:
                continue
            question_id = annotation["question_id"]
            row = rows[split][question_id]
            answers = [item["answer"] for item in annotation["answers"]]
            if row["image_id"] != annotation["image_id"] or "answers" in row or len(answers) != 10:
                raise ValueError(f"Mismatched annotation for question {question_id}")
            row.update(
                answers=answers,
                reference=annotation["multiple_choice_answer"],
                question_type=annotation["question_type"],
                answer_type=annotation["answer_type"],
            )
            if split == "train":
                vocabulary_votes.update(normalizer.training_counts(answers))
        log(f"Joined questions and annotations for {source}")

    ranked = sorted(vocabulary_votes, key=lambda answer: (-vocabulary_votes[answer], answer))
    vocabulary = ranked[:config["data"]["vocab_size"]]
    if len(vocabulary) != config["data"]["vocab_size"]:
        raise ValueError("Too few distinct answers for the configured vocabulary size")
    indices = {answer: index for index, answer in enumerate(vocabulary)}
    scorer = OfficialScorer(normalizer, vocabulary)
    stats = {}
    for split, records in rows.items():
        ordered = sorted(records.values(), key=lambda row: row["question_id"])
        for row in ordered:
            if "answers" not in row:
                raise ValueError(f"Missing annotation for question {row['question_id']}")
            counts = normalizer.training_counts(row["answers"])
            row["labels"] = sorted([indices[answer], SCORE_TENTHS[count]] for answer, count in counts.items() if answer in indices)
            row["scores"], row["oracle_any"] = scorer.prepare_scores(row["answers"])
        stats[split] = {
            "images": len(ids[split]),
            "questions": len(ordered),
            "covered_questions": sum(bool(row["labels"]) for row in ordered),
            "answer_types": dict(sorted(Counter(row["answer_type"] for row in ordered).items())),
        }
        write_rows(output / f"{split}.jsonl", ordered)
        log(f"Prepared {split}: {stats[split]}")

    heldout = set(rows["heldout"])
    pairs = sorted({tuple(sorted((left, right))) for left, right in read_zip_json(archives / PAIR_ARCHIVE)
                    if left in heldout and right in heldout})
    write_json(output / "heldout_pairs.json", pairs)
    write_json(output / "image_ids.json", ids)
    write_json(output / "vocabulary.json", vocabulary)
    write_json(output / "stats.json", {
        "data": config["data"],
        "numpy": np.__version__,
        "splits": stats,
        "heldout_pairs": len(pairs),
        "vocabulary_size": len(vocabulary),
        "official_sources": {name: {"url": url, "sha256": sha256_file(archives / name)} for name, url in METADATA_URLS.items()},
    })
    log(f"Saved manifests with {len(pairs)} held-out complementary pairs in {output}")


def jpeg_ready(path):
    try:
        with path.open("rb") as file:
            return file.read(3) == b"\xff\xd8\xff"
    except FileNotFoundError:
        return False


def download_images(root, config, workers, splits, limit=None):
    manifest = prepared_path(root, config) / "image_ids.json"
    ids = read_json(manifest) if manifest.exists() else select_split_ids(root, config)
    tasks = [(SPLIT_SOURCES[split], image_id) for split in splits for image_id in ids[split]]
    if limit is not None:
        tasks = tasks[:limit]
    pending = [(source, image_id) for source, image_id in tasks if not jpeg_ready(image_path(root, source, image_id))]
    thread = local()

    def fetch(task):
        source, image_id = task
        target = image_path(root, source, image_id)
        url = f"{COCO_BUCKET}/{source}/{target.name}"
        if not hasattr(thread, "session"):
            thread.session = http_session()
        try:
            with thread.session.get(url, timeout=(12, 30)) as response:
                response.raise_for_status()
                image = response.content
                if not image.startswith(b"\xff\xd8\xff"):
                    raise ValueError("response is not JPEG")
            with atomic_path(target) as temporary:
                temporary.write_bytes(image)
            return len(image), None
        except (requests.RequestException, ValueError, OSError) as error:
            return 0, f"{source}/{target.name}: {error}"

    log(f"COCO images: {len(tasks) - len(pending)} present, {len(pending)} to fetch, {workers} workers")
    start = monotonic()
    errors = []
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (nbytes, error) in enumerate(pool.map(fetch, pending), 1):
            total_bytes += nbytes
            if error:
                errors.append(error)
            if i in (16, 50) or i % 250 == 0 or i == len(pending):
                log(f"Images {i:,}/{len(pending):,}, {len(errors)} failed, {total_bytes / 1024**2:.0f} MiB, {monotonic() - start:.0f}s")
    if errors:
        log("\n".join(errors[:8]))
        raise RuntimeError(f"{len(errors)} images failed. Rerun the command to retry those files.")
