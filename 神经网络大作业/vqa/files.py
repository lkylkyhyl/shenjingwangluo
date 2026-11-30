"""Paths and portable artifact I/O shared by the experiment commands."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("D:/vqa_data") if os.name == "nt" and Path("D:/").is_dir() else PROJECT / "data"
SPLIT_SOURCES = {"train": "train2014", "dev": "train2014", "heldout": "val2014"}


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--data-root", type=Path, default=Path(os.getenv("VQA_DATA_DIR", DEFAULT_ROOT)))
    cli.add_argument("--config", type=Path, default=PROJECT / "experiment.json")
    return cli


@contextmanager
def atomic_path(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write_rows(path, rows):
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def fingerprint(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepared_path(root, config):
    return root / "prepared" / fingerprint(config["data"])[:12]


def features_path(root, config):
    return prepared_path(root, config) / ("features-" + fingerprint(config["model"])[:12])


def image_path(root, source, image_id):
    return root / "images" / source / f"COCO_{source}_{image_id:012d}.jpg"


def model_path(root, config):
    return root / "models" / config["model"]["name"].split("/")[-1]


def log(message):
    print(message, flush=True)
