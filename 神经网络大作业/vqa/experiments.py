"""Fixed inputs, checkpoint identity, and batched scoring for all three runs."""

import numpy as np
import torch

from .files import atomic_path, features_path, fingerprint, prepared_path, read_rows, sha256_file
from .model import autocast


VARIANTS = {
    "A": "Question only",
    "B": "Frozen image + question",
    "C": "Image + question, last text block tuned",
}


def run_identity(root, config):
    prepared = prepared_path(root, config)
    names = ("train.jsonl", "dev.jsonl", "heldout.jsonl", "vocabulary.json", "heldout_pairs.json", "stats.json")
    identity = fingerprint({
        "config": config,
        "dataset": {name: sha256_file(prepared / name) for name in names},
    })[:16]
    return identity, root / "runs" / identity


def save_checkpoint(path, data):
    with atomic_path(path) as temporary:
        torch.save(data, temporary)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class BatchData:
    def __init__(self, root, config, split, variant, device):
        self.device = device
        all_rows = read_rows(prepared_path(root, config) / f"{split}.jsonl")
        cache = features_path(root, config)
        positions = np.array([i for i, row in enumerate(all_rows) if split != "train" or row["labels"]], dtype=np.int64)
        self.rows = [all_rows[i] for i in positions]
        self.question_ids = np.array([row["question_id"] for row in self.rows], dtype=np.int64)
        self.image_ids = np.array([row["image_id"] for row in self.rows], dtype=np.int64)
        self.questions, self.token_ids, self.attention_mask = None, None, None
        with np.load(cache / f"{split}_text.npz") as text:
            if not np.array_equal(text["ids"][positions], self.question_ids):
                raise ValueError(f"Question order changed after the {split} text cache was built.")
            if variant == "C":
                self.token_ids = torch.as_tensor(text["input_ids"][positions], device=device, dtype=torch.long)
                self.attention_mask = torch.as_tensor(text["attention_mask"][positions], device=device)
            else:
                self.questions = torch.as_tensor(text["features"][positions], device=device)

        self.images = None
        if variant != "A":
            with np.load(cache / f"{split}_images.npz") as image:
                image_index = {image_id: i for i, image_id in enumerate(image["ids"].tolist())}
                lookup = [image_index[image_id] for image_id in self.image_ids.tolist()]
                self.images = torch.as_tensor(image["features"][lookup], device=device)
        label_kind = "labels" if split == "train" else "scores"
        columns = config["data"]["vocab_size"]
        sparse_scores = np.zeros((len(self.rows), columns), dtype=np.uint8)
        for row_index, row in enumerate(self.rows):
            for label_index, tenths in row[label_kind]:
                sparse_scores[row_index, label_index] = tenths
        self.targets = torch.as_tensor(sparse_scores, device=device)

    def __len__(self):
        return len(self.rows)

    def logits(self, indices, head, text):
        if self.questions is None:
            questions = text(self.token_ids[indices], self.attention_mask[indices]).half().float()
        else:
            questions = self.questions[indices].float()
        images = self.images[indices].float() if self.images is not None else None
        return head(questions, images)


@torch.inference_mode()
def predict_batches(data, head, text, batch_size, confidence=False):
    head.eval()
    if text is not None:
        text.eval()
    all_indices = torch.arange(len(data), device=data.device)
    predictions, probabilities = [], []
    with autocast():
        for indices in all_indices.split(batch_size):
            values, classes = data.logits(indices, head, text).max(dim=1)
            predictions.append(classes)
            if confidence:
                probabilities.append(values.float().sigmoid())
    classes = torch.cat(predictions)
    scores = data.targets[all_indices, classes]
    if confidence:
        return classes.cpu().numpy(), torch.cat(probabilities).cpu().numpy(), scores.cpu().numpy()
    return 10.0 * int(scores.sum()) / len(data)
