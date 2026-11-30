"""CLIP encoders, the common VQA classification head and online inference."""

from contextlib import nullcontext
import copy
import os
from time import perf_counter

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import CLIPModel, CLIPProcessor

from .files import model_path


def download_model(root, config):
    from huggingface_hub import snapshot_download

    settings = config["model"]
    os.environ.setdefault("HF_HOME", str(root / "hf"))
    return snapshot_download(
        repo_id=settings["name"], revision=settings["revision"],
        allow_patterns=["pytorch_model.bin", "*.json", "merges.txt"],
        local_dir=model_path(root, config), cache_dir=root / "hf" / "hub",
    )


def device_for_run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the configured experiments. See the README for the tested PyTorch build.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def runtime_details(device):
    return {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "transformers": transformers.__version__,
        "precision": "FP16 autocast, FP32 master weights",
    }


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def load_processor(root, config):
    return CLIPProcessor.from_pretrained(model_path(root, config), local_files_only=True, use_fast=False)


def load_clip(root, config):
    return CLIPModel.from_pretrained(
        model_path(root, config), local_files_only=True, use_safetensors=False, weights_only=True,
    ).eval().requires_grad_(False)


class TextTower(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.encoder = clip.text_model
        self.projection = clip.text_projection

    @property
    def last_block(self):
        return self.encoder.encoder.layers[-1]

    def forward(self, input_ids, attention_mask):
        pooled = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).pooler_output
        return F.normalize(self.projection(pooled).float(), dim=-1)


class VisionTower(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.encoder = clip.vision_model
        self.projection = clip.visual_projection

    def forward(self, pixels):
        pooled = self.encoder(pixel_values=pixels, return_dict=True).pooler_output
        return F.normalize(self.projection(pooled).float(), dim=-1)


class FusionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        settings = config["model"]
        width = settings["hidden_dim"]
        self.network = nn.Sequential(
            nn.Linear(3 * settings["feature_dim"], width),
            nn.ReLU(),
            nn.Dropout(settings["dropout"]),
            nn.Linear(width, config["data"]["vocab_size"]),
        )

    def forward(self, question, image=None):
        if image is None:
            zeros = torch.zeros_like(question)
            features = (zeros, question, zeros)
        else:
            features = (image, question, image * question)
        return self.network(torch.cat(features, dim=-1))


def new_head(config, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["train"]["seed"])
        return FusionHead(config).to(device)


def token_inputs(processor, questions, config, tensors="pt"):
    return processor.tokenizer(
        questions, padding="max_length", truncation=True, max_length=config["model"]["token_length"],
        return_attention_mask=True, return_tensors=tensors,
    )


def read_image(path):
    with Image.open(path) as opened:
        return opened.convert("RGB")


def pixels_for(processor, images, device):
    return processor.image_processor(images=images, return_tensors="pt")["pixel_values"].to(device)


def parameter_count(module, trainable=False):
    return sum(parameter.numel() for parameter in module.parameters() if not trainable or parameter.requires_grad)


def peak_memory(device):
    torch.cuda.synchronize(device)
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
        "free_mib_after_run": torch.cuda.mem_get_info(device)[0] / 1024**2,
    }


class OnlineModel:
    """The raw-image/raw-question path used by the demo and latency measurements."""
    def __init__(self, clip, processor, config, checkpoint, device, vocabulary):
        self.processor = processor
        self.config = config
        self.device = device
        self.vocabulary = vocabulary
        self.head = new_head(config, device).eval()
        self.head.load_state_dict(checkpoint["head"])
        self.text = TextTower(clip).eval()
        self.vision = None
        if checkpoint["variant"] != "A":
            self.vision = VisionTower(clip).eval()
        if checkpoint["variant"] == "C":
            self.text = copy.deepcopy(self.text)
            self.text.last_block.load_state_dict(checkpoint["last_block"])
        self.text.to(device)
        if self.vision is not None:
            self.vision.to(device)

    @torch.inference_mode()
    def predict(self, question, image=None, top_k=1):
        tokens = token_inputs(self.processor, [question], self.config).to(self.device)
        pixels = pixels_for(self.processor, [image], self.device) if self.vision is not None else None
        with autocast():
            text = self.text(tokens["input_ids"], tokens["attention_mask"]).half()
            visual = self.vision(pixels).half() if self.vision is not None else None
            head_text = text.float()
            head_image = visual.float() if visual is not None else None
            values, indices = self.head(head_text, head_image)[0].float().topk(top_k)
            scores = values.sigmoid().cpu().tolist()
        return [
            {"answer": self.vocabulary[index], "confidence": score}
            for index, score in zip(indices.cpu().tolist(), scores)
        ]

    def latency(self, image, question, warmup=20, repeats=100):
        timings = []
        for step in range(warmup + repeats):
            torch.cuda.synchronize(self.device)
            start = perf_counter()
            self.predict(question, image)
            torch.cuda.synchronize(self.device)
            if step >= warmup:
                timings.append((perf_counter() - start) * 1000)
        return timings
