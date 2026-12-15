"""Fetch the exact OpenCLIP backbones for the full VQA runs. No Hugging Face login needed."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
from urllib.request import Request, urlopen

MODELS = {
    "l336": (
        "vit_large_patch14_clip_336.openai", "81e38efc4637de5023b10e75a7f9bd1c6fa6b010",
        1711828444, "fbc415c3d0d7b79faed8f5ccfb740c32b7c4f5ffe7283b851f89c6231c01a8e0",
    ),
    "b32": (
        "vit_base_patch32_clip_224.openai", "a6f597a30f7b82c51704746581f9a4e41421e878",
        605143284, "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31",
    ),
}
MODEL_DIR = Path(__file__).resolve().parent / "backbones"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(key, workers):
    name, rev, size, sha = MODELS[key]
    url = f"https://huggingface.co/timm/{name}/resolve/{rev}/open_clip_model.safetensors"
    target = MODEL_DIR / f"{key}.safetensors"
    if target.is_file():
        if digest(target) == sha:
            print(f"{key} ready", flush=True)
            return
        raise ValueError(f"Existing {target} has an unexpected digest. Check it before replacing it.")
    parts = MODEL_DIR / f"{key}.{rev[:10]}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    block = 8 << 20
    starts = range(0, size, block)

    def fetch(start):
        end = min(size, start + block) - 1
        chunk = parts / str(start)
        if chunk.is_file() and chunk.stat().st_size == end - start + 1:
            return
        for attempt in range(5):
            try:
                req = Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urlopen(req, timeout=75) as resp:
                    if resp.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise IOError(f"Unexpected range for chunk {start}")
                    raw = resp.read()
                if len(raw) != end - start + 1:
                    raise IOError("Partial response")
                chunk.write_bytes(raw)
                return
            except OSError as exc:
                if attempt == 4:
                    raise
                print(f"{key} {start} retry {attempt+1} ({type(exc).__name__})", flush=True)
                time.sleep(2 ** attempt)

    then = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        pending = [pool.submit(fetch, i) for i in starts]
        for done, future in enumerate(as_completed(pending), 1):
            future.result()
            if done == 1 or done % 12 == 0:
                print(f"{key} {done}/{len(starts)} chunks, {time.monotonic()-then:.1f}s", flush=True)
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as f:
        for i in starts:
            f.write((parts / str(i)).read_bytes())
    if digest(tmp) != sha:
        raise ValueError(f"Unexpected SHA-256 for {key}")
    tmp.replace(target)
    for i in starts:
        (parts / str(i)).unlink()
    parts.rmdir()
    print(f"{name} verified, {time.monotonic()-then:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for model in args.models:
        download(model, args.workers)
