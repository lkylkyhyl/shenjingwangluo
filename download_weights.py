"""Verify the eight VQA checkpoints and fetch any missing Git LFS files."""
import argparse
import json
import time
from urllib.request import urlopen

from download_backbones import digest
from full_config import ASSETS_DIR, PROJECT_DIR

RELEASE = json.loads((ASSETS_DIR / "checkpoints.json").read_text(encoding="utf-8"))
BASE_URL = "https://media.githubusercontent.com/media/lkylkyhyl/shenjingwangluo/"


def ensure_file(name, expected, check_only):
    path = PROJECT_DIR / name
    size = expected["bytes"]
    if path.is_file():
        if path.stat().st_size == size and digest(path) == expected["sha256"]:
            print(f"OK  {name}", flush=True)
            return
        with path.open("rb") as fp:
            pointer = fp.read(160)
        if not pointer.splitlines() or pointer.splitlines()[0] != b"version https://git-lfs.github.com/spec/v1":
            raise ValueError(f"Existing checkpoint differs from the release. Keeping {path}.")
    if check_only:
        raise FileNotFoundError(f"Missing checkpoint {path}. Run python download_weights.py")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.partial")
    url = BASE_URL + RELEASE["commit"] + "/" + name
    for attempt in range(4):
        try:
            with urlopen(url, timeout=90) as src, temp.open("wb") as dst:
                while block := src.read(1 << 20):
                    dst.write(block)
                    if dst.tell() > size:
                        raise IOError(f"Oversized response for {name}")
            if temp.stat().st_size != size or digest(temp) != expected["sha256"]:
                raise IOError(f"Wrong size or SHA-256 for {name}")
            temp.replace(path)
            print(f"Downloaded and verified {name}", flush=True)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify local files without downloading.")
    args = parser.parse_args()
    for name, info in RELEASE["weights"].items():
        ensure_file(name, info, args.check_only)
