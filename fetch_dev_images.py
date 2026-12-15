"""Download or resume COCO images listed by p1_data.py --metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import time
from urllib.request import urlopen

from PIL import Image

from full_config import FULL_DATA_DIR


def fetch(split, ids, workers):
    part = "val2014" if split == "test" else "train2014"
    root = FULL_DATA_DIR / "images" / part
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def download(i):
        name = f"COCO_{part}_{i:012d}.jpg"
        dest = root / name
        if dest.is_file():
            return
        for attempt in range(8):
            try:
                host = ("s3.amazonaws.com" if attempt % 2 == 0 else "s3.us-east-1.amazonaws.com")
                with urlopen(f"https://{host}/images.cocodataset.org/{part}/{name}", timeout=25) as r:
                    raw = r.read()
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(dest)
                return
            except OSError:
                if attempt == 7:
                    raise
                time.sleep(min(20, 2 ** attempt))

    failures = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(download, i): i for i in ids}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except OSError as exc:
                failures.append(futures[future])
                print(f"Failed {futures[future]}: {exc}", flush=True)
            if done % 250 == 0:
                print(f"{split} {done}/{len(ids)} checked, {len(failures)} failures, {time.monotonic()-started:.0f}s", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} missing images. Rerun to resume.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["dev"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    manifest = FULL_DATA_DIR / "p1_l336_v1" / "split_image_ids.json"
    groups = json.loads(manifest.read_text(encoding="utf-8"))
    for split in args.splits:
        fetch(split, groups[split], args.workers)
