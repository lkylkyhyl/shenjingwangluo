"""Resumable multi-connection downloader for official VQA v2 metadata and MS COCO 2014 image zips."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import os
from pathlib import Path
import threading
import time
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from full_config import FULL_DOWNLOADS_DIR

VQA_BASE = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/"
COCO_ZIPS = [
    ("val2014.zip", [
        "https://s3.amazonaws.com/images.cocodataset.org/zips/val2014.zip",
        "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/zips/val2014.zip",
    ]),
    ("train2014.zip", [
        "https://s3.amazonaws.com/images.cocodataset.org/zips/train2014.zip",
        "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/zips/train2014.zip",
    ]),
]

VQA_FILES = [
    "v2_Questions_Train_mscoco.zip",
    "v2_Annotations_Train_mscoco.zip",
    "v2_Questions_Val_mscoco.zip",
    "v2_Annotations_Val_mscoco.zip",
    "v2_Complementary_Pairs_Val_mscoco.zip",
]


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16))
    s.mount("http://", HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16))
    s.headers["User-Agent"] = "VQA-v2-Course-Project/2.0"
    return s


def zip_valid(path: Path, expected_size: int | None = None) -> bool:
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def download_small_file(name: str, url: str, target: Path):
    if zip_valid(target):
        print(f"[Ready] {name} ({target.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    tmp = target.with_suffix(".part")
    with make_session() as s, s.get(url, stream=True, timeout=(20, 120)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)
    assert zip_valid(tmp), f"Corrupt zip downloaded: {name}"
    tmp.replace(target)
    print(f"[Downloaded] {name} ({target.stat().st_size / 1e6:.2f} MB)", flush=True)


def probe_url(urls: list[str]) -> tuple[str, int, bool]:
    for url in urls:
        try:
            with make_session() as s:
                r = s.head(url, allow_redirects=True, timeout=20)
                if r.status_code == 200 and "Content-Length" in r.headers:
                    total = int(r.headers["Content-Length"])
                    ranges = r.headers.get("Accept-Ranges", "").lower() == "bytes"
                    return url, total, ranges
        except Exception as e:
            print(f"[Probe] {url} failed: {e}", flush=True)
    raise RuntimeError(f"All mirror URLs failed: {urls}")


def download_large_resumable(name: str, urls: list[str], target: Path, num_workers: int = 8, part_mb: int = 16):
    url, total_size, supports_range = probe_url(urls)
    if zip_valid(target, expected_size=total_size):
        print(f"[Ready] {name} ({total_size / 1e9:.2f} GB, verified)", flush=True)
        return

    print(f"[Download] {name}: {total_size / 1e9:.2f} GB from {url} (range={supports_range}, workers={num_workers})", flush=True)
    part_path = target.with_suffix(".part")
    state_path = target.with_suffix(".state.json")

    if not supports_range:
        # Fallback single-stream resumable download
        done = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={done}-"} if done > 0 else {}
        t0 = time.perf_counter()
        with make_session() as s, s.get(url, headers=headers, stream=True, timeout=(20, 120)) as r:
            r.raise_for_status()
            mode = "ab" if done > 0 and r.status_code == 206 else "wb"
            if mode == "wb":
                done = 0
            with part_path.open(mode) as f:
                last_log = time.perf_counter()
                for chunk in r.iter_content(4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if time.perf_counter() - last_log >= 10:
                            spd = done / (time.perf_counter() - t0) / 1e6
                            print(f"  [{name}] {done/1e9:.2f}/{total_size/1e9:.2f} GB ({100*done/total_size:.1f}%) | {spd:.1f} MB/s", flush=True)
                            last_log = time.perf_counter()
        assert zip_valid(part_path, total_size), f"Zip invalid: {name}"
        part_path.replace(target)
        return

    part_bytes = part_mb * 1024 * 1024
    num_parts = (total_size + part_bytes - 1) // part_bytes

    if state_path.exists() and part_path.exists() and part_path.stat().st_size == total_size:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        done_parts = set(state.get("done", []))
        if state.get("total_size") != total_size or state.get("part_bytes") != part_bytes:
            done_parts = set()
    else:
        done_parts = set()
        # Pre-allocate file size cleanly
        with part_path.open("wb") as f:
            f.seek(total_size - 1)
            f.write(b"\x00")
        state_path.write_text(json.dumps({"total_size": total_size, "part_bytes": part_bytes, "done": []}), encoding="utf-8")

    pending = [i for i in range(num_parts) if i not in done_parts]
    print(f"  [{name}] {len(done_parts)}/{num_parts} chunks already downloaded, {len(pending)} remaining.", flush=True)

    lock = threading.Lock()
    bytes_written = sum(
        min(part_bytes, total_size - i * part_bytes) for i in done_parts
    )
    session_bytes = 0
    t0 = time.perf_counter()
    last_log = [time.perf_counter()]

    def fetch_part(idx: int):
        nonlocal bytes_written, session_bytes
        start = idx * part_bytes
        end = min(total_size - 1, start + part_bytes - 1)
        expected_len = end - start + 1

        for attempt in range(5):
            try:
                with make_session() as s, s.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(20, 90)) as r:
                    if r.status_code not in (200, 206):
                        raise IOError(f"HTTP {r.status_code}")
                    buf = bytearray()
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            buf.extend(chunk)
                    if len(buf) != expected_len:
                        raise IOError(f"Short read {len(buf)} != {expected_len}")
                with lock:
                    with part_path.open("r+b") as f:
                        f.seek(start)
                        f.write(buf)
                    done_parts.add(idx)
                    bytes_written += expected_len
                    session_bytes += expected_len
                    if len(done_parts) % 10 == 0 or len(done_parts) == num_parts:
                        state_path.write_text(
                            json.dumps({"total_size": total_size, "part_bytes": part_bytes, "done": sorted(done_parts)}),
                            encoding="utf-8",
                        )
                    now = time.perf_counter()
                    if now - last_log[0] >= 10.0 or len(done_parts) == num_parts:
                        elapsed = max(now - t0, 1e-3)
                        spd = session_bytes / elapsed / 1e6
                        eta = (total_size - bytes_written) / max(session_bytes / elapsed, 1.0)
                        print(
                            f"  [{name}] {bytes_written/1e9:.2f}/{total_size/1e9:.2f} GB "
                            f"({100*bytes_written/total_size:.1f}%) | {spd:.1f} MB/s | ETA {eta/60:.1f} min",
                            flush=True,
                        )
                        last_log[0] = now
                return
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(f"Part {idx} failed after 5 retries: {exc}") from exc
                time.sleep(2.0 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(fetch_part, i) for i in pending]
        for fut in as_completed(futs):
            fut.result()

    assert zip_valid(part_path, expected_size=total_size), f"Downloaded zip failed validation: {name}"
    part_path.replace(target)
    state_path.unlink(missing_ok=True)
    print(f"[Verified] {name} complete ({total_size / 1e9:.2f} GB) in {(time.perf_counter() - t0)/60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--val-only", action="store_true", help="Skip the full training image archive")
    args = parser.parse_args()
    FULL_DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1/2: Downloading VQA v2 Metadata & Annotations (~45 MB) ===", flush=True)
    for fname in VQA_FILES:
        download_small_file(fname, VQA_BASE + fname, FULL_DOWNLOADS_DIR / fname)

    if args.metadata_only:
        return
    print("\n=== Step 2/2: Downloading MS COCO 2014 Image Archives (~20.1 GB) ===", flush=True)
    for fname, urls in COCO_ZIPS:
        if args.val_only and fname != "val2014.zip":
            continue
        download_large_resumable(fname, urls, FULL_DOWNLOADS_DIR / fname, num_workers=8, part_mb=16)

    print("\n[All Downloads Complete]", flush=True)


if __name__ == "__main__":
    main()
