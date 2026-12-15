"""Lightweight readers for the public VQA v2 metadata archives."""
import io
import json
import re
import zipfile


def read_zip_single_json(path):
    with zipfile.ZipFile(path) as archive:
        name = next(p for p in archive.namelist() if p.endswith('.json') and not p.startswith('__MACOSX'))
        with archive.open(name) as entry:
            return json.load(entry)


def iter_zip_array(path, key):
    """Read a named VQA array without keeping all ten answers per question in memory."""
    decoder = json.JSONDecoder()
    size = 256 * 1024
    with zipfile.ZipFile(path) as archive:
        name = next(p for p in archive.namelist() if p.endswith('.json') and not p.startswith('__MACOSX'))
        with archive.open(name) as raw, io.TextIOWrapper(raw, encoding='utf-8') as file:
            buf = file.read(size)
            match = re.search(r'"' + re.escape(key) + r'"\s*:\s*\[', buf)
            if not match:
                raise ValueError(f'Missing {key} array in {path.name}')
            start = match.end()
            while True:
                while start < len(buf) and buf[start] in ' \r\n\t,':
                    start += 1
                if start < len(buf) and buf[start] == ']':
                    return
                try:
                    item, end = decoder.raw_decode(buf, start)
                except json.JSONDecodeError:
                    chunk = file.read(size)
                    if not chunk:
                        raise
                    buf = buf[start:] + chunk
                    start = 0
                    continue
                yield item
                start = end
