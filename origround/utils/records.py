from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Iterator, List, Sequence


def iter_records(path: Path) -> Iterator[Dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                item = json.loads(text)
                if not isinstance(item, dict):
                    raise ValueError(f"Line {line_number} is not a JSON object")
                yield item
        return

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"JSON file must be a list of objects: {path}")
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError(f"JSON list item is not an object: {path}")
            yield dict(item)
        return

    raise ValueError(f"Unsupported file format: {path}. Use .json or .jsonl")


def read_records(path: Path) -> List[Dict]:
    return list(iter_records(path))


def read_jsonl(path: Path) -> List[Dict]:
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"Expected a .jsonl file: {path}")
    return read_records(path)


def read_json(path: Path) -> List[Dict]:
    if path.suffix.lower() != ".json":
        raise ValueError(f"Expected a .json file: {path}")
    return read_records(path)


@contextmanager
def atomic_output(path: Path):
    """Publish a finished intermediate file with a single rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def output_directory_lock(path: Path):
    """Serialize short read/replace transactions on the experiment filesystem."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
