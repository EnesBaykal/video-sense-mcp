"""On-disk cache: one directory per video, per-key async locks, TTL and size pruning."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


def lock(name: str) -> asyncio.Lock:
    return _locks[name]


def entry_dir(root: Path, key: str) -> Path:
    path = root / key
    path.mkdir(parents=True, exist_ok=True)
    (path / ".touch").touch()
    return path


def write_json(path: Path, data: Any) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _is_key_locked(key: str) -> bool:
    prefix = f"{key}:"
    return any((name == key or name.startswith(prefix)) and lk.locked() for name, lk in _locks.items())


def _dir_size(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue
    return total


def _entries(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return [p for p in root.iterdir() if p.is_dir() and (p / ".touch").exists()]


def prune(root: Path, *, max_bytes: int, ttl_days: int) -> int:
    """Drop expired entries, then oldest entries until under max_bytes. Returns bytes freed."""
    now = time.time()
    entries = sorted(_entries(root), key=lambda p: (p / ".touch").stat().st_mtime)
    freed = 0
    sizes = {p: _dir_size(p) for p in entries}
    total = sum(sizes.values())
    for path in entries:
        expired = now - (path / ".touch").stat().st_mtime > ttl_days * 86400
        if not expired and total <= max_bytes:
            continue
        if _is_key_locked(path.name):
            continue
        shutil.rmtree(path, ignore_errors=True)
        freed += sizes[path]
        total -= sizes[path]
    return freed


def clear(root: Path, key: str | None = None, *, dry_run: bool = False) -> dict[str, Any]:
    targets = [p for p in _entries(root) if key is None or p.name == key]
    sizes = {p.name: _dir_size(p) for p in targets}
    if not dry_run:
        for path in targets:
            shutil.rmtree(path, ignore_errors=True)
    return {"entries": len(targets), "bytes": sum(sizes.values()), "dry_run": dry_run, "keys": sorted(sizes)}
