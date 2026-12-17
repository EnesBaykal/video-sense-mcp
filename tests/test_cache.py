import os
import time
from pathlib import Path

from video_sense_mcp import cache


def test_json_roundtrip_and_missing(tmp_path: Path) -> None:
    target = tmp_path / "a.json"
    assert cache.read_json(target) is None
    cache.write_json(target, {"x": [1, "ü"]})
    assert cache.read_json(target) == {"x": [1, "ü"]}
    assert not list(tmp_path.glob(".tmp-*"))


def test_clear_and_dry_run(tmp_path: Path) -> None:
    for key in ("aaa", "bbb"):
        (cache.entry_dir(tmp_path, key) / "video.mp4").write_bytes(b"x" * 10)
    (tmp_path / "not-an-entry").mkdir()
    preview = cache.clear(tmp_path, None, dry_run=True)
    assert preview["entries"] == 2 and preview["bytes"] >= 20
    assert (tmp_path / "aaa").exists()
    assert cache.clear(tmp_path, "aaa")["entries"] == 1
    assert not (tmp_path / "aaa").exists() and (tmp_path / "bbb").exists()
    assert cache.clear(tmp_path, "../bbb")["entries"] == 0
    assert (tmp_path / "not-an-entry").exists()


def test_prune_ttl_and_size(tmp_path: Path) -> None:
    old = cache.entry_dir(tmp_path, "old")
    (old / "f").write_bytes(b"x" * 10)
    past = time.time() - 30 * 86400
    os.utime(old / ".touch", (past, past))
    big = cache.entry_dir(tmp_path, "big")
    (big / "f").write_bytes(b"x" * 1000)
    new = cache.entry_dir(tmp_path, "new")
    (new / "f").write_bytes(b"x" * 10)
    later = time.time() + 5
    os.utime(new / ".touch", (later, later))
    cache.prune(tmp_path, max_bytes=100, ttl_days=7)
    assert not old.exists() and not big.exists() and new.exists()
