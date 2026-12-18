"""Offline unit tests for frames.py and timestamp edge cases."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from video_sense_mcp import frames
from video_sense_mcp.models import ProbeResult, VideoSenseError, parse_timestamp


async def test_probe_sample_video(sample_video: Path) -> None:
    info = await frames.probe(sample_video)
    assert 11.5 <= info.duration <= 12.5
    assert info.width == 640
    assert info.height == 360
    assert info.fps is not None
    assert 14.0 <= info.fps <= 16.0
    assert info.has_audio is True


async def test_probe_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(VideoSenseError, match="not found"):
        await frames.probe(tmp_path / "does_not_exist.mp4")


async def test_probe_missing_ffprobe_gives_install_hint(
    sample_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(frames.shutil, "which", lambda _name: None)
    with pytest.raises(VideoSenseError, match="Install ffmpeg"):
        await frames.probe(sample_video)


async def test_probe_swaps_dimensions_on_90deg_rotation(
    sample_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_json = json.dumps(
        {
            "format": {"duration": "10.0"},
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "30/1",
                    "side_data_list": [{"rotation": -90}],
                }
            ],
        }
    ).encode()

    async def fake_run(_args: list[str], *, timeout: float) -> tuple[bytes, bytes]:
        return fake_json, b""

    monkeypatch.setattr(frames, "_run_subprocess", fake_run)
    info = await frames.probe(sample_video)
    assert info.width == 1080
    assert info.height == 1920
    assert info.fps == pytest.approx(30.0)


async def test_extract_frames_auto_detects_distinct_segments(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    info = await frames.probe(sample_video)
    items = await frames.extract_frames(
        sample_video,
        tmp_path,
        info,
        mode="auto",
        max_frames=6,
        resolution=512,
    )
    assert 2 <= len(items) <= 6
    assert [f.timestamp for f in items] == sorted(f.timestamp for f in items)
    for item in items:
        assert item.path.is_file()
        assert max(item.width, item.height) <= 512
        with Image.open(item.path) as img:
            assert img.size == (item.width, item.height)


async def test_extract_frames_scene_and_static_fallback(
    sample_video: Path,
    static_video: Path,
    tmp_path: Path,
) -> None:
    info = await frames.probe(sample_video)
    scene_items = await frames.extract_frames(
        sample_video,
        tmp_path / "scene",
        info,
        mode="scene",
        max_frames=8,
        resolution=512,
    )
    assert len(scene_items) >= 3
    assert scene_items[0].timestamp <= 1.0
    assert scene_items[0].reason == "scene"
    assert any(3.5 <= f.timestamp <= 4.6 for f in scene_items)
    assert any(7.5 <= f.timestamp <= 8.6 for f in scene_items)

    auto_items = await frames.extract_frames(
        sample_video,
        tmp_path / "auto_open",
        info,
        mode="auto",
        max_frames=6,
        resolution=512,
    )
    assert auto_items[0].timestamp <= 1.0

    static_info = await frames.probe(static_video)
    static_items = await frames.extract_frames(
        static_video,
        tmp_path / "static",
        static_info,
        mode="scene",
        max_frames=6,
        resolution=384,
    )
    assert len(static_items) == 1
    assert static_items[0].path.is_file()


async def test_extract_frames_interval_window_and_cache_hit(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    info = await frames.probe(sample_video)
    out = tmp_path / "interval"
    first = await frames.extract_frames(
        sample_video,
        out,
        info,
        mode="interval",
        start=2.0,
        end=10.0,
        max_frames=4,
        resolution=480,
    )
    assert len(first) == 4
    assert all(2.0 <= f.timestamp <= 10.0 for f in first)
    mtimes_before = {f.path: f.path.stat().st_mtime_ns for f in first}

    second = await frames.extract_frames(
        sample_video,
        out,
        info,
        mode="interval",
        start=2.0,
        end=10.0,
        max_frames=4,
        resolution=480,
    )
    assert [f.path for f in second] == [f.path for f in first]
    for f in second:
        assert f.path.stat().st_mtime_ns == mtimes_before[f.path]


async def test_extract_frames_timestamps_mode_and_no_upscale(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    info = await frames.probe(sample_video)
    items = await frames.extract_frames(
        sample_video,
        tmp_path,
        info,
        mode="timestamps",
        timestamps=[1.0, 5.5, 9.5],
        resolution=1280,
    )
    assert len(items) == 3
    assert [f.reason for f in items] == ["timestamp", "timestamp", "timestamp"]
    # Source is 640x360 — must not upscale to 1280
    for item in items:
        assert item.width == 640
        assert item.height == 360

    with pytest.raises(VideoSenseError, match="timestamps"):
        await frames.extract_frames(sample_video, tmp_path, info, mode="timestamps", timestamps=[])


async def test_extract_frames_pinned_kept_and_token_budget_enforced(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    info = await frames.probe(sample_video)
    # Tight budget: at 640x360 one frame is ceil(640/28)*ceil(360/28) = 23*13 = 299 tokens.
    # At 384x216 one frame is ceil(384/28)*ceil(216/28) = 14*8 = 112 tokens.
    # With budget=360 and 6 frames, it shrinks to 384 floor then drops non-pinned to <=3 frames.
    items = await frames.extract_frames(
        sample_video,
        tmp_path,
        info,
        mode="interval",
        pinned=[5.0, 9.0],
        max_frames=6,
        resolution=640,
        max_image_tokens=360,
    )
    assert sum(f.estimated_tokens for f in items) <= 360
    assert len(items) >= 2
    pinned_kept = [f for f in items if f.reason == "question"]
    assert len(pinned_kept) == 2
    assert all(max(f.width, f.height) <= 384 for f in items)


async def test_extract_frames_extreme_tiny_budget_keeps_at_least_one(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    info = await frames.probe(sample_video)
    items = await frames.extract_frames(
        sample_video,
        tmp_path,
        info,
        mode="interval",
        max_frames=4,
        resolution=640,
        max_image_tokens=30,
    )
    assert len(items) == 1
    assert max(items[0].width, items[0].height) <= 192


async def test_extract_frames_validation_errors(sample_video: Path, tmp_path: Path) -> None:
    info = ProbeResult(duration=12.0, width=640, height=360, fps=15.0, has_audio=True)
    with pytest.raises(VideoSenseError):
        await frames.extract_frames(sample_video, tmp_path, info, max_frames=0)
    with pytest.raises(VideoSenseError):
        await frames.extract_frames(sample_video, tmp_path, info, resolution=32)
    with pytest.raises(VideoSenseError):
        await frames.extract_frames(sample_video, tmp_path, info, start=8.0, end=4.0)


@pytest.mark.parametrize("bad_ts", ["inf", "-inf", "nan", float("inf"), float("nan"), -5, True])
def test_parse_timestamp_rejects_non_finite_and_invalid(bad_ts: Any) -> None:
    with pytest.raises(VideoSenseError):
        parse_timestamp(bad_ts)


def test_parse_timestamp_accepts_valid_formats() -> None:
    assert parse_timestamp(None) is None
    assert parse_timestamp("") is None
    assert parse_timestamp(90) == 90.0
    assert parse_timestamp("90s") == 90.0
    assert parse_timestamp("2:10") == 130.0
    assert parse_timestamp("1:02:10.5") == pytest.approx(3730.5)
    assert math.isfinite(parse_timestamp("0:00") or 0.0)


async def test_run_subprocess_timeout_kills_process_and_uses_devnull(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    captured_kwargs: dict[str, Any] = {}

    class HangingProc:
        returncode: int | None = None
        killed = False
        waited = False

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(10)
            return b"", b""

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            self.waited = True
            return -9

    proc = HangingProc()

    async def fake_exec(*_args: Any, **kwargs: Any) -> HangingProc:
        captured_kwargs.update(kwargs)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(VideoSenseError, match="ffmpeg timed out"):
        await frames._run_subprocess(["ffmpeg", "-i", "in.mp4"], timeout=0.05)

    assert captured_kwargs.get("stdin") == asyncio.subprocess.DEVNULL
    assert proc.killed is True
    assert proc.waited is True
