"""Shared pytest fixtures for offline video-sense-mcp tests."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available on PATH")
    return ffmpeg


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a 12s 640x360 MP4 with 3 visually distinct 4s segments + sine audio."""
    ffmpeg = _require_ffmpeg()
    out = tmp_path_factory.mktemp("media") / "sample_12s.mp4"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=15:duration=4",
        "-f",
        "lavfi",
        "-i",
        "smptebars=size=640x360:rate=15:duration=4",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=640x360:rate=15:duration=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=12",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "3:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True, timeout=30)
    return out


@pytest.fixture(scope="session")
def static_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a 4s 640x360 static video (single unchanging frame pattern)."""
    ffmpeg = _require_ffmpeg()
    out = tmp_path_factory.mktemp("media_static") / "static_4s.mp4"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "smptebars=size=640x360:rate=10:duration=4",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    subprocess.run(cmd, check=True, timeout=30)
    return out


@pytest.fixture(scope="session")
def sample_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a 3s mono MP3 audio fixture."""
    ffmpeg = _require_ffmpeg()
    out = tmp_path_factory.mktemp("audio") / "sample_3s.mp3"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=3",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "32k",
        str(out),
    ]
    subprocess.run(cmd, check=True, timeout=30)
    return out


@pytest.fixture
def sample_vtt() -> str:
    """Realistic YouTube rolling auto-caption VTT with tags, entities, and duplicates."""
    return (
        "\ufeffWEBVTT\n"
        "Kind: captions\n"
        "Language: en\n\n"
        "NOTE auto-generated captions\n\n"
        "STYLE\n"
        "::cue { color: white; }\n\n"
        "00:00:00.500 --> 00:00:02.500 align:start position:0%\n"
        "Welcome<00:00:01.000><c> to</c><00:00:01.500><c> FastAPI &amp; Docker</c>\n\n"
        "00:00:02.500 --> 00:00:02.520 align:start position:0%\n"
        "Welcome to FastAPI &amp; Docker\n"
        " \n\n"
        "00:00:02.520 --> 00:00:05.000 align:start position:0%\n"
        "Welcome to FastAPI &amp; Docker\n"
        "Today we fix<00:00:03.500><c> the database</c> migration\n\n"
        "00:00:05.000 --> 00:00:07.500 align:start position:0%\n"
        "Today we fix the database migration\n"
        "Run pytest &gt; check logs\n"
    )


@pytest.fixture
def sample_srt() -> str:
    """SRT subtitle sample with BOM, HTML/ASS tags, and multiline cues."""
    return (
        "\ufeff1\n"
        "00:00:01,000 --> 00:00:03,500\n"
        "{\\an8}<b>Hello</b> from SRT\n"
        "second line here\n\n"
        "2\n"
        "00:00:04,000 --> 00:00:06,250\n"
        "<i>Deploying</i> to production &amp; verifying\n"
    )


@pytest.fixture
def sample_json3() -> str:
    """YouTube timedtext fmt=json3 sample payload."""
    payload = {
        "events": [
            {"tStartMs": 0, "dDurationMs": 500, "segs": [{"utf8": "\n"}]},
            {
                "tStartMs": 1000,
                "dDurationMs": 2500,
                "segs": [{"utf8": "First "}, {"utf8": "segment ", "tOffsetMs": 400}, {"utf8": "text"}],
            },
            {
                "tStartMs": 4000,
                "segs": [{"utf8": "Second segment without duration"}],
            },
            {
                "tStartMs": 7500,
                "dDurationMs": 2000,
                "segs": [{"utf8": "Final wrap up"}],
            },
        ]
    }
    return json.dumps(payload)
