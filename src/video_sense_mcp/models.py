"""Shared data contract between modules. Keep this file small and stable."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

TimeLike = float | int | str

_TS_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*$")


class VideoSenseError(Exception):
    """User-facing error. The message is returned to the client verbatim."""


def parse_timestamp(value: TimeLike | None) -> float | None:
    """Parse 130, 130.5, "130", "2:10", "00:02:10", "1:02:10.5" into seconds."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise VideoSenseError(f"Invalid timestamp: {value!r}")
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = value.strip().lower().removesuffix("s")
        try:
            seconds = float(text)
        except ValueError:
            match = _TS_RE.match(text)
            if not match:
                raise VideoSenseError(f"Invalid timestamp: {value!r} (use seconds or [hh:]mm:ss)") from None
            hours, minutes, secs = match.groups()
            seconds = int(hours or 0) * 3600 + int(minutes) * 60 + float(secs)
    if not math.isfinite(seconds) or seconds < 0:
        raise VideoSenseError(f"Invalid timestamp: {value!r}")
    return seconds


def format_timestamp(seconds: float) -> str:
    """Format seconds as mm:ss or h:mm:ss."""
    total = round(max(seconds, 0.0))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


@dataclass(frozen=True)
class MediaRef:
    """A validated video source. Exactly one of url/path is set."""

    key: str
    url: str | None = None
    path: Path | None = None
    cache_dir: Path = field(default_factory=Path)

    @property
    def is_local(self) -> bool:
        return self.path is not None


@dataclass
class ProbeResult:
    duration: float
    width: int
    height: int
    fps: float | None = None
    has_audio: bool = False


@dataclass
class Chapter:
    start: float
    end: float | None
    title: str


@dataclass
class VideoInfo:
    key: str
    title: str | None = None
    uploader: str | None = None
    description: str | None = None
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    webpage_url: str | None = None
    upload_date: str | None = None
    chapters: list[Chapter] = field(default_factory=list)
    caption_languages: list[str] = field(default_factory=list)
    auto_caption_languages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


TranscriptSource = Literal["captions", "auto-captions", "whisper-local", "whisper-cloud", "none"]


@dataclass
class TranscriptResult:
    segments: list[TranscriptSegment]
    source: TranscriptSource
    language: str | None = None

    def text(self) -> str:
        return " ".join(s.text for s in self.segments)


@dataclass
class FrameItem:
    timestamp: float
    path: Path
    width: int
    height: int
    reason: Literal["scene", "interval", "timestamp", "question"] = "interval"

    @property
    def estimated_tokens(self) -> int:
        return estimate_image_tokens(self.width, self.height)


def estimate_image_tokens(width: int, height: int) -> int:
    """Approximate vision tokens for one image (28px patches, Claude-style)."""
    return max(1, -(-width // 28)) * max(1, -(-height // 28))
