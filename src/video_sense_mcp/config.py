"""Runtime configuration from environment variables (prefix VIDEO_SENSE_)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmg]?)b?\s*$", re.IGNORECASE)
_SIZE_MULT = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3}


def _parse_size(value: str) -> int:
    match = _SIZE_RE.match(value)
    if not match:
        raise ValueError(f"Invalid size: {value!r}")
    number, unit = match.groups()
    return int(float(number) * _SIZE_MULT[unit.lower()])


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _parse_whisper_device(raw: str | None) -> str:
    value = (raw or "auto").strip().lower()
    if value not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Invalid VIDEO_SENSE_WHISPER_DEVICE: {raw!r} (expected 'auto', 'cpu', or 'cuda')")
    return value


def _default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "video-sense-mcp"
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "video-sense-mcp" / "cache"
    return Path.home() / ".cache" / "video-sense-mcp"


@dataclass(frozen=True)
class Settings:
    cache_dir: Path
    allowed_dirs: tuple[Path, ...] = ()
    max_duration: int = 7200
    max_filesize: int = 2 * 1024**3
    cache_max_bytes: int = 5 * 1024**3
    cache_ttl_days: int = 7
    cookies_from_browser: str | None = None
    allow_private_network: bool = False
    gemini_model: str = "gemini-2.5-flash"
    whisper_model: str = "small"
    whisper_device: str = "auto"
    download_timeout: int = 900
    model_download_timeout: int = 300
    transcribe_timeout: int = 300

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        allowed = tuple(
            Path(p).expanduser().resolve()
            for p in (env.get("VIDEO_SENSE_ALLOWED_DIRS") or "").split(os.pathsep)
            if p.strip()
        )
        raw_cache = env.get("VIDEO_SENSE_CACHE_DIR")
        cache_dir = Path(raw_cache).expanduser() if raw_cache else None
        return cls(
            cache_dir=(cache_dir or _default_cache_dir()).resolve(),
            allowed_dirs=allowed,
            max_duration=int(env.get("VIDEO_SENSE_MAX_DURATION") or "7200"),
            max_filesize=_parse_size(env.get("VIDEO_SENSE_MAX_FILESIZE") or "2G"),
            cache_max_bytes=_parse_size(env.get("VIDEO_SENSE_CACHE_MAX_SIZE") or "5G"),
            cache_ttl_days=int(env.get("VIDEO_SENSE_CACHE_TTL_DAYS") or "7"),
            cookies_from_browser=env.get("VIDEO_SENSE_COOKIES_FROM_BROWSER") or None,
            allow_private_network=_flag("VIDEO_SENSE_ALLOW_PRIVATE_NETWORK"),
            gemini_model=env.get("VIDEO_SENSE_GEMINI_MODEL") or "gemini-2.5-flash",
            whisper_model=env.get("VIDEO_SENSE_WHISPER_MODEL") or "small",
            whisper_device=_parse_whisper_device(env.get("VIDEO_SENSE_WHISPER_DEVICE")),
            download_timeout=int(env.get("VIDEO_SENSE_DOWNLOAD_TIMEOUT") or "900"),
            model_download_timeout=int(env.get("VIDEO_SENSE_MODEL_DOWNLOAD_TIMEOUT") or "300"),
            transcribe_timeout=int(env.get("VIDEO_SENSE_TRANSCRIBE_TIMEOUT") or "300"),
        )
