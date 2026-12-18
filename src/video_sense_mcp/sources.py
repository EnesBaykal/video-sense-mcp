"""Resolve video sources and fetch metadata, subtitles, audio and video with yt-dlp."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from . import cache
from .config import Settings
from .models import Chapter, MediaRef, VideoInfo, VideoSenseError
from .security import validate_path, validate_url

log = logging.getLogger(__name__)

_TRACKING_PARAMS = re.compile(
    r"^(utm_.*|si|fbclid|gclid|igsh|igshid|feature|pp|ref|ref_src|is_from_webapp|sender_device)$"
)
_YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def youtube_id(url: str) -> str | None:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        candidate = parts.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        segments = [s for s in parts.path.split("/") if s]
        if segments[:1] == ["watch"]:
            candidate = dict(parse_qsl(parts.query)).get("v", "")
        elif len(segments) >= 2 and segments[0] in {"shorts", "live", "embed", "v"}:
            candidate = segments[1]
        else:
            return None
    else:
        return None
    return candidate if _YT_ID.match(candidate) else None


def canonical_url(url: str) -> str:
    """Stable identity for caching: platform ids where known, else URL without tracking params."""
    yt = youtube_id(url)
    if yt:
        return f"youtube:{yt}"
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    segments = [s for s in parts.path.split("/") if s]
    if host == "instagram.com" or host.endswith(".instagram.com"):
        for idx, segment in enumerate(segments[:-1]):
            if segment in {"reel", "reels", "p", "tv"} and idx <= 1:
                return f"instagram:{segments[idx + 1]}"
    if (host == "tiktok.com" or host.endswith(".tiktok.com")) and "video" in segments:
        idx = segments.index("video")
        if idx + 1 < len(segments):
            return f"tiktok:{segments[idx + 1]}"
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not _TRACKING_PARAMS.match(k)])
    return urlunsplit((parts.scheme.lower(), host, parts.path.rstrip("/"), query, ""))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def make_ref(url: str | None, path: str | None, settings: Settings, *, create: bool = True) -> MediaRef:
    if bool(url) == bool(path):
        raise VideoSenseError("Provide exactly one of `url` or `path`.")
    if url:
        clean = validate_url(url, settings)
        key = _digest(canonical_url(clean))
        cache_dir = cache.entry_dir(settings.cache_dir, key) if create else settings.cache_dir / key
        return MediaRef(key=key, url=clean, cache_dir=cache_dir)
    local = validate_path(path or "", settings)
    st = local.stat()
    key = _digest(f"file:{local}|{st.st_size}|{st.st_mtime_ns}")
    cache_dir = cache.entry_dir(settings.cache_dir, key) if create else settings.cache_dir / key
    return MediaRef(key=key, path=local, cache_dir=cache_dir)


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=5.0)


class YtDlp:
    """Thin async wrapper around `python -m yt_dlp` with hardened default flags."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def base_args(self) -> list[str]:
        args = [
            "--ignore-config",
            "--no-playlist",
            "--no-progress",
            "--no-warnings",
            "--no-color",
            "--socket-timeout",
            "30",
            "--retries",
            "3",
            "--max-filesize",
            str(self.settings.max_filesize),
            "--match-filter",
            f"!is_live & duration <=? {self.settings.max_duration}",
        ]
        if self.settings.cookies_from_browser:
            args += ["--cookies-from-browser", self.settings.cookies_from_browser]
        return args

    async def run(self, args: list[str], url: str, *, timeout: float | None = None) -> str:
        effective_timeout = timeout or self.settings.download_timeout
        cmd = [sys.executable, "-m", "yt_dlp", *self.base_args(), *args, "--", url]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), effective_timeout)
        except asyncio.TimeoutError:
            await _terminate_process(proc)
            raise VideoSenseError(f"yt-dlp timed out after {effective_timeout:.0f}s.") from None
        except asyncio.CancelledError:
            await _terminate_process(proc)
            raise
        if proc.returncode != 0:
            message = err.decode("utf-8", "replace").strip().splitlines()
            tail = " | ".join(line for line in message[-3:] if line)[:500]
            raise VideoSenseError(f"yt-dlp failed: {tail or 'unknown error'}")
        return out.decode("utf-8", "replace")


async def fetch_raw_info(ref: MediaRef, settings: Settings) -> dict[str, Any]:
    """yt-dlp metadata JSON for a URL (cached)."""
    if ref.url is None:
        raise VideoSenseError("Metadata lookup needs a URL.")
    target = ref.cache_dir / "info.json"
    async with cache.lock(f"{ref.key}:info"):
        data = cache.read_json(target)
        if data is None:
            out = await YtDlp(settings).run(["--dump-single-json", "--skip-download"], ref.url, timeout=120)
            if not out.strip():
                raise VideoSenseError(
                    f"Video rejected by filters (live stream or longer than {settings.max_duration} s)."
                )
            try:
                parsed = json.loads(out)
            except json.JSONDecodeError as exc:
                raise VideoSenseError("yt-dlp returned invalid metadata JSON.") from exc
            if not isinstance(parsed, dict):
                raise VideoSenseError(
                    f"Video rejected by filters (live stream or longer than {settings.max_duration} s)."
                )
            data = parsed
            for heavy in ("formats", "thumbnails", "requested_formats", "heatmap"):
                data.pop(heavy, None)
            cache.write_json(target, data)
    duration = data.get("duration")
    if isinstance(duration, (int, float)) and duration > settings.max_duration:
        raise VideoSenseError(f"Video is {int(duration)} s long; limit is {settings.max_duration} s.")
    return data


def info_from_raw(ref: MediaRef, data: dict[str, Any]) -> VideoInfo:
    chapters = [
        Chapter(start=float(c.get("start_time") or 0), end=c.get("end_time"), title=str(c.get("title") or ""))
        for c in data.get("chapters") or []
    ]
    return VideoInfo(
        key=ref.key,
        title=data.get("title"),
        uploader=data.get("uploader") or data.get("channel"),
        description=data.get("description"),
        duration=data.get("duration"),
        width=data.get("width"),
        height=data.get("height"),
        fps=data.get("fps"),
        webpage_url=data.get("webpage_url") or ref.url,
        upload_date=data.get("upload_date"),
        chapters=chapters,
        caption_languages=sorted((data.get("subtitles") or {}).keys()),
        auto_caption_languages=sorted((data.get("automatic_captions") or {}).keys()),
    )


def _safe_lang_key(key: str) -> bool:
    return bool(key) and "/" not in key and "\\" not in key and ".." not in key


def choose_caption_language(data: dict[str, Any], wanted: str | None) -> tuple[str, bool] | None:
    """Pick (language, is_auto). Manual captions beat auto captions; requested language beats others."""
    manual = {k: v for k, v in (data.get("subtitles") or {}).items() if k != "live_chat" and _safe_lang_key(k)}
    auto = {k: v for k, v in (data.get("automatic_captions") or {}).items() if _safe_lang_key(k)}
    original = (data.get("language") or "").split("-")[0] or None
    if original is None:
        orig_tracks = [k for k in auto if k.endswith("-orig")]
        original = orig_tracks[0].removesuffix("-orig").split("-")[0] if orig_tracks else None

    def pick(tracks: dict[str, Any], is_auto: bool) -> tuple[str, bool] | None:
        if not tracks:
            return None
        prefs: list[str] = []
        bases = (wanted,) if wanted else ((original,) if original else ())
        for base in bases:
            prefs += [f"{base}-orig", base]
            prefs += sorted(k for k in tracks if k.split("-")[0] == base)
        if not wanted:
            prefs += sorted(k for k in tracks if k.endswith("-orig"))
            prefs += ["en", "en-US", "en-GB"]
            if not is_auto:
                prefs += sorted(tracks)
        for lang in prefs:
            if lang in tracks:
                return lang, is_auto
        return None

    return pick(manual, False) or pick(auto, True)


async def fetch_subtitles(ref: MediaRef, settings: Settings, lang: str | None) -> tuple[str, str, str, bool] | None:
    """Download one caption track. Returns (text, fmt, language, is_auto) or None."""
    if ref.url is None:
        return None
    data = await fetch_raw_info(ref, settings)
    choice = choose_caption_language(data, lang)
    if choice is None:
        return None
    language, is_auto = choice
    sub_dir = ref.cache_dir / "subs"
    async with cache.lock(f"{ref.key}:subs:{language}"):
        found = _find_subs(sub_dir, language)
        if found is None:
            sub_dir.mkdir(exist_ok=True)
            flag = "--write-auto-subs" if is_auto else "--write-subs"
            await YtDlp(settings).run(
                [
                    flag,
                    "--skip-download",
                    "--sub-langs",
                    language,
                    "--sub-format",
                    "json3/vtt/srt/best",
                    "-o",
                    str(sub_dir / "subs.%(ext)s"),
                ],
                ref.url,
                timeout=180,
            )
            found = _find_subs(sub_dir, language)
    if found is None:
        return None
    fmt = found.suffix.lstrip(".")
    return found.read_text(encoding="utf-8", errors="replace"), fmt, language, is_auto


def _find_subs(sub_dir: Path, language: str) -> Path | None:
    for ext in ("json3", "vtt", "srt"):
        candidate = sub_dir / f"subs.{language}.{ext}"
        if candidate.is_file():
            return candidate
    return None


def _find_media(directory: Path, stem: str) -> Path | None:
    for candidate in sorted(directory.glob(f"{stem}.*")):
        if candidate.suffix not in {".part", ".ytdl", ".json"} and candidate.is_file():
            return candidate
    return None


async def fetch_audio(ref: MediaRef, settings: Settings) -> Path:
    """Audio-only download for transcription (local files are returned as-is)."""
    if ref.path is not None:
        return ref.path
    if ref.url is None:
        raise VideoSenseError("Download needs a URL.")
    await fetch_raw_info(ref, settings)
    async with cache.lock(f"{ref.key}:media"):
        existing = _find_media(ref.cache_dir, "audio") or _find_media(ref.cache_dir, "video")
        if existing:
            return existing
        await YtDlp(settings).run(
            ["-f", "bestaudio/best[height<=480]/best", "-o", str(ref.cache_dir / "audio.%(ext)s")], ref.url
        )
        found = _find_media(ref.cache_dir, "audio")
    if not found:
        raise VideoSenseError("Audio download produced no file.")
    return found


async def fetch_video(ref: MediaRef, settings: Settings) -> Path:
    """Video download capped at 720p (local files are returned as-is)."""
    if ref.path is not None:
        return ref.path
    if ref.url is None:
        raise VideoSenseError("Download needs a URL.")
    await fetch_raw_info(ref, settings)
    async with cache.lock(f"{ref.key}:media"):
        existing = _find_media(ref.cache_dir, "video")
        if existing:
            return existing
        await YtDlp(settings).run(
            [
                "-f",
                "bv*+ba/b",
                "-S",
                "res:720",
                "--merge-output-format",
                "mp4",
                "-o",
                str(ref.cache_dir / "video.%(ext)s"),
            ],
            ref.url,
        )
        found = _find_media(ref.cache_dir, "video")
    if not found:
        raise VideoSenseError("Video download produced no file.")
    return found
