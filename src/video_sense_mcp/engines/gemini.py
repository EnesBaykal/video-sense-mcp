"""Optional Gemini native video understanding engine."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from video_sense_mcp.models import VideoSenseError

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_CACHE_FILENAME = "gemini.json"
CACHE_SAFETY_MARGIN_SECONDS = 300.0
DEFAULT_UPLOAD_TTL_SECONDS = 47 * 3600.0
POLL_TIMEOUT_SECONDS = 180.0
POLL_INITIAL_DELAY = 1.0
POLL_MAX_DELAY = 5.0
LONG_VIDEO_THRESHOLD_SECONDS = 600.0

_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }
)
_AUTH_ERROR_MARKERS = (
    "api_key_invalid",
    "api key not valid",
    "unauthenticated",
    "invalid api key",
    "401",
    "resource_exhausted",
    "429",
    "quota",
)
_STALE_FILE_MARKERS = (
    "403",
    "404",
    "not_found",
    "not found",
    "permission_denied",
    "permission denied",
    "failed_precondition",
    "expired",
)


def _is_youtube_url(url: str | None) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").lower()
    return host in _YOUTUBE_HOSTS


def _format_offset(seconds: float) -> str:
    val = max(0.0, seconds)
    return f"{int(val)}s" if val.is_integer() else f"{val:.3f}".rstrip("0").rstrip(".") + "s"


def _resolve_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise VideoSenseError("Gemini engine requires GEMINI_API_KEY or GOOGLE_API_KEY to be set.")
    return key


def _build_default_client() -> Any:
    api_key = _resolve_api_key()
    try:
        from google import genai
    except ImportError as exc:
        raise VideoSenseError("Gemini engine requires google-genai: pip install 'video-sense-mcp[gemini]'") from exc
    return genai.Client(api_key=api_key)


def _import_genai_types() -> Any | None:
    try:
        from google.genai import types
    except ImportError:
        return None
    return types


def _build_video_part(
    file_uri: str,
    *,
    mime_type: str | None,
    start: float | None,
    end: float | None,
    fps: float | None,
) -> Any:
    types = _import_genai_types()

    meta_kwargs: dict[str, Any] = {}
    if start is not None:
        meta_kwargs["start_offset"] = _format_offset(start)
    if end is not None:
        meta_kwargs["end_offset"] = _format_offset(end)
    if fps is not None:
        meta_kwargs["fps"] = fps

    if types is not None:
        file_kwargs: dict[str, Any] = {"file_uri": file_uri}
        if mime_type:
            file_kwargs["mime_type"] = mime_type
        file_data = types.FileData(**file_kwargs)
        video_meta = types.VideoMetadata(**meta_kwargs) if meta_kwargs else None
        return types.Part(file_data=file_data, video_metadata=video_meta)

    part: dict[str, Any] = {"file_data": {"file_uri": file_uri}}
    if mime_type:
        part["file_data"]["mime_type"] = mime_type
    if meta_kwargs:
        part["video_metadata"] = meta_kwargs
    return part


def _build_config(start: float | None, end: float | None) -> Any | None:
    types = _import_genai_types()
    span = (end - start) if (start is not None and end is not None and end > start) else None
    if types is None or span is None or span <= LONG_VIDEO_THRESHOLD_SECONDS:
        return None
    media_res_enum = getattr(types, "MediaResolution", None)
    low_res = getattr(media_res_enum, "MEDIA_RESOLUTION_LOW", None) if media_res_enum else None
    if low_res is None:
        return None
    return types.GenerateContentConfig(media_resolution=low_res)


def _parse_expiration(raw: Any, now: float) -> float:
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(raw, (int, float)) and raw > now:
        return float(raw)
    if isinstance(raw, str):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    return now + DEFAULT_UPLOAD_TTL_SECONDS


def _state_name(file_obj: Any) -> str:
    state = getattr(file_obj, "state", None)
    if state is None:
        return "ACTIVE"
    name = getattr(state, "name", None)
    return str(name if name is not None else state).upper()


def _load_cached_upload(cache_path: Path, now: float) -> dict[str, Any] | None:
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    uri = data.get("uri")
    name = data.get("name")
    expires_at = data.get("expires_at")
    if not isinstance(uri, str) or not isinstance(name, str):
        return None
    if not isinstance(expires_at, (int, float)) or expires_at <= now + CACHE_SAFETY_MARGIN_SECONDS:
        return None
    return data


def _save_cached_upload(cache_path: Path, payload: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.parent / f".{cache_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, cache_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _matches_markers(exc: Exception, markers: tuple[str, ...]) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in markers)


async def _upload_and_wait(
    client: Any,
    video_path: Path,
    cache_path: Path,
    *,
    poll_timeout: float = POLL_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    if not video_path.is_file():
        raise VideoSenseError(f"Video file not found for Gemini upload: {video_path}")

    uploaded = await asyncio.to_thread(client.files.upload, file=str(video_path))
    name = getattr(uploaded, "name", None)
    if not name:
        raise VideoSenseError("Gemini Files API upload returned no file name.")

    deadline = time.monotonic() + poll_timeout
    delay = POLL_INITIAL_DELAY
    current = uploaded
    while True:
        state = _state_name(current)
        if state in ("ACTIVE", "STATE_ACTIVE"):
            break
        if state in ("FAILED", "STATE_FAILED"):
            raise VideoSenseError(f"Gemini failed to process uploaded video ({video_path.name}).")
        if time.monotonic() >= deadline:
            raise VideoSenseError(f"Timed out waiting for Gemini to process {video_path.name}.")
        await asyncio.sleep(delay)
        delay = min(delay * 2.0, POLL_MAX_DELAY)
        current = await asyncio.to_thread(client.files.get, name=name)

    uri = getattr(current, "uri", None) or getattr(uploaded, "uri", None)
    if not uri:
        raise VideoSenseError("Gemini Files API returned no file URI.")

    mime_type = getattr(current, "mime_type", None) or getattr(uploaded, "mime_type", None) or "video/mp4"
    expires_at = _parse_expiration(
        getattr(current, "expiration_time", None) or getattr(uploaded, "expiration_time", None),
        time.time(),
    )
    entry = {
        "name": str(name),
        "uri": str(uri),
        "mime_type": str(mime_type),
        "expires_at": expires_at,
    }
    await asyncio.to_thread(_save_cached_upload, cache_path, entry)
    return entry


async def _generate(
    client: Any,
    *,
    model: str,
    video_part: Any,
    prompt: str,
    config: Any | None,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "contents": [video_part, prompt],
    }
    if config is not None:
        kwargs["config"] = config
    response = await asyncio.to_thread(client.models.generate_content, **kwargs)
    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise VideoSenseError("Gemini returned an empty response.")
    return text


async def ask_gemini(
    question: str,
    *,
    youtube_url: str | None,
    get_video: Callable[[], Awaitable[Path]],
    start: float | None,
    end: float | None,
    cache_dir: Path,
    model: str | None = None,
    fps: float | None = None,
    client: Any | None = None,
) -> str:
    """Ask Gemini about a video using direct YouTube URI or cached Files API upload."""
    if start is not None and end is not None and end < start:
        raise VideoSenseError("end timestamp must be >= start timestamp")

    resolved_model = model or os.environ.get("VIDEO_SENSE_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    active_client = client if client is not None else _build_default_client()
    prompt = question.strip() or "Summarize what happens in this video with key timestamps."
    config = _build_config(start, end)

    if youtube_url is not None and _is_youtube_url(youtube_url):
        part = _build_video_part(youtube_url, mime_type=None, start=start, end=end, fps=fps)
        try:
            return await _generate(
                active_client,
                model=resolved_model,
                video_part=part,
                prompt=prompt,
                config=config,
            )
        except VideoSenseError:
            raise
        except Exception as exc:
            if _matches_markers(exc, _AUTH_ERROR_MARKERS):
                raise VideoSenseError(f"Gemini request failed: {type(exc).__name__}") from None
            logger.warning(
                "Direct YouTube URI failed in Gemini (%s); falling back to Files API upload",
                type(exc).__name__,
            )

    cache_path = cache_dir / GEMINI_CACHE_FILENAME
    cached = await asyncio.to_thread(_load_cached_upload, cache_path, time.time())
    used_cache = cached is not None
    entry = (
        cached
        if cached is not None
        else await _upload_and_wait(
            active_client,
            await get_video(),
            cache_path,
        )
    )

    part = _build_video_part(
        entry["uri"],
        mime_type=entry.get("mime_type"),
        start=start,
        end=end,
        fps=fps,
    )
    try:
        return await _generate(
            active_client,
            model=resolved_model,
            video_part=part,
            prompt=prompt,
            config=config,
        )
    except VideoSenseError:
        raise
    except Exception as exc:
        if used_cache and _matches_markers(exc, _STALE_FILE_MARKERS):
            logger.info("Cached Gemini file expired or missing; re-uploading once")
            cache_path.unlink(missing_ok=True)
            fresh_entry = await _upload_and_wait(active_client, await get_video(), cache_path)
            fresh_part = _build_video_part(
                fresh_entry["uri"],
                mime_type=fresh_entry.get("mime_type"),
                start=start,
                end=end,
                fps=fps,
            )
            try:
                return await _generate(
                    active_client,
                    model=resolved_model,
                    video_part=fresh_part,
                    prompt=prompt,
                    config=config,
                )
            except VideoSenseError:
                raise
            except Exception as retry_exc:
                raise VideoSenseError(f"Gemini request failed after re-upload: {type(retry_exc).__name__}") from None
        raise VideoSenseError(f"Gemini request failed: {type(exc).__name__}") from None
