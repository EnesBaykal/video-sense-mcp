"""Subtitle parsing, audio transcription (local & cloud Whisper), and transcript budgeting."""

from __future__ import annotations

import asyncio
import contextlib
import html
import importlib.util
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import httpx

from video_sense_mcp.models import TranscriptResult, TranscriptSegment, VideoSenseError

logger = logging.getLogger(__name__)

SubtitleFormat = Literal["vtt", "srt", "json3"]
TranscribeBackend = Literal["auto", "local", "cloud"]
WhisperDevice = Literal["auto", "cpu", "cuda"]
ProgressCallback = Callable[[str], Awaitable[None]]

CLOUD_MAX_BYTES = 24 * 1024 * 1024
CLOUD_CHUNK_SECONDS = 600
CLOUD_AUDIO_EXTENSIONS = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg", ".flac"}
GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
OPENAI_TRANSCRIBE_URL = "https://api.openai.com/v1/audio/transcriptions"
DEFAULT_GROQ_MODEL = "whisper-large-v3-turbo"
DEFAULT_OPENAI_MODEL = "whisper-1"
DEFAULT_LOCAL_MODEL = "small"
FFMPEG_AUDIO_TIMEOUT = 180.0
CLOUD_HTTP_TIMEOUT = 120.0
MODEL_DOWNLOAD_TIMEOUT = 300.0
WHISPER_TRANSCRIBE_TIMEOUT = 300.0
QUERY_CONTEXT_SECONDS = 30.0

_TIMECODE_RE = re.compile(r"(?:(?P<h>\d{1,3}):)?(?P<m>\d{2}):(?P<s>\d{2})[.,](?P<ms>\d{1,3})")
_CUE_RANGE_RE = re.compile(
    r"^\s*(?P<start>(?:\d{1,3}:)?\d{2}:\d{2}[.,]\d{1,3})\s*-->\s*"
    r"(?P<end>(?:\d{1,3}:)?\d{2}:\d{2}[.,]\d{1,3})"
)
_INLINE_TAG_RE = re.compile(r"<[^>]+>")
_ASS_TAG_RE = re.compile(r"\{\\[^}]*\}")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "clip",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "during",
        "each",
        "explain",
        "for",
        "from",
        "get",
        "give",
        "had",
        "happen",
        "happened",
        "happening",
        "happens",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "like",
        "make",
        "many",
        "may",
        "me",
        "more",
        "most",
        "much",
        "my",
        "no",
        "not",
        "now",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "please",
        "said",
        "say",
        "says",
        "see",
        "she",
        "should",
        "show",
        "shown",
        "shows",
        "so",
        "some",
        "summarize",
        "summary",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "up",
        "us",
        "use",
        "using",
        "very",
        "video",
        "was",
        "watch",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODELS: dict[tuple[str, str, str], Any] = {}
_CUDA_FALLBACK_REASON: str | None = None

_CUDA_ERROR_MARKERS = (
    "cublas",
    "cudnn",
    "cudart",
    "cuda",
    "curand",
    "cusolver",
    "cusparse",
    "nvrtc",
    "nvcuda",
    "no kernel image is available",
    "winerror 126",
    "cannot open shared object file",
)


def _parse_timecode(raw: str) -> float:
    match = _TIMECODE_RE.match(raw.strip())
    if not match:
        raise VideoSenseError(f"Invalid subtitle timecode: {raw!r}")
    hours = int(match.group("h") or 0)
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    ms_str = match.group("ms").ljust(3, "0")[:3]
    return hours * 3600 + minutes * 60 + seconds + int(ms_str) / 1000.0


def _norm_key(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def _clean_caption_lines(raw: str) -> list[str]:
    text = _ASS_TAG_RE.sub("", raw)
    text = _INLINE_TAG_RE.sub("", text)
    text = html.unescape(text)
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\xa0", " ")
    lines: list[str] = []
    for line in text.splitlines():
        cleaned = _WHITESPACE_RE.sub(" ", line).strip()
        if not cleaned:
            continue
        if lines and _norm_key(cleaned) == _norm_key(lines[-1]):
            continue
        lines.append(cleaned)
    return lines


def _collapse_rolling(cues: list[tuple[float, float, list[str]]]) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    prev_lines: list[str] = []

    for start, end, lines in cues:
        if not lines:
            continue
        end = max(end, start)
        joined = " ".join(lines)
        joined_norm = _norm_key(joined)

        if segments:
            last = segments[-1]
            last_norm = _norm_key(last.text)

            if joined_norm == last_norm:
                last.end = max(last.end, end)
                prev_lines = lines
                continue

            overlap = 0
            max_k = min(len(prev_lines), len(lines))
            prev_norms = [_norm_key(line) for line in prev_lines]
            cur_norms = [_norm_key(line) for line in lines]
            for k in range(max_k, 0, -1):
                if prev_norms[-k:] == cur_norms[:k]:
                    overlap = k
                    break

            if overlap == len(lines):
                last.end = max(last.end, end)
                prev_lines = lines
                continue

            if overlap > 0:
                new_lines = lines[overlap:]
                new_text = " ".join(new_lines)
                if _norm_key(new_text) == last_norm:
                    last.end = max(last.end, end)
                    prev_lines = lines
                    continue
                segments.append(TranscriptSegment(start=start, end=end, text=new_text))
                prev_lines = lines
                continue

            if end - start <= 0.15 and last_norm.endswith(joined_norm):
                last.end = max(last.end, end)
                prev_lines = lines
                continue

            if joined_norm.startswith(last_norm + " ") and (start - last.end) <= 0.5:
                if (last.end - last.start) <= 0.15:
                    last.text = joined
                    last.end = max(last.end, end)
                    prev_lines = lines
                    continue
                suffix = joined[len(last.text) :].strip()
                if suffix:
                    segments.append(TranscriptSegment(start=start, end=end, text=suffix))
                    prev_lines = lines
                    continue

        segments.append(TranscriptSegment(start=start, end=end, text=joined))
        prev_lines = lines

    return segments


def _parse_vtt(text: str) -> list[TranscriptSegment]:
    blocks = re.split(r"\r?\n\s*\r?\n", text.lstrip("\ufeff"))
    cues: list[tuple[float, float, list[str]]] = []
    for block in blocks:
        raw_lines = [line for line in block.splitlines() if line.strip() != ""]
        if not raw_lines:
            continue
        header = raw_lines[0].strip().upper()
        if header.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        range_idx: int | None = None
        range_match: re.Match[str] | None = None
        for idx, line in enumerate(raw_lines):
            match = _CUE_RANGE_RE.match(line)
            if match:
                range_idx = idx
                range_match = match
                break
        if range_idx is None or range_match is None:
            continue
        start = _parse_timecode(range_match.group("start"))
        end = _parse_timecode(range_match.group("end"))
        body = "\n".join(raw_lines[range_idx + 1 :])
        lines = _clean_caption_lines(body)
        if lines:
            cues.append((start, end, lines))
    return _collapse_rolling(cues)


def _parse_srt(text: str) -> list[TranscriptSegment]:
    blocks = re.split(r"\r?\n\s*\r?\n", text.lstrip("\ufeff"))
    cues: list[tuple[float, float, list[str]]] = []
    for block in blocks:
        raw_lines = [line for line in block.splitlines() if line.strip() != ""]
        if not raw_lines:
            continue
        range_idx: int | None = None
        range_match: re.Match[str] | None = None
        for idx, line in enumerate(raw_lines[:2]):
            match = _CUE_RANGE_RE.match(line)
            if match:
                range_idx = idx
                range_match = match
                break
        if range_idx is None or range_match is None:
            continue
        start = _parse_timecode(range_match.group("start"))
        end = _parse_timecode(range_match.group("end"))
        body = "\n".join(raw_lines[range_idx + 1 :])
        lines = _clean_caption_lines(body)
        if lines:
            cues.append((start, end, lines))
    return _collapse_rolling(cues)


def _parse_json3(text: str) -> list[TranscriptSegment]:
    try:
        data = json.loads(text.lstrip("\ufeff"))
    except json.JSONDecodeError as exc:
        raise VideoSenseError("Invalid json3 subtitle payload") from exc
    if not isinstance(data, dict):
        raise VideoSenseError("Invalid json3 subtitle payload: expected JSON object")

    events = data.get("events")
    if not isinstance(events, list):
        return []

    raw_events: list[tuple[float, float | None, list[str]]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        segs = event.get("segs")
        if not isinstance(segs, list):
            continue
        raw_text = "".join(str(seg.get("utf8", "")) for seg in segs if isinstance(seg, dict))
        lines = _clean_caption_lines(raw_text)
        if not lines:
            continue
        start_ms = event.get("tStartMs")
        if start_ms is None:
            continue
        start = max(0.0, float(start_ms) / 1000.0)
        dur_ms = event.get("dDurationMs")
        end = start + max(0.0, float(dur_ms) / 1000.0) if dur_ms is not None else None
        raw_events.append((start, end, lines))

    cues: list[tuple[float, float, list[str]]] = []
    for idx, (start, end, lines) in enumerate(raw_events):
        if end is None:
            has_next = idx + 1 < len(raw_events) and raw_events[idx + 1][0] > start
            end = raw_events[idx + 1][0] if has_next else start
        cues.append((start, end, lines))
    return _collapse_rolling(cues)


def parse_subtitles(text: str, fmt: SubtitleFormat) -> list[TranscriptSegment]:
    """Parse VTT, SRT, or YouTube json3 subtitles into normalized segments."""
    if fmt == "vtt":
        return _parse_vtt(text)
    if fmt == "srt":
        return _parse_srt(text)
    if fmt == "json3":
        return _parse_json3(text)
    raise VideoSenseError(f"Unsupported subtitle format: {fmt!r}")


def _faster_whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def has_backend() -> bool:
    """Return True if local faster-whisper or a cloud Whisper API key is configured."""
    return _faster_whisper_available() or _cloud_provider() is not None


def _exception_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(f"{type(cur).__name__}: {cur}")
        cur = cur.__cause__ or cur.__context__
    return " | ".join(parts)


def _is_cuda_error(exc: BaseException) -> bool:
    lowered = _exception_chain_text(exc).lower()
    if any(marker in lowered for marker in _CUDA_ERROR_MARKERS):
        return True
    return "float16" in lowered and "not support" in lowered


def _resolve_whisper_device(raw: str | None = None) -> WhisperDevice:
    source = raw if raw is not None else os.environ.get("VIDEO_SENSE_WHISPER_DEVICE")
    value = (source or "auto").strip().lower()
    if value not in {"auto", "cpu", "cuda"}:
        raise VideoSenseError(f"Invalid VIDEO_SENSE_WHISPER_DEVICE={source!r}: expected 'auto', 'cpu', or 'cuda'.")
    return value  # type: ignore[return-value]


def _resolve_timeout(env_name: str, default: float) -> float:
    raw = os.environ.get(env_name)
    if not raw or not raw.strip():
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise VideoSenseError(f"Invalid {env_name}={raw!r}: expected a positive number of seconds.") from exc
    if val <= 0:
        raise VideoSenseError(f"Invalid {env_name}={raw!r}: must be > 0.")
    return val


def _get_download_model_fn() -> Callable[..., str] | None:
    fw_mod = sys.modules.get("faster_whisper")
    if fw_mod is not None and not hasattr(fw_mod, "__path__"):
        return getattr(fw_mod, "download_model", None)
    try:
        from faster_whisper.utils import download_model
    except ImportError:
        return None
    return download_model


async def _ensure_whisper_model(
    model_name: str,
    *,
    download_timeout: float,
    on_progress: ProgressCallback | None = None,
) -> str:
    if os.path.isdir(model_name):
        return model_name
    download_fn = _get_download_model_fn()
    if download_fn is None:
        return model_name

    def _lookup_local() -> str | None:
        try:
            return str(download_fn(model_name, local_files_only=True))
        except ValueError:
            raise
        except Exception:
            return None

    try:
        local_path = await asyncio.to_thread(_lookup_local)
    except ValueError as exc:
        raise VideoSenseError(f"Invalid Whisper model {model_name!r}: {str(exc)[:300]}") from None

    if local_path is not None:
        return local_path

    if on_progress is not None:
        await on_progress(f"Downloading Whisper model ({model_name})")
    try:
        downloaded = await asyncio.wait_for(
            asyncio.to_thread(download_fn, model_name),
            timeout=download_timeout,
        )
    except asyncio.TimeoutError:
        raise VideoSenseError(
            f"Whisper model download ({model_name}) timed out after {download_timeout:.0f}s."
        ) from None
    except VideoSenseError:
        raise
    except Exception as exc:
        raise VideoSenseError(
            f"Whisper model download ({model_name}) failed ({type(exc).__name__}): {str(exc)[:300]}"
        ) from None
    return str(downloaded)


def _get_whisper_model(
    model_name: str,
    device: str,
    compute_type: str,
    *,
    model_path: str | None = None,
) -> Any:
    key = (model_name, device, compute_type)
    with _WHISPER_LOCK:
        cached = _WHISPER_MODELS.get(key)
    if cached is not None:
        return cached
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise VideoSenseError(
            "Local transcription requires faster-whisper: pip install 'video-sense-mcp[whisper]'"
        ) from exc
    model = WhisperModel(model_path or model_name, device=device, compute_type=compute_type)
    with _WHISPER_LOCK:
        _WHISPER_MODELS[key] = model
    return model


def _evict_whisper_model(model_name: str, device: str, compute_type: str) -> None:
    with _WHISPER_LOCK:
        _WHISPER_MODELS.pop((model_name, device, compute_type), None)


def _record_cuda_fallback(reason: str) -> None:
    global _CUDA_FALLBACK_REASON
    with _WHISPER_LOCK:
        if _CUDA_FALLBACK_REASON is None:
            _CUDA_FALLBACK_REASON = reason
            logger.warning(
                "Whisper GPU/CUDA initialization failed (%s); falling back to CPU (compute_type=int8).",
                reason,
            )


_NO_AUDIO_MARKERS = (
    "does not contain any stream",
    "matches no streams",
)


class _NoAudioStreamError(Exception):
    """Internal signal that a media file contains no audio stream."""


def _pcm_f32le_to_array(raw: bytes) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise VideoSenseError(
            "Local transcription requires faster-whisper (and numpy): pip install 'video-sense-mcp[whisper]'"
        ) from exc
    usable = len(raw) - (len(raw) % 4)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw[:usable], dtype="<f4").astype(np.float32, copy=True)


async def _decode_audio_pcm_f32le(audio: Path) -> bytes:
    """Decode any audio/video container to 16 kHz mono f32le PCM via ffmpeg (bypasses PyAV)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise VideoSenseError(
            "ffmpeg was not found on PATH (required for local transcription). "
            "Install ffmpeg: brew install ffmpeg / sudo apt install ffmpeg / winget install Gyan.FFmpeg"
        )
    try:
        raw, _ = await _run_cmd(
            [
                ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(audio),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ],
            timeout=FFMPEG_AUDIO_TIMEOUT,
        )
    except VideoSenseError as exc:
        msg = str(exc).lower()
        if any(marker in msg for marker in _NO_AUDIO_MARKERS):
            raise _NoAudioStreamError() from None
        raise
    return raw


def _run_whisper_once(
    model_name: str,
    model_path: str | None,
    device: str,
    compute_type: str,
    audio_array: Any,
    language: str | None,
) -> TranscriptResult:
    model = _get_whisper_model(model_name, device, compute_type, model_path=model_path)
    raw_segments, info = model.transcribe(audio_array, language=language, vad_filter=True)
    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        cleaned = _WHITESPACE_RE.sub(" ", str(seg.text)).strip()
        if cleaned:
            segments.append(TranscriptSegment(start=float(seg.start), end=float(seg.end), text=cleaned))
    detected_lang = getattr(info, "language", None) or language
    return TranscriptResult(segments=segments, source="whisper-local", language=detected_lang)


def _run_local_whisper_sync(
    pcm_f32le: bytes,
    language: str | None,
    *,
    model_name: str | None = None,
    model_path: str | None = None,
) -> TranscriptResult:
    audio_array = _pcm_f32le_to_array(pcm_f32le)
    if len(audio_array) == 0:
        return TranscriptResult(segments=[], source="whisper-local", language=language)
    resolved_model = model_name or os.environ.get("VIDEO_SENSE_WHISPER_MODEL") or DEFAULT_LOCAL_MODEL
    requested_device = _resolve_whisper_device()
    env_compute = (os.environ.get("VIDEO_SENSE_WHISPER_COMPUTE_TYPE") or "").strip() or None

    if requested_device == "cpu":
        device = "cpu"
        compute_type = env_compute or "int8"
    elif requested_device == "auto":
        with _WHISPER_LOCK:
            already_fallen_back = _CUDA_FALLBACK_REASON is not None
        if already_fallen_back:
            device = "cpu"
            compute_type = "int8" if env_compute in {None, "default"} else env_compute
        else:
            device = "auto"
            compute_type = env_compute or "default"
    else:
        device = "cuda"
        compute_type = env_compute or "default"

    try:
        return _run_whisper_once(resolved_model, model_path, device, compute_type, audio_array, language)
    except VideoSenseError:
        raise
    except Exception as exc:
        if requested_device == "auto" and device != "cpu" and _is_cuda_error(exc):
            _evict_whisper_model(resolved_model, device, compute_type)
            reason = f"{type(exc).__name__}: {str(exc)[:200]}"
            _record_cuda_fallback(reason)
            try:
                return _run_whisper_once(resolved_model, model_path, "cpu", "int8", audio_array, language)
            except VideoSenseError:
                raise
            except Exception as cpu_exc:
                raise VideoSenseError(
                    f"Local Whisper CPU fallback failed ({type(cpu_exc).__name__}): {str(cpu_exc)[:300]}"
                ) from None
        if requested_device == "cuda" and _is_cuda_error(exc):
            _evict_whisper_model(resolved_model, device, compute_type)
            raise VideoSenseError(
                f"Local Whisper CUDA failed ({type(exc).__name__}: {str(exc)[:200]}). "
                "Install CUDA 12 libraries (nvidia-cublas-cu12 / nvidia-cudnn-cu12) or set "
                "VIDEO_SENSE_WHISPER_DEVICE=auto or cpu."
            ) from None
        raise VideoSenseError(f"Local Whisper transcription failed ({type(exc).__name__}): {str(exc)[:300]}") from None


async def _transcribe_local(
    audio: Path,
    language: str | None,
    *,
    on_progress: ProgressCallback | None = None,
) -> TranscriptResult:
    if not _faster_whisper_available():
        raise VideoSenseError("Local transcription requires faster-whisper: pip install 'video-sense-mcp[whisper]'")
    _resolve_whisper_device()
    model_name = os.environ.get("VIDEO_SENSE_WHISPER_MODEL") or DEFAULT_LOCAL_MODEL
    download_timeout = _resolve_timeout("VIDEO_SENSE_MODEL_DOWNLOAD_TIMEOUT", MODEL_DOWNLOAD_TIMEOUT)
    transcribe_timeout = _resolve_timeout("VIDEO_SENSE_TRANSCRIBE_TIMEOUT", WHISPER_TRANSCRIBE_TIMEOUT)

    if on_progress is not None:
        await on_progress("Decoding audio")
    try:
        pcm = await _decode_audio_pcm_f32le(audio)
    except _NoAudioStreamError:
        return TranscriptResult(segments=[], source="none", language=None)

    model_path = await _ensure_whisper_model(
        model_name,
        download_timeout=download_timeout,
        on_progress=on_progress,
    )

    if on_progress is not None:
        await on_progress("Transcribing audio with Whisper")
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _run_local_whisper_sync,
                pcm,
                language,
                model_name=model_name,
                model_path=model_path,
            ),
            timeout=transcribe_timeout,
        )
    except asyncio.TimeoutError:
        raise VideoSenseError(f"Local Whisper transcription timed out after {transcribe_timeout:.0f}s.") from None


def _cloud_provider() -> tuple[str, str, str, str] | None:
    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        model = os.environ.get("VIDEO_SENSE_CLOUD_WHISPER_MODEL") or DEFAULT_GROQ_MODEL
        return ("groq", GROQ_TRANSCRIBE_URL, groq_key, model)
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        model = os.environ.get("VIDEO_SENSE_CLOUD_WHISPER_MODEL") or DEFAULT_OPENAI_MODEL
        return ("openai", OPENAI_TRANSCRIBE_URL, openai_key, model)
    return None


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=5.0)


async def _run_cmd(args: list[str], *, timeout: float) -> tuple[bytes, bytes]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise VideoSenseError(f"Required executable not found on PATH: {args[0]}") from exc
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await _terminate_process(proc)
        raise VideoSenseError(f"{Path(args[0]).name} timed out after {timeout:.0f}s") from None
    except asyncio.CancelledError:
        await _terminate_process(proc)
        raise
    if proc.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise VideoSenseError(f"{Path(args[0]).name} failed (exit {proc.returncode}): {detail}")
    return stdout, stderr


async def _probe_audio_duration(path: Path) -> float:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return 0.0
    stdout, _ = await _run_cmd(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        timeout=30.0,
    )
    try:
        return max(0.0, float(stdout.decode("utf-8", errors="replace").strip()))
    except ValueError:
        return 0.0


async def _chunk_audio_for_cloud(audio: Path, tmp_dir: Path) -> list[tuple[Path, float]]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise VideoSenseError("ffmpeg is required to transcode/chunk audio larger than 24 MB")
    pattern = str(tmp_dir / "chunk_%04d.mp3")
    try:
        await _run_cmd(
            [
                ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(audio),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "32k",
                "-f",
                "segment",
                "-segment_time",
                str(CLOUD_CHUNK_SECONDS),
                pattern,
            ],
            timeout=FFMPEG_AUDIO_TIMEOUT,
        )
    except VideoSenseError as exc:
        if any(marker in str(exc).lower() for marker in _NO_AUDIO_MARKERS):
            raise _NoAudioStreamError() from None
        raise
    chunks = sorted(tmp_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise VideoSenseError(f"ffmpeg produced no audio chunks from {audio.name}")
    result: list[tuple[Path, float]] = []
    offset = 0.0
    for chunk in chunks:
        result.append((chunk, offset))
        dur = await _probe_audio_duration(chunk)
        offset += dur if dur > 0.0 else float(CLOUD_CHUNK_SECONDS)
    return result


async def _transcribe_cloud(
    audio: Path,
    *,
    language: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    on_progress: ProgressCallback | None = None,
) -> TranscriptResult:
    provider = _cloud_provider()
    if provider is None:
        raise VideoSenseError("Cloud transcription requires GROQ_API_KEY or OPENAI_API_KEY.")

    provider_name, url, api_key, model = provider
    needs_chunking = audio.stat().st_size > CLOUD_MAX_BYTES or audio.suffix.lower() not in CLOUD_AUDIO_EXTENSIONS

    segments: list[TranscriptSegment] = []
    detected_language = language

    async def post_chunk(
        client: httpx.AsyncClient,
        chunk_path: Path,
        offset: float,
    ) -> None:
        nonlocal detected_language
        data: dict[str, Any] = {
            "model": model,
            "response_format": "verbose_json",
            "timestamp_granularities[]": "segment",
        }
        if language:
            data["language"] = language

        raw_bytes = await asyncio.to_thread(chunk_path.read_bytes)
        files = {"file": (chunk_path.name, raw_bytes, "audio/mpeg")}
        headers = {"Authorization": f"Bearer {api_key}"}

        try:
            response = await client.post(url, data=data, files=files, headers=headers)
        except httpx.HTTPError as exc:
            raise VideoSenseError(
                f"Cloud transcription ({provider_name}) request failed: {type(exc).__name__}"
            ) from None

        if response.status_code >= 400:
            raise VideoSenseError(f"Cloud transcription ({provider_name}) returned HTTP {response.status_code}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise VideoSenseError(f"Cloud transcription ({provider_name}) returned invalid JSON") from exc

        if not detected_language and isinstance(payload.get("language"), str):
            detected_language = payload["language"]

        raw_segs = payload.get("segments")
        if isinstance(raw_segs, list) and raw_segs:
            for seg in raw_segs:
                if not isinstance(seg, dict):
                    continue
                cleaned = _WHITESPACE_RE.sub(" ", str(seg.get("text", ""))).strip()
                if not cleaned:
                    continue
                raw_start = seg.get("start")
                seg_start = offset + float(raw_start if raw_start is not None else 0.0)
                raw_end = seg.get("end")
                seg_end = offset + float(raw_end if raw_end is not None else (raw_start or 0.0))
                segments.append(TranscriptSegment(start=seg_start, end=max(seg_end, seg_start), text=cleaned))
        else:
            full_text = _WHITESPACE_RE.sub(" ", str(payload.get("text", ""))).strip()
            if full_text:
                dur = float(payload.get("duration") or 0.0)
                segments.append(TranscriptSegment(start=offset, end=offset + max(dur, 0.0), text=full_text))

    async def execute(client: httpx.AsyncClient) -> None:
        if needs_chunking:
            if on_progress is not None:
                await on_progress(f"Chunking audio for cloud Whisper ({provider_name})")
            with tempfile.TemporaryDirectory(prefix="video_sense_audio_") as tmp:
                chunks = await _chunk_audio_for_cloud(audio, Path(tmp))
                for idx, (chunk_path, offset) in enumerate(chunks, 1):
                    if on_progress is not None:
                        await on_progress(f"Transcribing audio chunk {idx}/{len(chunks)} ({provider_name})")
                    await post_chunk(client, chunk_path, offset)
        else:
            if on_progress is not None:
                await on_progress(f"Transcribing audio ({provider_name})")
            await post_chunk(client, audio, 0.0)

    try:
        if http_client is not None:
            await execute(http_client)
        else:
            async with httpx.AsyncClient(timeout=CLOUD_HTTP_TIMEOUT) as client:
                await execute(client)
    except _NoAudioStreamError:
        return TranscriptResult(segments=[], source="none", language=None)

    return TranscriptResult(segments=segments, source="whisper-cloud", language=detected_language)


async def transcribe(
    audio: Path,
    *,
    language: str | None = None,
    backend: TranscribeBackend = "auto",
    on_progress: ProgressCallback | None = None,
) -> TranscriptResult | None:
    """Transcribe an audio/video file using local faster-whisper or cloud Whisper."""
    if not audio.is_file():
        raise VideoSenseError(f"Audio file not found: {audio}")

    if backend == "local":
        return await _transcribe_local(audio, language, on_progress=on_progress)
    if backend == "cloud":
        return await _transcribe_cloud(audio, language=language, on_progress=on_progress)
    if backend != "auto":
        raise VideoSenseError(f"Unsupported transcription backend: {backend!r}")

    if _faster_whisper_available():
        return await _transcribe_local(audio, language, on_progress=on_progress)
    if _cloud_provider() is not None:
        return await _transcribe_cloud(audio, language=language, on_progress=on_progress)
    return None


def _merge_windows(windows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not windows:
        return []
    ordered = sorted(windows)
    merged: list[tuple[float, float]] = [ordered[0]]
    for w_start, w_end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if w_start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, w_end))
        else:
            merged.append((w_start, w_end))
    return merged


def select_segments(
    segments: list[TranscriptSegment],
    *,
    start: float | None = None,
    end: float | None = None,
    query: str | None = None,
    max_chars: int = 24000,
) -> tuple[list[TranscriptSegment], bool, float | None]:
    """Filter segments by time/query and budget to max_chars with pagination cursor."""
    if max_chars < 1:
        raise VideoSenseError("max_chars must be >= 1")
    if start is not None and end is not None and end < start:
        raise VideoSenseError("end timestamp must be >= start timestamp")

    filtered: list[TranscriptSegment] = []
    for seg in segments:
        if start is not None:
            if seg.end > seg.start:
                if seg.end <= start:
                    continue
            elif seg.start < start:
                continue
        if end is not None and seg.start > end:
            continue
        filtered.append(seg)

    if query and query.strip():
        needle = query.strip().lower()
        matches = [seg for seg in filtered if needle in seg.text.lower()]
        if not matches:
            terms = [t for t in _WORD_RE.findall(needle) if len(t) >= 2]
            if len(terms) > 1:
                matches = [seg for seg in filtered if all(t in seg.text.lower() for t in terms)]
        if not matches:
            return ([], False, None)
        windows = _merge_windows(
            [(max(0.0, seg.start - QUERY_CONTEXT_SECONDS), seg.end + QUERY_CONTEXT_SECONDS) for seg in matches]
        )
        filtered = [
            seg for seg in filtered if any(seg.end >= w_start and seg.start <= w_end for w_start, w_end in windows)
        ]

    selected: list[TranscriptSegment] = []
    used_chars = 0
    for seg in filtered:
        addition = len(seg.text) + (1 if selected else 0)
        if selected and used_chars + addition > max_chars:
            return (selected, True, seg.start)
        selected.append(seg)
        used_chars += addition

    return (selected, False, None)


def keyword_timestamps(
    segments: list[TranscriptSegment],
    question: str,
    limit: int,
) -> list[float]:
    """Select well-spaced timestamps of transcript segments matching question keywords."""
    if limit <= 0 or not segments or not question.strip():
        return []

    keywords = [w for w in _WORD_RE.findall(question.lower()) if len(w) >= 2 and w not in _STOPWORDS]
    if not keywords:
        return []
    kw_set = set(keywords)

    scored: list[tuple[int, int, float]] = []
    for seg in segments:
        text_lower = seg.text.lower()
        words = set(_WORD_RE.findall(text_lower))
        distinct_hits = sum(1 for kw in kw_set if kw in words or (len(kw) >= 4 and kw in text_lower))
        if distinct_hits == 0:
            continue
        total_hits = sum(text_lower.count(kw) for kw in kw_set)
        midpoint = (seg.start + seg.end) / 2.0
        scored.append((distinct_hits, total_hits, midpoint))

    if not scored:
        return []

    scored.sort(key=lambda entry: (-entry[0], -entry[1], entry[2]))

    span = max(0.0, segments[-1].end - segments[0].start)
    min_gap = max(2.0, span / (limit * 2.5)) if span > 0.0 else 2.0

    picked: list[float] = []
    for _, _, ts in scored:
        if len(picked) >= limit:
            break
        if all(abs(ts - existing) >= min_gap for existing in picked):
            picked.append(ts)

    return sorted(picked)
