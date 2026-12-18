"""Video probing, frame extraction, perceptual deduplication, and token budgeting."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, UnidentifiedImageError

from video_sense_mcp.models import FrameItem, ProbeResult, VideoSenseError, estimate_image_tokens

logger = logging.getLogger(__name__)

FrameMode = Literal["auto", "scene", "interval", "timestamps"]
FrameReason = Literal["scene", "interval", "timestamp", "question"]

MAX_RESOLUTION = 1568
MIN_RESOLUTION = 64
MAX_FRAMES = 40
LEGIBLE_FLOOR = 384
RESOLUTION_LADDER = (1280, 1024, 768, 640, 512, 384)
EXTREME_RESOLUTION_LADDER = (256, 192, 128)
DHASH_THRESHOLD = 6
LUMA_DIFF_THRESHOLD = 25.0
DEFAULT_SCENE_THRESHOLD = 0.3
FALLBACK_SCENE_THRESHOLD = 0.15
PROBE_TIMEOUT_SECONDS = 30.0
EXTRACT_TIMEOUT_SECONDS = 45.0
SCENE_TIMEOUT_SECONDS = 120.0
EXTRACT_CONCURRENCY = 4
JPEG_QUALITY = 85

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


@dataclass
class _ExtractedFrame:
    item: FrameItem
    dhash: int
    mean_luma: float


def _install_hint(tool: str) -> str:
    return (
        f"'{tool}' was not found on PATH. Install ffmpeg:\n"
        "  macOS:   brew install ffmpeg\n"
        "  Ubuntu:  sudo apt install ffmpeg\n"
        "  Windows: winget install Gyan.FFmpeg"
    )


def _find_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise VideoSenseError(_install_hint(name))
    return path


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=5.0)


async def _run_subprocess(args: list[str], *, timeout: float) -> tuple[bytes, bytes]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise VideoSenseError(_install_hint(args[0])) from exc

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


def _parse_fps(raw: str | None) -> float | None:
    if not raw or raw in ("0/0", "N/A"):
        return None
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            num, den = float(num_s), float(den_s)
            return num / den if den > 0 and num > 0 else None
        val = float(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def _extract_rotation(stream: dict[str, object]) -> int:
    tags = stream.get("tags")
    if isinstance(tags, dict):
        rot = tags.get("rotate")
        if rot is not None:
            try:
                return round(float(str(rot)))
            except ValueError:
                pass
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in side_data:
            if isinstance(entry, dict) and "rotation" in entry:
                try:
                    return round(float(str(entry["rotation"])))
                except ValueError:
                    pass
    return 0


async def probe(video: Path) -> ProbeResult:
    """Inspect a local video file using ffprobe."""
    if not video.is_file():
        raise VideoSenseError(f"Video file not found: {video}")

    ffprobe_bin = _find_binary("ffprobe")
    stdout, _ = await _run_subprocess(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video),
        ],
        timeout=PROBE_TIMEOUT_SECONDS,
    )

    try:
        data = json.loads(stdout.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise VideoSenseError(f"Failed to parse ffprobe output for {video.name}") from exc

    streams = data.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise VideoSenseError(f"No video stream found in {video.name}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    if abs(_extract_rotation(video_stream)) % 180 == 90:
        width, height = height, width

    fmt = data.get("format") or {}
    duration = 0.0
    for candidate in (fmt.get("duration"), video_stream.get("duration")):
        if candidate is not None:
            try:
                parsed = float(candidate)
                if parsed > 0:
                    duration = parsed
                    break
            except (TypeError, ValueError):
                continue

    fps = _parse_fps(video_stream.get("avg_frame_rate")) or _parse_fps(video_stream.get("r_frame_rate"))
    return ProbeResult(duration=duration, width=width, height=height, fps=fps, has_audio=has_audio)


def _frame_path(out_dir: Path, timestamp: float, resolution: int) -> Path:
    ms = round(max(timestamp, 0.0) * 1000)
    return out_dir / f"f_{ms:09d}_r{resolution}.jpg"


def _compute_fingerprint(img: Image.Image) -> tuple[int, float]:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = gray.tobytes()
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    mean_luma = sum(pixels) / len(pixels)
    return bits, mean_luma


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _resize_long_edge(img: Image.Image, max_edge: int) -> Image.Image:
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= max_edge:
        return img
    scale = max_edge / long_edge
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _save_jpeg_atomic(img: Image.Image, dest: Path, quality: int = JPEG_QUALITY) -> tuple[int, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        rgb = img.convert("RGB")
        rgb.save(tmp, format="JPEG", quality=quality, optimize=True)
        os.replace(tmp, dest)
        return rgb.size
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _load_cached_frame(dest: Path) -> tuple[int, int, int, float] | None:
    if not dest.is_file():
        return None
    try:
        with Image.open(dest) as img:
            img.load()
            w, h = img.size
            dhash, mean_luma = _compute_fingerprint(img)
            return w, h, dhash, mean_luma
    except (OSError, UnidentifiedImageError):
        dest.unlink(missing_ok=True)
        return None


def _encode_png_bytes_to_jpeg(raw_png: bytes, dest: Path, resolution: int) -> tuple[int, int, int, float]:
    with Image.open(io.BytesIO(raw_png)) as img:
        resized = _resize_long_edge(img.convert("RGB"), resolution)
        dhash, mean_luma = _compute_fingerprint(resized)
        w, h = _save_jpeg_atomic(resized, dest)
        return w, h, dhash, mean_luma


async def _extract_single_frame(
    ffmpeg_bin: str,
    video: Path,
    out_dir: Path,
    timestamp: float,
    resolution: int,
    reason: FrameReason,
    sem: asyncio.Semaphore,
) -> _ExtractedFrame | None:
    dest = _frame_path(out_dir, timestamp, resolution)
    cached = await asyncio.to_thread(_load_cached_frame, dest)
    if cached is not None:
        w, h, dhash, mean_luma = cached
        return _ExtractedFrame(
            item=FrameItem(timestamp=timestamp, path=dest, width=w, height=h, reason=reason),
            dhash=dhash,
            mean_luma=mean_luma,
        )

    async with sem:
        cached = await asyncio.to_thread(_load_cached_frame, dest)
        if cached is not None:
            w, h, dhash, mean_luma = cached
            return _ExtractedFrame(
                item=FrameItem(timestamp=timestamp, path=dest, width=w, height=h, reason=reason),
                dhash=dhash,
                mean_luma=mean_luma,
            )

        args = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(timestamp, 0.0):.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
        stdout, _ = await _run_subprocess(args, timeout=EXTRACT_TIMEOUT_SECONDS)

        if not stdout and timestamp > 0.0:
            fallback_ts = max(0.0, timestamp - 0.5)
            fallback_args = [
                ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video),
                "-ss",
                f"{fallback_ts:.3f}",
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ]
            stdout, _ = await _run_subprocess(fallback_args, timeout=EXTRACT_TIMEOUT_SECONDS)

        if not stdout:
            logger.warning("ffmpeg returned empty image at %.3fs for %s", timestamp, video.name)
            return None

        w, h, dhash, mean_luma = await asyncio.to_thread(_encode_png_bytes_to_jpeg, stdout, dest, resolution)
        return _ExtractedFrame(
            item=FrameItem(timestamp=timestamp, path=dest, width=w, height=h, reason=reason),
            dhash=dhash,
            mean_luma=mean_luma,
        )


async def _detect_scenes(
    ffmpeg_bin: str,
    video: Path,
    win_start: float,
    win_end: float,
    threshold: float = DEFAULT_SCENE_THRESHOLD,
) -> list[float]:
    win_dur = max(0.0, win_end - win_start)
    if win_dur <= 0.0:
        return []

    args = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-ss",
        f"{win_start:.3f}",
        "-t",
        f"{win_dur:.3f}",
        "-i",
        str(video),
        "-vf",
        f"scale=320:-2,select='gt(scene,{threshold:.3f})',showinfo",
        "-fps_mode",
        "vfr",
        "-f",
        "null",
        "-",
    ]
    _, stderr = await _run_subprocess(args, timeout=SCENE_TIMEOUT_SECONDS)
    text = stderr.decode("utf-8", errors="replace")

    timestamps: list[float] = []
    for match in _PTS_TIME_RE.finditer(text):
        rel = float(match.group(1))
        ts = win_start + rel
        if win_start <= ts <= win_end and (not timestamps or ts - timestamps[-1] >= 0.5):
            timestamps.append(ts)
    return timestamps


def _interval_timestamps(win_start: float, win_end: float, count: int) -> list[float]:
    if count <= 0:
        return []
    span = win_end - win_start
    if count == 1 or span <= 0.0:
        return [win_start + span / 2.0]
    step = span / count
    return [win_start + (i + 0.5) * step for i in range(count)]


def _thin_evenly(items: list[float], limit: int) -> list[float]:
    if len(items) <= limit:
        return list(items)
    if limit <= 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (limit - 1)
    return [items[round(i * step)] for i in range(limit)]


def _dedup_timestamps(
    candidates: list[tuple[float, FrameReason]],
    min_gap: float,
) -> list[tuple[float, FrameReason]]:
    priority = {"question": 3, "timestamp": 3, "scene": 2, "interval": 1}
    ordered = sorted(candidates, key=lambda c: (c[0], -priority[c[1]]))
    result: list[tuple[float, FrameReason]] = []
    for ts, reason in ordered:
        if result and abs(ts - result[-1][0]) < min_gap:
            if priority[reason] > priority[result[-1][1]]:
                result[-1] = (ts, reason)
            continue
        result.append((ts, reason))
    return result


def _is_visual_duplicate(
    a: _ExtractedFrame,
    b: _ExtractedFrame,
    threshold: int = DHASH_THRESHOLD,
) -> bool:
    return _hamming(a.dhash, b.dhash) <= threshold and abs(a.mean_luma - b.mean_luma) < LUMA_DIFF_THRESHOLD


def _dedup_by_dhash(frames: list[_ExtractedFrame], threshold: int = DHASH_THRESHOLD) -> list[_ExtractedFrame]:
    kept: list[_ExtractedFrame] = []
    for frame in frames:
        if frame.item.reason == "question":
            kept.append(frame)
            continue
        if any(_is_visual_duplicate(frame, other, threshold) for other in kept):
            continue
        kept.append(frame)
    if not kept and frames:
        return [frames[0]]
    return kept


def _trim_to_max_frames(frames: list[_ExtractedFrame], max_frames: int) -> list[_ExtractedFrame]:
    if len(frames) <= max_frames:
        return frames
    pinned = [f for f in frames if f.item.reason == "question"]
    others = [f for f in frames if f.item.reason != "question"]
    if len(pinned) >= max_frames:
        pinned_sorted = sorted(pinned, key=lambda f: f.item.timestamp)
        idxs = _evenly_spaced_indices(len(pinned_sorted), max_frames)
        return [pinned_sorted[i] for i in idxs]
    remaining = max_frames - len(pinned)
    others_sorted = sorted(others, key=lambda f: f.item.timestamp)
    idxs = _evenly_spaced_indices(len(others_sorted), remaining)
    chosen = pinned + [others_sorted[i] for i in idxs]
    return sorted(chosen, key=lambda f: f.item.timestamp)


def _evenly_spaced_indices(total: int, count: int) -> list[int]:
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    step = (total - 1) / (count - 1)
    return [round(i * step) for i in range(count)]


def _downscale_frame_file(item: FrameItem, out_dir: Path, target_res: int) -> FrameItem:
    if max(item.width, item.height) <= target_res:
        return item
    dest = _frame_path(out_dir, item.timestamp, target_res)
    cached = _load_cached_frame(dest)
    if cached is not None:
        w, h, _, _ = cached
        return FrameItem(timestamp=item.timestamp, path=dest, width=w, height=h, reason=item.reason)
    with Image.open(item.path) as img:
        resized = _resize_long_edge(img.convert("RGB"), target_res)
        w, h = _save_jpeg_atomic(resized, dest)
    return FrameItem(timestamp=item.timestamp, path=dest, width=w, height=h, reason=item.reason)


def _drop_one_frame(items: list[FrameItem], *, allow_pinned: bool) -> list[FrameItem]:
    if len(items) <= 1:
        return items
    removable = [i for i, f in enumerate(items) if allow_pinned or f.reason != "question"]
    if not removable:
        return items

    def neighbor_span(idx: int) -> float:
        left = items[idx].timestamp - items[idx - 1].timestamp if idx > 0 else float("inf")
        right = items[idx + 1].timestamp - items[idx].timestamp if idx + 1 < len(items) else float("inf")
        return min(left, right)

    drop_idx = min(removable, key=neighbor_span)
    return [f for i, f in enumerate(items) if i != drop_idx]


def _projected_tokens(item: FrameItem, target_res: int) -> int:
    long_edge = max(item.width, item.height)
    if long_edge <= target_res:
        return item.estimated_tokens
    scale = target_res / long_edge
    new_w = max(1, round(item.width * scale))
    new_h = max(1, round(item.height * scale))
    return estimate_image_tokens(new_w, new_h)


async def _enforce_token_budget(
    items: list[FrameItem],
    out_dir: Path,
    max_image_tokens: int,
) -> list[FrameItem]:
    if not items:
        return items

    originals = sorted(items, key=lambda f: f.timestamp)
    current = list(originals)

    def total_tokens(frames: list[FrameItem]) -> int:
        return sum(f.estimated_tokens for f in frames)

    if total_tokens(current) <= max_image_tokens:
        return current

    current_max_edge = max(max(f.width, f.height) for f in originals)
    ladder = [res for res in RESOLUTION_LADDER if res < current_max_edge]
    chosen_res: int | None = None
    for target_res in ladder:
        chosen_res = target_res
        if sum(_projected_tokens(f, target_res) for f in originals) <= max_image_tokens:
            break

    if chosen_res is not None:
        current = await asyncio.to_thread(
            lambda res=chosen_res, frames=originals: [_downscale_frame_file(f, out_dir, res) for f in frames]
        )
        # In case rounding pushed actual JPEG dimensions slightly above projection, try lower legible steps.
        for target_res in ladder:
            if total_tokens(current) <= max_image_tokens:
                return current
            if target_res >= chosen_res:
                continue
            current = await asyncio.to_thread(
                lambda res=target_res, frames=originals: [_downscale_frame_file(f, out_dir, res) for f in frames]
            )
        if total_tokens(current) <= max_image_tokens:
            return current

    while total_tokens(current) > max_image_tokens and len(current) > 1:
        next_items = _drop_one_frame(current, allow_pinned=False)
        if len(next_items) == len(current):
            break
        current = next_items

    while total_tokens(current) > max_image_tokens and len(current) > 1:
        current = _drop_one_frame(current, allow_pinned=True)

    if total_tokens(current) > max_image_tokens:
        orig_by_ts = {f.timestamp: f for f in originals}
        sources = [orig_by_ts.get(f.timestamp, f) for f in current]
        chosen_extreme: int | None = None
        for target_res in EXTREME_RESOLUTION_LADDER:
            chosen_extreme = target_res
            if sum(_projected_tokens(f, target_res) for f in sources) <= max_image_tokens:
                break
        if chosen_extreme is not None:
            current = await asyncio.to_thread(
                lambda res=chosen_extreme, frames=sources: [_downscale_frame_file(f, out_dir, res) for f in frames]
            )
            for target_res in EXTREME_RESOLUTION_LADDER:
                if total_tokens(current) <= max_image_tokens:
                    break
                if target_res >= chosen_extreme:
                    continue
                current = await asyncio.to_thread(
                    lambda res=target_res, frames=sources: [_downscale_frame_file(f, out_dir, res) for f in frames]
                )

    return current


async def extract_frames(
    video: Path,
    out_dir: Path,
    probe: ProbeResult,
    *,
    mode: FrameMode = "auto",
    timestamps: list[float] | None = None,
    pinned: list[float] | None = None,
    start: float | None = None,
    end: float | None = None,
    max_frames: int = 8,
    resolution: int = 768,
    max_image_tokens: int = 8000,
) -> list[FrameItem]:
    """Extract, deduplicate, and token-budget JPEG frames from a video."""
    if not video.is_file():
        raise VideoSenseError(f"Video file not found: {video}")
    if max_frames < 1:
        raise VideoSenseError("max_frames must be >= 1")
    if resolution < MIN_RESOLUTION:
        raise VideoSenseError(f"resolution must be >= {MIN_RESOLUTION}")
    if max_image_tokens < 1:
        raise VideoSenseError("max_image_tokens must be >= 1")

    max_frames = min(max_frames, MAX_FRAMES)
    resolution = min(resolution, MAX_RESOLUTION)

    duration = max(probe.duration, 0.0)
    win_start = max(0.0, start if start is not None else 0.0)
    if duration > 0.0:
        win_start = min(win_start, duration)
        win_end = min(duration, end if end is not None else duration)
    else:
        win_end = max(win_start, end if end is not None else win_start)

    if win_end < win_start:
        raise VideoSenseError("end timestamp must be >= start timestamp")

    def clamp_ts(ts: float) -> float:
        safe_end = max(duration - 0.05, 0.0) if duration > 0.0 else ts
        return min(max(ts, 0.0), safe_end)

    ffmpeg_bin = _find_binary("ffmpeg")
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(EXTRACT_CONCURRENCY)

    pinned_candidates: list[tuple[float, FrameReason]] = []
    if pinned:
        raw_pinned = [
            clamp_ts(t) for t in pinned if (start is None or t >= win_start) and (end is None or t <= win_end)
        ]
        pinned_candidates = _dedup_timestamps([(t, "question") for t in raw_pinned], min_gap=0.25)
        if len(pinned_candidates) > max_frames:
            idxs = _evenly_spaced_indices(len(pinned_candidates), max_frames)
            pinned_candidates = [pinned_candidates[i] for i in idxs]

    async def run_batch(cands: list[tuple[float, FrameReason]]) -> list[_ExtractedFrame]:
        tasks = [_extract_single_frame(ffmpeg_bin, video, out_dir, ts, resolution, reason, sem) for ts, reason in cands]
        results = await asyncio.gather(*tasks)
        return [r for r in results if r is not None]

    if mode == "timestamps":
        if not timestamps:
            raise VideoSenseError("timestamps must be provided when mode='timestamps'")
        raw_ts: list[tuple[float, FrameReason]] = [(clamp_ts(t), "timestamp") for t in timestamps]
        cands = _dedup_timestamps(raw_ts, min_gap=0.05)[:max_frames]
        extracted = await run_batch(cands)
        items = [f.item for f in extracted]
        return await _enforce_token_budget(items, out_dir, max_image_tokens)

    if mode == "interval":
        remaining = max(0, max_frames - len(pinned_candidates))
        interval_pts = [clamp_ts(t) for t in _interval_timestamps(win_start, win_end, remaining)]
        cands = _dedup_timestamps(
            pinned_candidates + [(t, "interval") for t in interval_pts],
            min_gap=0.25,
        )[:max_frames]
        extracted = await run_batch(cands)
        items = [f.item for f in extracted]
        return await _enforce_token_budget(items, out_dir, max_image_tokens)

    if mode not in ("auto", "scene"):
        raise VideoSenseError(f"Unsupported frame mode: {mode!r}")

    scene_ts = await _detect_scenes(ffmpeg_bin, video, win_start, win_end, DEFAULT_SCENE_THRESHOLD)
    if not scene_ts:
        scene_ts = await _detect_scenes(ffmpeg_bin, video, win_start, win_end, FALLBACK_SCENE_THRESHOLD)

    span = max(0.0, win_end - win_start)
    opening_ts = clamp_ts(win_start + min(0.5, span * 0.02))
    scene_pool_cap = max(max_frames * 2, 16)
    scene_cands: list[tuple[float, FrameReason]] = [(opening_ts, "scene")]
    scene_cands.extend((clamp_ts(t), "scene") for t in _thin_evenly(scene_ts, scene_pool_cap))

    initial_cands = _dedup_timestamps(pinned_candidates + scene_cands, min_gap=0.4)

    extracted = await run_batch(initial_cands)
    kept = _dedup_by_dhash(extracted)

    if mode == "auto" and len(kept) < max_frames:
        fill_count = max_frames
        interval_pts = [clamp_ts(t) for t in _interval_timestamps(win_start, win_end, fill_count)]
        min_fill_gap = max(0.4, (win_end - win_start) / (max_frames * 3.0)) if win_end > win_start else 0.4
        existing_ts = [f.item.timestamp for f in kept]
        fill_cands: list[tuple[float, FrameReason]] = [
            (t, "interval") for t in interval_pts if all(abs(t - et) >= min_fill_gap for et in existing_ts)
        ]
        if fill_cands:
            fill_frames = await run_batch(fill_cands)
            for candidate in fill_frames:
                if len(kept) >= max_frames:
                    break
                if any(_is_visual_duplicate(candidate, other) for other in kept):
                    continue
                kept.append(candidate)

    kept = _trim_to_max_frames(kept, max_frames)
    items = [f.item for f in kept]
    return await _enforce_token_budget(items, out_dir, max_image_tokens)
