import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from video_sense_mcp import server, transcript
from video_sense_mcp.config import Settings
from video_sense_mcp.models import TranscriptResult, TranscriptSegment


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = Settings(cache_dir=tmp_path / "cache")
    settings.cache_dir.mkdir()
    monkeypatch.setattr(server, "_settings", settings)
    return settings


@pytest.fixture
def fake_speech(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []

    async def fake_transcribe(audio: Path, **_: Any) -> TranscriptResult:
        calls.append(audio)
        return TranscriptResult(
            [
                TranscriptSegment(0.5, 3.5, "Welcome to the red section"),
                TranscriptSegment(4.5, 7.5, "Now the terminal shows a stack trace"),
                TranscriptSegment(8.5, 11.5, "Finally we deploy"),
            ],
            "whisper-local",
            "en",
        )

    monkeypatch.setattr(transcript, "transcribe", fake_transcribe)
    return calls


def _texts(result: Any) -> list[str]:
    return [c.text for c in result.content if c.type == "text"]


def _images(result: Any) -> list[Any]:
    return [c for c in result.content if c.type == "image"]


async def test_lists_five_annotated_tools() -> None:
    async with Client(server.mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"watch_video", "get_frames", "get_transcript", "video_info", "cache_clear"}
    assert tools["get_frames"].annotations.read_only_hint is True
    assert tools["cache_clear"].annotations.destructive_hint is True


async def test_video_info_local(sample_video: Path) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool("video_info", {"path": str(sample_video)})
    text = _texts(result)[0]
    assert "duration: 00:12" in text and "640x360" in text
    assert "<untrusted-metadata-" in text


async def test_get_frames_returns_images_within_budget(sample_video: Path) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool("get_frames", {"path": str(sample_video), "max_frames": 4, "resolution": 320})
    images = _images(result)
    assert 1 <= len(images) <= 4
    assert images[0].mime_type == "image/jpeg"
    header = _texts(result)[0]
    tokens = int(header.split("estimated_image_tokens: ")[1])
    assert tokens <= 8000


async def test_get_frames_timestamps_and_paths(sample_video: Path) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "get_frames",
            {"path": str(sample_video), "mode": "timestamps", "timestamps": ["0:02", 9], "return_mode": "paths"},
        )
    assert not _images(result)
    labels = [t for t in _texts(result) if "path=" in t]
    assert len(labels) == 2 and labels[0].startswith("[00:02]")
    assert all(Path(label.split("path=")[1]).is_file() for label in labels)


async def test_watch_video_storyboard_interleaves_speech(sample_video: Path, fake_speech: list[Path]) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "watch_video", {"path": str(sample_video), "question": "stack trace", "max_frames": 4}
        )
        again = await client.call_tool("get_transcript", {"path": str(sample_video), "query": "deploy"})
    kinds = [c.type for c in result.content]
    assert "image" in kinds
    first_image = kinds.index("image")
    assert any("<untrusted-speech-" in t for t in _texts(result)[first_image:])
    assert "question: stack trace" in _texts(result)[1]
    assert len(fake_speech) == 1, "second call must hit the transcript cache"
    assert "Finally we deploy" in _texts(again)[0]


async def test_transcript_without_backend_gives_hint(sample_video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def nothing(*_: Any, **__: Any) -> None:
        return None

    monkeypatch.setattr(transcript, "transcribe", nothing)
    async with Client(server.mcp) as client:
        result = await client.call_tool("get_transcript", {"path": str(sample_video)})
    assert "No transcript available" in _texts(result)[0]


async def test_url_transcript_without_backend_skips_audio_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from video_sense_mcp import sources
    from video_sense_mcp.models import MediaRef

    ref = MediaRef(key="k1", url="https://example.com/v", cache_dir=tmp_path / "k1")
    ref.cache_dir.mkdir()

    async def fake_ref(*_: Any, **__: Any) -> MediaRef:
        return ref

    async def no_subs(*_: Any, **__: Any) -> None:
        return None

    async def boom(*_: Any, **__: Any) -> Path:
        raise AssertionError("fetch_audio must not run when no STT backend is configured")

    monkeypatch.setattr(server, "_ref", fake_ref)
    monkeypatch.setattr(sources, "fetch_subtitles", no_subs)
    monkeypatch.setattr(sources, "fetch_audio", boom)
    monkeypatch.setattr(transcript, "has_backend", lambda: False)
    async with Client(server.mcp) as client:
        result = await client.call_tool("get_transcript", {"url": "https://example.com/v"})
    assert "No transcript available" in _texts(result)[0]


@pytest.mark.parametrize(
    "args, message",
    [
        ({}, "exactly one"),
        ({"url": "file:///etc/passwd"}, "http(s)"),
        ({"path": "/definitely/missing.mp4"}, "not found"),
        ({"url": "http://127.0.0.1/v.mp4"}, "non-public"),
    ],
)
async def test_errors_are_clean_text(args: dict[str, Any], message: str) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool("video_info", args)
    text = _texts(result)[0]
    assert text.startswith("Error:") and message in text


async def test_cache_clear(sample_video: Path, isolated_settings: Settings) -> None:
    async with Client(server.mcp) as client:
        uncached = _texts(await client.call_tool("cache_clear", {"path": str(sample_video), "dry_run": True}))[0]
        assert uncached.startswith("0 cache entries, would free")
        assert not any(isolated_settings.cache_dir.iterdir())
        await client.call_tool("get_frames", {"path": str(sample_video), "max_frames": 2})
        preview = _texts(await client.call_tool("cache_clear", {"all": True, "dry_run": True}))[0]
        done = _texts(await client.call_tool("cache_clear", {"all": True}))[0]
    assert preview.startswith("1 cache entries, would free")
    assert done.startswith("1 cache entries, freed")
    assert not any(isolated_settings.cache_dir.iterdir())


async def test_lang_path_traversal_and_empty_storyboard(sample_video: Path) -> None:
    async with Client(server.mcp) as client:
        res = await client.call_tool("get_transcript", {"path": str(sample_video), "lang": "../../evil"})
    assert _texts(res)[0].startswith("Error: Invalid language code")
    blocks = server._storyboard([], [TranscriptSegment(0.0, 2.0, "hello")], "images")
    assert len(blocks) == 1 and "hello" in blocks[0]


def test_doctor_has_module_handles_missing_parent_namespace() -> None:
    from video_sense_mcp.__main__ import _has_module

    assert _has_module("nonexistent_parent_pkg_xyz.submod") is False


async def test_stdio_transport_smoke(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "video_sense_mcp"],
        env={"VIDEO_SENSE_CACHE_DIR": str(tmp_path / "c"), "PATH": os.environ.get("PATH", "")},
    )
    async with Client(params) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        result = await client.call_tool("video_info", {"url": "ftp://x"})
    assert "watch_video" in names
    assert "Error:" in result.content[0].text


async def test_watch_video_returns_frames_when_transcript_fails_or_times_out(
    sample_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from video_sense_mcp.models import VideoSenseError

    async def failing_transcribe(*_: Any, **__: Any) -> None:
        raise VideoSenseError("Local Whisper transcription timed out after 300s.")

    monkeypatch.setattr(transcript, "transcribe", failing_transcribe)
    async with Client(server.mcp) as client:
        result = await client.call_tool("watch_video", {"path": str(sample_video), "max_frames": 4})

    texts = _texts(result)
    images = _images(result)
    assert len(images) >= 1
    assert not texts[0].startswith("Error:")
    assert any("transcript unavailable: Local Whisper transcription timed out after 300s." in t for t in texts)


async def test_watch_video_emits_progress_notifications_and_heartbeats(
    sample_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    events: list[tuple[float, float | None, str | None]] = []

    class FakeCtx:
        async def report_progress(
            self, progress: float, total: float | None = None, message: str | None = None
        ) -> None:
            events.append((progress, total, message))

    async def slow_transcribe(audio: Path, **kwargs: Any) -> TranscriptResult:
        on_progress = kwargs.get("on_progress")
        if on_progress is not None:
            await on_progress("Decoding audio")
            await on_progress("Transcribing audio with Whisper")
        await asyncio.sleep(0.08)
        return TranscriptResult([TranscriptSegment(0.5, 2.5, "Progress test line")], "whisper-local", "en")

    monkeypatch.setattr(server, "PROGRESS_HEARTBEAT_SECONDS", 0.02)
    monkeypatch.setattr(transcript, "transcribe", slow_transcribe)
    out = await server.watch_video(path=str(sample_video), max_frames=3, ctx=FakeCtx())  # type: ignore[arg-type]

    assert any(getattr(block, "path", None) is not None for block in out)
    values = [p for p, _, _ in events]
    assert values == sorted(values)
    messages = [msg or "" for _, _, msg in events]
    assert any("Transcribing audio" in m for m in messages)
    assert any("Extracting frames" in m for m in messages)
    assert any("Storyboard ready" in m for m in messages)
    assert any("(0s)" in m for m in messages)
