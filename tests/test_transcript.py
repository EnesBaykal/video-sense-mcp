"""Offline unit tests for transcript.py."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from video_sense_mcp import transcript
from video_sense_mcp.models import TranscriptSegment, VideoSenseError


def test_parse_vtt_collapses_rolling_duplicates_and_strips_tags(sample_vtt: str) -> None:
    segs = transcript.parse_subtitles(sample_vtt, "vtt")
    texts = [s.text for s in segs]
    assert texts == [
        "Welcome to FastAPI & Docker",
        "Today we fix the database migration",
        "Run pytest > check logs",
    ]
    assert segs[0].start == pytest.approx(0.5)
    assert segs[0].end == pytest.approx(2.52)
    assert segs[1].start == pytest.approx(2.52)
    assert segs[2].end == pytest.approx(7.5)


def test_parse_srt_strips_bom_and_tags(sample_srt: str) -> None:
    segs = transcript.parse_subtitles(sample_srt, "srt")
    assert len(segs) == 2
    assert segs[0].text == "Hello from SRT second line here"
    assert segs[0].start == pytest.approx(1.0)
    assert segs[0].end == pytest.approx(3.5)
    assert segs[1].text == "Deploying to production & verifying"
    assert segs[1].end == pytest.approx(6.25)


def test_parse_json3_and_invalid_payload(sample_json3: str) -> None:
    segs = transcript.parse_subtitles(sample_json3, "json3")
    assert [s.text for s in segs] == [
        "First segment text",
        "Second segment without duration",
        "Final wrap up",
    ]
    assert segs[1].start == pytest.approx(4.0)
    assert segs[1].end == pytest.approx(7.5)

    with pytest.raises(VideoSenseError, match="json3"):
        transcript.parse_subtitles("{not json", "json3")


def test_select_segments_pagination_has_no_boundary_duplication() -> None:
    segs = [
        TranscriptSegment(0.0, 5.0, "Alpha segment text"),
        TranscriptSegment(5.0, 10.0, "Bravo segment text"),
        TranscriptSegment(10.0, 15.0, "Charlie segment text"),
    ]
    page1, trunc1, next1 = transcript.select_segments(segs, max_chars=25)
    assert [s.text for s in page1] == ["Alpha segment text"]
    assert trunc1 is True
    assert next1 == pytest.approx(5.0)

    page2, trunc2, next2 = transcript.select_segments(segs, start=next1, max_chars=25)
    assert [s.text for s in page2] == ["Bravo segment text"]
    assert trunc2 is True
    assert next2 == pytest.approx(10.0)

    page3, trunc3, next3 = transcript.select_segments(segs, start=next2, max_chars=50)
    assert [s.text for s in page3] == ["Charlie segment text"]
    assert trunc3 is False
    assert next3 is None


def test_select_segments_query_context_and_merging() -> None:
    segs = [
        TranscriptSegment(0.0, 5.0, "Intro greeting"),
        TranscriptSegment(100.0, 105.0, "Before kubernetes setup"),
        TranscriptSegment(115.0, 120.0, "Configuring Kubernetes ingress rules"),
        TranscriptSegment(135.0, 140.0, "After kubernetes setup"),
        TranscriptSegment(300.0, 305.0, "Unrelated closing remarks"),
    ]
    selected, truncated, next_start = transcript.select_segments(segs, query="kubernetes ingress")
    assert truncated is False
    assert next_start is None
    assert [s.start for s in selected] == [100.0, 115.0, 135.0]

    empty, trunc_empty, next_empty = transcript.select_segments(segs, query="nonexistent")
    assert empty == []
    assert trunc_empty is False
    assert next_empty is None


def test_select_segments_oversized_single_segment_makes_progress() -> None:
    segs = [
        TranscriptSegment(0.0, 5.0, "x" * 100),
        TranscriptSegment(5.0, 10.0, "short tail"),
    ]
    selected, truncated, next_start = transcript.select_segments(segs, max_chars=20)
    assert len(selected) == 1
    assert truncated is True
    assert next_start == pytest.approx(5.0)


def test_keyword_timestamps_ranks_and_spaces_pins() -> None:
    segs = [
        TranscriptSegment(0.0, 2.0, "Welcome everyone to this tutorial"),
        TranscriptSegment(10.0, 11.0, "Here is the redis cache config"),
        TranscriptSegment(11.2, 12.0, "We tune redis cache eviction policy"),
        TranscriptSegment(12.2, 13.0, "Redis cache ttl is sixty seconds"),
        TranscriptSegment(45.0, 48.0, "Now inspect the cache metrics dashboard"),
        TranscriptSegment(90.0, 94.0, "Finally benchmark redis cache latency"),
    ]
    pins = transcript.keyword_timestamps(segs, "How do they configure the redis cache?", limit=2)
    assert len(pins) == 2
    assert pins == sorted(pins)
    # Clustered lines at 10-13s must collapse to a single pin; second pin comes from later in video.
    assert pins[1] - pins[0] >= 10.0


async def test_transcribe_auto_returns_none_without_backends(
    sample_audio: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(transcript, "_faster_whisper_available", lambda: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = await transcript.transcribe(sample_audio, backend="auto")
    assert result is None


async def test_transcribe_local_with_fake_faster_whisper(
    sample_audio: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import array as std_array
    import importlib.util

    class FakeSeg:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text

    class FakeInfo:
        language = "en"

    received_audio: list[Any] = []

    class FakeWhisperModel:
        def __init__(self, model_name: str, device: str = "auto", compute_type: str = "default") -> None:
            self.model_name = model_name

        def transcribe(self, audio: Any, language: str | None = None, vad_filter: bool = True) -> Any:
            received_audio.append(audio)
            return iter([FakeSeg(0.0, 1.5, "  Hello local whisper  "), FakeSeg(1.5, 3.0, "second line")]), FakeInfo()

    # Keep test runnable in CI where optional numpy/faster-whisper are not installed.
    if importlib.util.find_spec("numpy") is None:

        class FakeFloatArray(list[float]):
            dtype = "float32"

            def astype(self, _dtype: Any, copy: bool = False) -> FakeFloatArray:
                return FakeFloatArray(self) if copy else self

        fake_np = types.ModuleType("numpy")
        fake_np.float32 = "float32"  # type: ignore[attr-defined]
        fake_np.zeros = lambda n, dtype=None: FakeFloatArray([0.0] * n)  # type: ignore[attr-defined]

        def fake_frombuffer(buf: bytes, dtype: Any = None) -> FakeFloatArray:
            arr = std_array.array("f")
            arr.frombytes(buf)
            return FakeFloatArray(arr)

        fake_np.frombuffer = fake_frombuffer  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "numpy", fake_np)

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)
    monkeypatch.setattr(transcript, "_faster_whisper_available", lambda: True)
    transcript._WHISPER_MODELS.clear()

    res = await transcript.transcribe(sample_audio, backend="auto")
    assert res is not None
    assert res.source == "whisper-local"
    assert res.language == "en"
    assert [s.text for s in res.segments] == ["Hello local whisper", "second line"]
    assert len(received_audio) == 1
    assert not isinstance(received_audio[0], (str, Path))
    # 3 seconds @ 16 kHz mono = ~48,000 float32 samples decoded via ffmpeg (no PyAV).
    assert 40_000 <= len(received_audio[0]) <= 56_000
    transcript._WHISPER_MODELS.clear()


async def test_transcribe_local_silent_video_returns_empty_without_crash(
    static_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(transcript, "_faster_whisper_available", lambda: True)
    res = await transcript.transcribe(static_video, backend="local")
    assert res is not None
    assert res.source == "none"
    assert res.segments == []


async def test_transcribe_local_wraps_unexpected_backend_error(
    sample_audio: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ExplodingModel:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def transcribe(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("boom inside ctranslate2")

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = ExplodingModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)
    monkeypatch.setattr(transcript, "_faster_whisper_available", lambda: True)
    monkeypatch.setattr(transcript, "_pcm_f32le_to_array", lambda _raw: [0.1, 0.2])
    transcript._WHISPER_MODELS.clear()

    with pytest.raises(VideoSenseError, match="Local Whisper transcription failed"):
        await transcript.transcribe(sample_audio, backend="local")
    transcript._WHISPER_MODELS.clear()


async def test_transcribe_cloud_groq_and_chunking_with_mock_transport(
    sample_audio: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret_123")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(transcript, "_faster_whisper_available", lambda: False)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert request.headers["Authorization"] == "Bearer gsk_test_secret_123"
        body = {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 1.2, "text": "Chunk line one"},
                {"start": 1.2, "end": 2.5, "text": "Chunk line two"},
            ],
        }
        return httpx.Response(200, text=json.dumps(body))

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with mock_client:
        res = await transcript._transcribe_cloud(sample_audio, http_client=mock_client)
    assert res.source == "whisper-cloud"
    assert res.language == "en"
    assert seen_urls == [transcript.GROQ_TRANSCRIBE_URL]
    assert [s.text for s in res.segments] == ["Chunk line one", "Chunk line two"]

    # Now force chunking via tiny CLOUD_MAX_BYTES and 1s segments to verify ffmpeg chunk + offset math.
    monkeypatch.setattr(transcript, "CLOUD_MAX_BYTES", 100)
    monkeypatch.setattr(transcript, "CLOUD_CHUNK_SECONDS", 1)

    chunk_calls = 0

    def chunk_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chunk_calls
        chunk_calls += 1
        return httpx.Response(
            200,
            json={"language": "en", "segments": [{"start": 0.0, "end": 0.9, "text": f"part {chunk_calls}"}]},
        )

    mock_chunk_client = httpx.AsyncClient(transport=httpx.MockTransport(chunk_handler))
    async with mock_chunk_client:
        chunked = await transcript._transcribe_cloud(sample_audio, http_client=mock_chunk_client)
    assert chunk_calls >= 2
    assert len(chunked.segments) == chunk_calls
    assert chunked.segments[1].start > chunked.segments[0].start


async def test_transcribe_cloud_error_does_not_leak_api_key(
    sample_audio: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_val = "sk-dummy-test-value"
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", dummy_val)

    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"bad key {dummy_val}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
        with pytest.raises(VideoSenseError) as exc_info:
            await transcript._transcribe_cloud(sample_audio, http_client=client)
    assert "HTTP 401" in str(exc_info.value)
    assert dummy_val not in str(exc_info.value)
