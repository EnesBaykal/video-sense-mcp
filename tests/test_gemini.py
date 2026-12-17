"""Offline unit tests for engines/gemini.py using a fake Gemini client."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from video_sense_mcp.engines import gemini
from video_sense_mcp.models import VideoSenseError


@dataclass
class FakeFile:
    name: str
    uri: str
    state: str = "ACTIVE"
    mime_type: str = "video/mp4"
    expiration_time: Any = None


@dataclass
class FakeResponse:
    text: str


class FakeFilesAPI:
    def __init__(self, *, states_sequence: list[str] | None = None) -> None:
        self.upload_calls: list[str] = []
        self.get_calls: list[str] = []
        self.states_sequence = list(states_sequence or ["ACTIVE"])
        self._counter = 0

    def upload(self, *, file: str) -> FakeFile:
        self.upload_calls.append(file)
        self._counter += 1
        first_state = self.states_sequence[0] if self.states_sequence else "ACTIVE"
        return FakeFile(
            name=f"files/fake-{self._counter}",
            uri=f"https://generativelanguage.googleapis.com/v1beta/files/fake-{self._counter}",
            state=first_state,
        )

    def get(self, *, name: str) -> FakeFile:
        self.get_calls.append(name)
        idx = min(len(self.get_calls), len(self.states_sequence) - 1)
        return FakeFile(
            name=name,
            uri=f"https://generativelanguage.googleapis.com/v1beta/{name}",
            state=self.states_sequence[idx],
        )


class FakeModelsAPI:
    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    def generate_content(self, **kwargs: Any) -> FakeResponse:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class FakeGeminiClient:
    def __init__(self, handler: Any, *, states_sequence: list[str] | None = None) -> None:
        self.files = FakeFilesAPI(states_sequence=states_sequence)
        self.models = FakeModelsAPI(handler)


async def test_ask_gemini_youtube_direct_skips_download(tmp_path: Path) -> None:
    download_called = False

    async def get_video() -> Path:
        nonlocal download_called
        download_called = True
        return tmp_path / "never.mp4"

    client = FakeGeminiClient(lambda _kw: FakeResponse("The demo runs at 0:15."))
    answer = await gemini.ask_gemini(
        "When does the demo run?",
        youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        get_video=get_video,
        start=10.0,
        end=30.0,
        cache_dir=tmp_path,
        client=client,
    )
    assert answer == "The demo runs at 0:15."
    assert download_called is False
    assert client.files.upload_calls == []
    assert len(client.models.calls) == 1
    video_part = client.models.calls[0]["contents"][0]
    assert video_part["file_data"]["file_uri"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert video_part["video_metadata"] == {"start_offset": "10s", "end_offset": "30s"}


async def test_ask_gemini_youtube_failure_falls_back_to_files_api(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(kw: dict[str, Any]) -> FakeResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("Video is unlisted or inaccessible")
        return FakeResponse("Answered via Files API fallback.")

    async def get_video() -> Path:
        return sample_video

    client = FakeGeminiClient(handler)
    answer = await gemini.ask_gemini(
        "Summarize this clip",
        youtube_url="https://youtu.be/abc123",
        get_video=get_video,
        start=None,
        end=None,
        cache_dir=tmp_path,
        client=client,
    )
    assert answer == "Answered via Files API fallback."
    assert len(client.files.upload_calls) == 1
    assert (tmp_path / "gemini.json").is_file()


async def test_ask_gemini_youtube_auth_error_does_not_download(tmp_path: Path) -> None:
    download_called = False

    async def get_video() -> Path:
        nonlocal download_called
        download_called = True
        return tmp_path / "unused.mp4"

    def auth_fail(_kw: dict[str, Any]) -> FakeResponse:
        raise RuntimeError("401 UNAUTHENTICATED: API_KEY_INVALID")

    client = FakeGeminiClient(auth_fail)
    with pytest.raises(VideoSenseError, match="Gemini request failed"):
        await gemini.ask_gemini(
            "What happens?",
            youtube_url="https://www.youtube.com/watch?v=abc123",
            get_video=get_video,
            start=None,
            end=None,
            cache_dir=tmp_path,
            client=client,
        )
    assert download_called is False


async def test_ask_gemini_local_polls_and_reuses_cache(
    sample_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gemini, "POLL_INITIAL_DELAY", 0.01)
    get_video_calls = 0

    async def get_video() -> Path:
        nonlocal get_video_calls
        get_video_calls += 1
        return sample_video

    client = FakeGeminiClient(
        lambda _kw: FakeResponse("Three distinct test patterns appear."),
        states_sequence=["PROCESSING", "ACTIVE"],
    )

    first = await gemini.ask_gemini(
        "What appears?",
        youtube_url=None,
        get_video=get_video,
        start=0.0,
        end=12.0,
        cache_dir=tmp_path,
        client=client,
    )
    assert first == "Three distinct test patterns appear."
    assert get_video_calls == 1
    assert len(client.files.upload_calls) == 1
    assert len(client.files.get_calls) == 1

    # Second question reuses cached gemini.json — zero download, zero upload.
    second = await gemini.ask_gemini(
        "Follow-up question",
        youtube_url=None,
        get_video=get_video,
        start=4.0,
        end=8.0,
        cache_dir=tmp_path,
        client=client,
    )
    assert second == "Three distinct test patterns appear."
    assert get_video_calls == 1
    assert len(client.files.upload_calls) == 1


async def test_ask_gemini_reuploads_on_stale_cached_file(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    cache_file = tmp_path / "gemini.json"
    cache_file.write_text(
        json.dumps(
            {
                "name": "files/stale-0",
                "uri": "https://generativelanguage.googleapis.com/v1beta/files/stale-0",
                "mime_type": "video/mp4",
                "expires_at": time.time() + 3600,
            }
        ),
        encoding="utf-8",
    )

    def handler(kw: dict[str, Any]) -> FakeResponse:
        uri = kw["contents"][0]["file_data"]["file_uri"]
        if "stale-0" in uri:
            raise RuntimeError("404 NOT_FOUND: file expired")
        return FakeResponse("Recovered after re-upload.")

    async def get_video() -> Path:
        return sample_video

    client = FakeGeminiClient(handler)
    answer = await gemini.ask_gemini(
        "Check recovery",
        youtube_url=None,
        get_video=get_video,
        start=None,
        end=None,
        cache_dir=tmp_path,
        client=client,
    )
    assert answer == "Recovered after re-upload."
    assert len(client.files.upload_calls) == 1
    updated = json.loads(cache_file.read_text(encoding="utf-8"))
    assert updated["name"] == "files/fake-1"


async def test_ask_gemini_requires_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    async def get_video() -> Path:
        return tmp_path / "unused.mp4"

    with pytest.raises(VideoSenseError, match="GEMINI_API_KEY"):
        await gemini.ask_gemini(
            "Hello",
            youtube_url=None,
            get_video=get_video,
            start=None,
            end=None,
            cache_dir=tmp_path,
        )
