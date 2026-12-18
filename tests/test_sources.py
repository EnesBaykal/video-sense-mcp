from pathlib import Path

import pytest

from video_sense_mcp.config import Settings
from video_sense_mcp.models import VideoSenseError
from video_sense_mcp.sources import YtDlp, canonical_url, choose_caption_language, make_ref, youtube_id


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s",
        "https://youtu.be/dQw4w9WgXcQ?si=abc",
        "https://youtube.com/shorts/dQw4w9WgXcQ",
        "https://m.youtube.com/watch?feature=share&v=dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
    ],
)
def test_youtube_variants_share_identity(url: str) -> None:
    assert youtube_id(url) == "dQw4w9WgXcQ"
    assert canonical_url(url) == "youtube:dQw4w9WgXcQ"


def test_other_platforms() -> None:
    assert canonical_url("https://www.instagram.com/reel/AbC123/?igsh=xyz") == "instagram:AbC123"
    assert canonical_url("https://www.instagram.com/someone/reel/AbC123/") == "instagram:AbC123"
    assert canonical_url("https://evil-instagram.com/reel/AbC123/") != "instagram:AbC123"
    tiktok = "https://www.tiktok.com/@user/video/7300000000000000000?lang=en"
    assert canonical_url(tiktok) == "tiktok:7300000000000000000"
    assert canonical_url("https://not-tiktok.com/@user/video/7300000000000000000") != "tiktok:7300000000000000000"
    assert canonical_url("https://Vimeo.com/123/?utm_source=x&quality=hd") == "https://vimeo.com/123?quality=hd"
    assert youtube_id("https://example.com/watch?v=dQw4w9WgXcQ") is None


def test_make_ref_requires_exactly_one(tmp_path: Path) -> None:
    s = Settings(cache_dir=tmp_path)
    with pytest.raises(VideoSenseError):
        make_ref(None, None, s)
    with pytest.raises(VideoSenseError):
        make_ref("https://youtu.be/dQw4w9WgXcQ", "/tmp/x.mp4", s)


def test_make_ref_local_key_changes_with_content(tmp_path: Path) -> None:
    s = Settings(cache_dir=tmp_path / "cache")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"one")
    first = make_ref(None, str(video), s)
    assert first.is_local and first.cache_dir.is_dir()
    assert make_ref(None, str(video), s).key == first.key
    video.write_bytes(b"two-two")
    assert make_ref(None, str(video), s).key != first.key


def test_hardened_ytdlp_args(tmp_path: Path) -> None:
    args = YtDlp(Settings(cache_dir=tmp_path, max_duration=60)).base_args()
    assert "--ignore-config" in args and "--no-playlist" in args
    assert "!is_live & duration <=? 60" in args
    assert "--exec" not in args and "--cookies-from-browser" not in args


def test_caption_choice_prefers_manual_then_requested_then_original() -> None:
    data = {
        "language": "tr",
        "subtitles": {"en": [{}], "live_chat": [{}]},
        "automatic_captions": {"tr-orig": [{}], "tr": [{}], "en": [{}], "de": [{}]},
    }
    assert choose_caption_language(data, None) == ("en", False)
    assert choose_caption_language(data, "tr") == ("tr-orig", True)
    assert choose_caption_language({"automatic_captions": data["automatic_captions"], "language": "tr"}, None) == (
        "tr-orig",
        True,
    )
    zoo = {"subtitles": {"de": [{}], "en": [{}]}, "automatic_captions": {"en-orig": [{}], "en": [{}]}}
    assert choose_caption_language(zoo, None) == ("en", False)
    assert choose_caption_language({"subtitles": {"de": [{}], "fr": [{}]}}, None) == ("de", False)
    assert choose_caption_language({"subtitles": {}, "automatic_captions": {}}, None) is None
    assert choose_caption_language({"automatic_captions": {"fr": [{}]}}, None) is None
    # Explicit wanted language must not fall back to the video's original language.
    en_orig = {"language": "en", "subtitles": {"en": [{}]}, "automatic_captions": {"en-orig": [{}], "tr": [{}]}}
    assert choose_caption_language(en_orig, "tr") == ("tr", True)
    assert choose_caption_language(en_orig, "ja") is None


async def test_ytdlp_timeout_kills_process_and_uses_devnull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from typing import Any

    captured_kwargs: dict[str, Any] = {}

    class HangingProc:
        returncode: int | None = None
        killed = False
        waited = False

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(10)
            return b"", b""

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            self.waited = True
            return -9

    proc = HangingProc()

    async def fake_exec(*_args: Any, **kwargs: Any) -> HangingProc:
        captured_kwargs.update(kwargs)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    ytdlp = YtDlp(Settings(cache_dir=tmp_path, download_timeout=5))
    with pytest.raises(VideoSenseError, match="yt-dlp timed out"):
        await ytdlp.run(["--dump-single-json"], "https://example.com/v", timeout=0.05)

    assert captured_kwargs.get("stdin") == asyncio.subprocess.DEVNULL
    assert proc.killed is True
    assert proc.waited is True
