# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-19

### Fixed
- Prevented `watch_video` and `get_transcript` hangs by enforcing `stdin=DEVNULL` (and `-nostdin` for `ffmpeg`) and kill-on-timeout cleanup across all subprocesses (`yt-dlp`, `ffmpeg`, `ffprobe`).
- Added hard timeouts and clear error messages for local Whisper model downloads (`VIDEO_SENSE_MODEL_DOWNLOAD_TIMEOUT`, default `300` s) and local Whisper transcription (`VIDEO_SENSE_TRANSCRIBE_TIMEOUT`, default `300` s).
- Emitted strictly monotonic MCP progress notifications and periodic heartbeats during long download, frame extraction, model download, and transcription steps.
- Made `watch_video` resilient to transcript failures and timeouts: it now still returns the frames storyboard along with a clear `transcript unavailable: <reason>` note instead of failing or hanging.
- Automatically detected Whisper GPU/CUDA initialization and runtime failures (such as missing `cublas64_12.dll` / cuDNN libraries on Windows) and fell back to CPU (`compute_type="int8"`), logging the reason once per process.

### Added
- `VIDEO_SENSE_WHISPER_DEVICE` environment variable (`auto`, `cpu`, `cuda`; default `auto`) with validation, `--doctor` display, and Windows GPU setup documentation in `README.md`.

## [0.1.0] - 2026-12-18

### Added
- MCP server (stdio) with five tools: `watch_video`, `get_frames`, `get_transcript`,
  `video_info`, `cache_clear`.
- Any yt-dlp source (YouTube, Shorts, Instagram, TikTok, X, Vimeo and more) plus local files.
- Storyboard output: key frames as MCP image content interleaved with the speech around them.
- Frame selection by scene change, even coverage and perceptual-hash dedup, with a hard
  image-token budget and a legibility floor.
- Transcripts from captions first, then optional local faster-whisper or Groq/OpenAI Whisper.
- Transcript paging (`max_chars`, `next_start`) and keyword search (`query`).
- Optional Gemini engine that watches the whole video (explicit opt-in only).
- On-disk cache with per-video locks, TTL and size limits.
- Security: SSRF guard, hardened yt-dlp flags, allowed-directory sandbox for local files,
  untrusted-content fencing for everything that comes from a video.
- `video-sense-mcp --doctor` self-check.

[0.1.1]: https://github.com/EnesBaykal/video-sense-mcp/releases/tag/v0.1.1
[0.1.0]: https://github.com/EnesBaykal/video-sense-mcp/releases/tag/v0.1.0
