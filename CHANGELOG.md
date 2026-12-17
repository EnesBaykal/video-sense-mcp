# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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

[0.1.0]: https://github.com/EnesBaykal/video-sense-mcp/releases/tag/v0.1.0
