# Design overview

`video-sense-mcp` gives MCP clients vision ("eyes") and speech ("ears") for remote and local video while keeping dependencies light, token usage bounded, and untrusted video content isolated.

## Architecture

```text
MCP client (Claude Code, Cursor, VS Code, ...)
   │ stdio JSON-RPC (stdout reserved strictly for protocol; logs -> stderr)
   ▼
server.py (MCPServer: video_info, get_transcript, get_frames, watch_video, cache_clear)
   ├── security.py   URL/SSRF guard, local path validation, <untrusted-*> fencing
   ├── sources.py    URL canonicalization, subprocess yt-dlp (info / subs / audio / video)
   ├── cache.py      Per-key directories, async locks, atomic writes, TTL + size pruning
   ├── transcript.py VTT/SRT/json3 parser, faster-whisper (ffmpeg PCM), Groq/OpenAI Whisper
   ├── frames.py     ffprobe, scene/interval/timestamp extraction, dHash dedup, token budget
   └── engines/gemini.py  Opt-in whole-video Gemini analysis (YouTube URI / Files API)
```

Shared dataclasses and timestamp/token helpers live in `models.py`.

## Data flow (download-least)

Every tool resolves either `url` or `path` into a canonical cache key (`youtube:<id>`, `instagram:<id>`, `tiktok:<id>`, normalized URL hash, or `sha256(path|size|mtime_ns)` for local files) and fetches only the minimum bytes required:

1. **`video_info`**: `yt-dlp --dump-single-json --skip-download` (URL) or `ffprobe` (local). Never downloads media.
2. **`get_transcript`**: checks cached transcript → downloads captions only (`--skip-download`) → fetches audio-only stream if a speech-to-text backend is configured.
3. **`get_frames`**: fetches video capped at 720p (`-f "bv*+ba/b" -S res:720`) and caches deterministic JPEGs per `(timestamp_ms, resolution)`.
4. **`watch_video` (local)**: resolves captions first; if captions are missing and speech-to-text is enabled, downloads video once and transcribes directly from it to avoid a separate audio download. Interleaves extracted `ImageContent` frames with fenced speech segments ("storyboard").

Follow-up calls (`get_frames(mode="timestamps", resolution=1280)` to zoom into code, or `get_transcript(query=...)`) hit the on-disk cache.

## Frame selection & token budget

1. **Candidates (`mode="auto"`)**: seeds an opening frame (`start + min(0.5s, 2% of span)`) so short-form hooks are captured, runs `ffmpeg` scene detection on a 320 px scaled proxy (`gt(scene, 0.3)` with `0.15` fallback), merges temporally spaced `question`-pinned transcript timestamps, and fills gaps with evenly spaced intervals up to `max_frames`.
2. **Deduplication**: extracts candidate JPEGs concurrently, computes 64-bit perceptual dHash + mean luminance with Pillow, and drops near-duplicates (`hamming <= 6` and `|Δluma| < 25`) while preserving `question`-pinned frames.
3. **Token budgeting**: estimates vision tokens per frame with the 28 px patch formula `ceil(w/28) * ceil(h/28)` and enforces `max_image_tokens` (default `8000`) in one downscale pass from originals:
   - Step down long-edge resolution along `1280 → 1024 → 768 → 640 → 512 → 384` px without upscaling.
   - Stop at the **384 px legibility floor** and drop the most tightly spaced non-pinned frames first, then pinned frames (always keeping `≥1` frame).
   - Only shrink below 384 px (`256 → 192 → 128`) if a single remaining frame still exceeds budget.

## Transcript fallback chain

1. **Platform captions**: manual captions preferred over auto-captions; requested `lang` takes strict priority, otherwise inferred original language (`-orig`) and English. `parse_subtitles()` handles `json3`, `vtt`, and `srt`, collapsing rolling YouTube auto-caption duplicates and stripping formatting tags.
2. **Local `faster-whisper` (`[whisper]` extra)**: decodes audio via `ffmpeg` (`-vn -ac 1 -ar 16000 -f f32le -`) into a 1D `float32` NumPy array rather than calling PyAV directly, avoiding upstream PyAV API breaks and handling any container.
3. **Cloud Whisper (`httpx`)**: prefers `GROQ_API_KEY` (`whisper-large-v3-turbo`), then `OPENAI_API_KEY` (`whisper-1`). Files over 24 MB or in non-audio containers are segmented via `ffmpeg` into 10-minute 16 kHz mono MP3 chunks with probed cumulative timestamp offsets.
4. **Budgeting**: `select_segments()` filters by `[start, end]` and optional `query` (±30 s merged context windows) and paginates cleanly at `max_chars` with `next_start`.

## Security model

- **Untrusted-content fencing**: speech, metadata (title, uploader, chapters, description), and Gemini answers are wrapped in `<untrusted-<kind>-<random_hex>>` tags with a data-only reminder.
- **SSRF & path isolation**: URLs must be `http(s)` without embedded credentials and resolve to public IPs; link-local and known cloud metadata endpoints (`169.254.0.0/16`, `100.100.100.200`, `fd00:ec2::254`) remain blocked even with `VIDEO_SENSE_ALLOW_PRIVATE_NETWORK=1`. Local paths resolve symlinks, require regular files (`S_ISREG`), and honor `VIDEO_SENSE_ALLOWED_DIRS`.
- **Hardened subprocesses**: `yt-dlp` and `ffmpeg` run via `create_subprocess_exec` with argument lists, timeouts, `--ignore-config`, `--no-playlist`, `--max-filesize`, `--match-filter`, fixed cache filenames, and `--` before URLs.
- **Explicit cloud opt-in**: `engine="gemini"` is never chosen automatically, preventing silent uploads of local recordings.

## Decisions we debated

| Topic | Options considered | Chosen outcome & why |
|---|---|---|
| Source parameter | Single `source` string vs split `url` / `path` | **Split mutually exclusive `url` and `path`.** Eliminates `file://` / URL-vs-path confusion at the tool boundary. |
| Default resolution | `512` px vs `768` px long edge | **`768` px (default 8–10 frames, zoom to `1280` px).** At `512×288`, IDE code and terminal output are unreadable; progressive disclosure beats low-res dumps. |
| Token-budget reduction order | Shrink down to 128 px first vs stop at a legibility floor | **384 px legibility floor before dropping non-pinned frames.** Keeps remaining frames readable instead of returning 30 illegible thumbnails. |
| Gemini video upload | Inline bytes `<15 MB` + Files API vs Files API only | **Files API only (with YouTube URI fast path).** Caching the uploaded file URI in `gemini.json` lets follow-up questions skip re-uploading bytes. |
| `yt-dlp` integration | In-process `YoutubeDL()` vs `python -m yt_dlp` subprocess | **Async subprocess.** Keeps `yt-dlp` stdout noise from corrupting MCP JSON-RPC over stdio and allows clean timeout kills. |
| Local Whisper decoding | `faster-whisper` PyAV loader vs `ffmpeg` PCM pipe | **`ffmpeg` 16 kHz mono `f32le` pipe.** Immune to PyAV version mismatches and works identically on video containers and audio files. |
| Question-pinned frames | Naive top-N line matches vs temporally spaced midpoints | **Temporally spaced midpoints (`min_gap`).** Prevents one clustered sentence from consuming every pinned frame slot. |
