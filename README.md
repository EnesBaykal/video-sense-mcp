<!-- mcp-name: io.github.EnesBaykal/video-sense-mcp -->
# video-sense-mcp

**Eyes and ears for AI agents.** Paste a YouTube, Instagram, TikTok or local video into Claude Code (or any MCP client) and the agent actually *watches* it: key frames arrive as images, lined up with what is being said, inside a token budget you control.

No API keys needed. Works offline on local files. One command to install.

[![CI](https://github.com/EnesBaykal/video-sense-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/EnesBaykal/video-sense-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio-8A2BE2.svg)](https://modelcontextprotocol.io)

![Storyboard returned by watch_video](docs/storyboard.jpg)

<sub>Real output of `watch_video` on a 70-second clip, rendered as an image: frames chosen by scene changes, speech transcribed locally with faster-whisper, 1,680 image tokens in total. Clip: <i>Tears of Steel</i> (CC BY 3.0) Blender Foundation.</sub>

## Quick start (under a minute)

You need [`uv`](https://docs.astral.sh/uv/) and `ffmpeg` (`brew install ffmpeg`, `sudo apt install ffmpeg` or `winget install ffmpeg`).

**Claude Code**

```bash
claude mcp add video-sense -- uvx --from git+https://github.com/EnesBaykal/video-sense-mcp video-sense-mcp
```

Then ask: *"Watch https://youtu.be/… and tell me which commands they run."*

<details>
<summary><b>Claude Desktop, Cursor, VS Code, Windsurf, Codex CLI</b></summary>

Most clients take the same JSON block (Claude Desktop: `claude_desktop_config.json`, Cursor: `~/.cursor/mcp.json`, Windsurf: `~/.codeium/windsurf/mcp_config.json`):

```json
{
  "mcpServers": {
    "video-sense": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/EnesBaykal/video-sense-mcp", "video-sense-mcp"]
    }
  }
}
```

VS Code (`.vscode/mcp.json`):

```json
{
  "servers": {
    "video-sense": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "git+https://github.com/EnesBaykal/video-sense-mcp", "video-sense-mcp"]
    }
  }
}
```

Codex CLI (`~/.codex/config.toml`):

```toml
[mcp_servers.video-sense]
command = "uvx"
args = ["--from", "git+https://github.com/EnesBaykal/video-sense-mcp", "video-sense-mcp"]
```
</details>

Check your setup any time (also shows which optional backends are available):

```bash
uvx --from git+https://github.com/EnesBaykal/video-sense-mcp video-sense-mcp --doctor
```

> **YouTube tip:** recent yt-dlp versions need a JavaScript runtime for full YouTube support. Install [Deno](https://deno.com) if YouTube downloads fail or formats are missing. If YouTube asks you to "confirm you're not a bot", set `VIDEO_SENSE_COOKIES_FROM_BROWSER=firefox` (or your browser).

## Tools

| Tool | What it gives the agent |
|---|---|
| `watch_video` | The one to start with. Metadata plus a **storyboard**: key frames as images, each followed by the speech around it. Pass `question` to pin extra frames where the transcript mentions it. `engine="gemini"` lets Gemini watch the full video instead. |
| `get_frames` | Frames as images. `mode`: `auto` (scene changes + even coverage, duplicates removed), `scene`, `interval`, or `timestamps` (e.g. `["0:42", 95]`). Raise `resolution` to 1280 to read code or small text. |
| `get_transcript` | Timestamped transcript. Captions first, then local or cloud Whisper. Filter with `start`/`end`, search with `query`, page with `max_chars` and `next_start`. Formats: `segments`, `text`, `srt`. |
| `video_info` | Title, duration, resolution, chapters and caption languages, without downloading the video. |
| `cache_clear` | Remove cached downloads, transcripts and frames for one video or all of them (`dry_run` to preview). |

The video tools take **exactly one** of `url` (http/https) or `path` (a local file); `cache_clear` also accepts `all=true`. Times accept seconds or `mm:ss` / `hh:mm:ss`.

### Designed for how agents work

- **Overview first, then zoom.** `watch_video` returns ~10 frames at 768 px. When the agent needs to read a terminal or a slide, it calls `get_frames(mode="timestamps", timestamps=["2:10"], resolution=1280)`.
- **Hard token budget.** Each response reports `estimated_image_tokens` and never exceeds `max_image_tokens` (default 8000). The server first lowers resolution down to a legible floor, then drops the least useful frames.
- **Fetches as little as possible.** Transcripts come from captions without downloading the video. Audio is fetched only when speech-to-text is needed. Video (capped at 720p) is fetched only when frames are needed.
- **Cached.** Follow-up questions about the same video reuse the download, the transcript and the frames.

## Where speech and pixels come from

| Need | Default (free, local) | Optional |
|---|---|---|
| Transcript | Platform captions (manual, then auto) | Local [faster-whisper](https://github.com/SYSTRAN/faster-whisper): `uvx --from "video-sense-mcp[whisper] @ git+https://github.com/EnesBaykal/video-sense-mcp" video-sense-mcp`. Cloud Whisper: set `GROQ_API_KEY` or `OPENAI_API_KEY`. |
| Frames | ffmpeg scene detection, perceptual-hash dedup | — |
| Whole-video understanding | — | Gemini: install the `[gemini]` extra, set `GEMINI_API_KEY`, call `watch_video(engine="gemini")`. Public YouTube videos are passed by URL; other videos are uploaded to Google. |

Nothing is sent to a cloud service unless you set a key **and** the call needs it. The Gemini engine is never picked automatically.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `VIDEO_SENSE_ALLOWED_DIRS` | any | Only allow local files under these directories (`:` separated, `;` on Windows). |
| `VIDEO_SENSE_CACHE_DIR` | OS cache dir | Where downloads, transcripts and frames are kept. |
| `VIDEO_SENSE_CACHE_MAX_SIZE` / `VIDEO_SENSE_CACHE_TTL_DAYS` | `5G` / `7` | Cache limits, enforced at start-up. |
| `VIDEO_SENSE_MAX_DURATION` | `7200` | Longest video accepted, in seconds. |
| `VIDEO_SENSE_MAX_FILESIZE` | `2G` | Largest download or local file. |
| `VIDEO_SENSE_COOKIES_FROM_BROWSER` | off | e.g. `firefox` for videos that need a login. Opt-in only. |
| `VIDEO_SENSE_ALLOW_PRIVATE_NETWORK` | off | Allow URLs on localhost / LAN. Cloud metadata addresses stay blocked. |
| `VIDEO_SENSE_WHISPER_MODEL` | `small` | faster-whisper model size. |
| `VIDEO_SENSE_WHISPER_DEVICE` | `auto` | Whisper device: `auto` (GPU with automatic CPU `int8` fallback), `cpu`, or `cuda`. |
| `VIDEO_SENSE_MODEL_DOWNLOAD_TIMEOUT` | `300` | Timeout in seconds for downloading a local Whisper model. |
| `VIDEO_SENSE_TRANSCRIBE_TIMEOUT` | `300` | Timeout in seconds for local Whisper transcription. |
| `VIDEO_SENSE_CLOUD_WHISPER_MODEL` | provider default | Override the Groq/OpenAI transcription model. |
| `VIDEO_SENSE_GEMINI_MODEL` | `gemini-2.5-flash` | Model for `engine="gemini"`. |
| `GROQ_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | — | Optional cloud backends. |

With Claude Code, pass variables with `-e`, e.g. `claude mcp add video-sense -e VIDEO_SENSE_ALLOWED_DIRS=$HOME/Videos -- uvx …`.

> **Windows & local Whisper GPU tip:** No CUDA setup is required. With `VIDEO_SENSE_WHISPER_DEVICE=auto` (the default), if CUDA 12 runtime DLLs (such as `cublas64_12.dll` or cuDNN) are missing or GPU initialization fails, video-sense automatically falls back to CPU (`compute_type="int8"`). To force CPU directly, set `VIDEO_SENSE_WHISPER_DEVICE=cpu`. To enable NVIDIA GPU acceleration on Windows, either install the CUDA 12 runtime packages into the same environment (`pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`, or pass `--with nvidia-cublas-cu12 --with nvidia-cudnn-cu12` to `uvx`) or install the [NVIDIA CUDA 12 Toolkit](https://developer.nvidia.com/cuda-downloads).

## Security

An agent that watches videos reads text written by strangers. video-sense treats all of it as untrusted:

- Speech, titles, descriptions and Gemini answers are returned inside randomly tagged `<untrusted-…>` blocks that tell the model to treat them as data.
- URLs must be http(s) and resolve to public addresses (SSRF guard; cloud metadata addresses are always blocked).
- yt-dlp runs without a shell, with `--ignore-config`, `--no-playlist` and size/duration limits.
- Local files go through a separate `path` argument, are resolved through symlinks, and can be fenced into `VIDEO_SENSE_ALLOWED_DIRS`.

Details and known limits: [SECURITY.md](SECURITY.md).

## How it compares

Based on each project's README in December 2026. Corrections welcome.

| | video-sense-mcp | [mcp-video-analyzer](https://github.com/guimatheus92/mcp-video-analyzer) | [youtube-context-mcp](https://pypi.org/project/youtube-context-mcp/) |
|---|---|---|---|
| Runtime | Python, `uvx` | Node 22, `npx` | Python |
| Sources | yt-dlp sites + local files | Loom, yt-dlp sites, direct URLs, local files | YouTube |
| Frames as inline images | ✓ | ✓ | ✓ (needs ffmpeg) |
| Frames interleaved with the speech around them | ✓ | — | — |
| Explicit image-token budget (`max_image_tokens`) | ✓ | frame count / width / detail level | — |
| Frames pinned to where the transcript matches a question | ✓ | — | — |
| Transcript paging and keyword search | ✓ | field filtering | deep links |
| Local speech-to-text | faster-whisper | HF transformers / whisper CLI | — |
| Native whole-video model | Gemini (opt-in) | TwelveLabs (opt-in) | — |
| Persistent disk cache | ✓ | in-memory (10 min) + sidecars | — |
| Prompt-injection fencing of video text | ✓ | — | — |
| SSRF guard | ✓ (DNS check) | ✓ (per redirect hop) | — |

## Development

```bash
git clone https://github.com/EnesBaykal/video-sense-mcp && cd video-sense-mcp
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
pytest -q        # offline; builds its own test video with ffmpeg
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/DESIGN.md](docs/DESIGN.md). Ideas for new sources and engines are welcome in the issues.

## Credits

Built on [yt-dlp](https://github.com/yt-dlp/yt-dlp), [FFmpeg](https://ffmpeg.org), [Pillow](https://python-pillow.org), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk). The frame-budget idea was inspired by the [`watch` Claude Code plugin](https://github.com/bradautomates/claude-video) (MIT); no code was copied.

## License

[MIT](LICENSE)
