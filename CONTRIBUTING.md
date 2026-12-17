# Contributing

Thanks for helping make agents better at video.

## Setup

```bash
git clone https://github.com/EnesBaykal/video-sense-mcp
cd video-sense-mcp
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
video-sense-mcp --doctor
```

You need `ffmpeg` and `ffprobe` on your `PATH`.

## Checks

```bash
ruff check src tests
ruff format src tests
mypy src
pytest -q
```

The default test suite runs offline. It builds its own small test video with ffmpeg.
Tests that need the internet are marked `@pytest.mark.network` and only run with
`VIDEO_SENSE_NETWORK_TESTS=1`.

## Guidelines

- Keep the core install light: no torch, OpenCV or numpy in required dependencies.
  Heavy backends go into optional extras.
- Never write to stdout from server code. stdout carries MCP JSON-RPC; log to stderr.
- Anything that comes from a video (speech, titles, descriptions, model output about the
  video) must go through `security.fence()` before it is returned.
- New subprocess calls use argument lists and a timeout, never `shell=True`.
- Add a test for every bug fix and every new option.
- Use clear commit messages (`area: what changed`), for example `frames: keep pinned frames when trimming`.

## Pull requests

Describe what changed and why, link the issue, and say how you tested it. CI must be green.
