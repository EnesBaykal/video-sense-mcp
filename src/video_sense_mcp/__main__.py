"""Command-line entry point: `video-sense-mcp` (stdio server) and `video-sense-mcp --doctor`."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import shutil
import subprocess
import sys

from . import __version__


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def doctor() -> int:
    from .config import Settings

    out = sys.stderr
    ok = True

    def row(name: str, good: bool, detail: str, required: bool = True) -> None:
        nonlocal ok
        mark = "ok " if good else ("ERR" if required else "-- ")
        ok = ok and (good or not required)
        print(f"[{mark}] {name:<22} {detail}", file=out)

    print(f"video-sense-mcp {__version__} (Python {sys.version.split()[0]})", file=out)
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        row(tool, bool(path), path or "not found: install ffmpeg (apt/brew/winget install ffmpeg)")
    try:
        version = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
        row("yt-dlp", True, version)
    except (subprocess.SubprocessError, OSError):
        row("yt-dlp", False, "not importable: pip install -U yt-dlp")
    deno = shutil.which("deno")
    row("deno", bool(deno), deno or "optional: yt-dlp needs a JS runtime for full YouTube support", required=False)
    row(
        "faster-whisper",
        _has_module("faster_whisper"),
        "local speech-to-text (optional extra: [whisper])",
        required=False,
    )
    row(
        "google-genai",
        _has_module("google.genai"),
        "Gemini engine (optional extra: [gemini])",
        required=False,
    )
    for key in ("GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        row(key, bool(os.environ.get(key)), "set" if os.environ.get(key) else "not set", required=False)
    settings = Settings.from_env()
    print(f"cache_dir: {settings.cache_dir}", file=out)
    print(f"allowed_dirs: {', '.join(map(str, settings.allowed_dirs)) or '(any)'}", file=out)
    print(f"whisper_device: {settings.whisper_device} (model: {settings.whisper_model})", file=out)
    print("status: " + ("ready" if ok else "missing required dependencies"), file=out)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="video-sense-mcp", description="MCP server: eyes and ears for video.")
    parser.add_argument("--doctor", action="store_true", help="check dependencies and configuration, then exit")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    logging.basicConfig(level=os.environ.get("VIDEO_SENSE_LOG_LEVEL", "WARNING"), stream=sys.stderr)
    if args.doctor:
        sys.exit(doctor())
    from .server import run

    run()


if __name__ == "__main__":
    main()
