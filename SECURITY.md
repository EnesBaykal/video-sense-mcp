# Security policy

## Reporting a vulnerability

Please report security issues privately through
[GitHub Security Advisories](https://github.com/EnesBaykal/video-sense-mcp/security/advisories/new).
Do not open a public issue. You should get a first answer within 7 days.

## Threat model

video-sense-mcp is run by an AI agent on the user's machine. The agent may be steered by
content it has read, so every tool argument is treated as potentially hostile, and so is
everything that comes back from a video.

| Risk | Mitigation |
|---|---|
| Prompt injection through speech, on-screen text, titles or descriptions | All third-party text is wrapped in a randomly tagged `<untrusted-…>` block with a note that it is data, not instructions. Model output from the Gemini engine is fenced the same way. |
| Server-side request forgery (SSRF) | Only `http`/`https` URLs. Hostnames are resolved first and loopback, private, link-local, multicast and reserved addresses are refused. Opt out with `VIDEO_SENSE_ALLOW_PRIVATE_NETWORK=1`; link-local and known cloud metadata addresses (169.254.0.0/16, 100.100.100.200, fd00:ec2::254) stay blocked even then. |
| Reading arbitrary local files | Local files only through the separate `path` argument. Paths are fully resolved (symlinks included), must be regular files, and can be limited with `VIDEO_SENSE_ALLOWED_DIRS`. |
| yt-dlp option or config injection | yt-dlp runs as a subprocess with an argument list (never a shell), with `--ignore-config`, `--no-playlist`, `--` before the URL and fixed output names inside the cache. `--exec` is never used. |
| Resource exhaustion | Limits on duration (`VIDEO_SENSE_MAX_DURATION`), file size (`VIDEO_SENSE_MAX_FILESIZE`), frames, resolution, transcript size and subprocess time. The cache has a TTL and a size cap. |
| Silent data upload | Nothing leaves the machine unless you opt in: the Gemini engine must be chosen per call and cloud Whisper needs an API key in the environment. |
| Credential leakage | Browser cookies are never read unless `VIDEO_SENSE_COOKIES_FROM_BROWSER` is set. `--doctor` reports only whether keys are set, never their values. |

## Known limits

- The SSRF guard checks DNS before yt-dlp runs. HTTP redirects followed inside yt-dlp and
  DNS rebinding are not re-checked. If that matters in your setup, run the server in a
  network-restricted sandbox.
- Fencing lowers the risk of prompt injection but cannot remove it. Keep human review on
  for actions an agent takes after watching untrusted videos.
