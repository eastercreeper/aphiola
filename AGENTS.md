# Project Rules
- Developer OS: Arch Linux; Target Deployment OS: Windows 10/11 (x64).
- Use strictly cross-platform Python 3.11+ libraries (no Linux-only paths or ALSA/PulseAudio-specific calls; use `pathlib.Path` for all file paths).
- Bundle external media tools cleanly (`yt-dlp` Python API, `imageio-ffmpeg` for bundled ffmpeg lookup).
- Prefer ONNX-based vocal separation (`audio-separator` / `onnxruntime`) over heavy PyTorch-only pipelines when possible.
- Keep audio caching per YouTube video ID so re-runs skip re-downloading and re-separating.
