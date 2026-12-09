"""Make sure ffmpeg/ffprobe are reachable without the user installing anything."""
from __future__ import annotations

import os
import shutil


def ensure_ffmpeg() -> str:
    for extra in ("/opt/homebrew/bin", "/usr/local/bin"):
        if extra not in os.environ.get("PATH", "").split(os.pathsep) and os.path.isdir(extra):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + extra
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return shutil.which("ffmpeg")
    try:  # pip package that downloads static ffmpeg + ffprobe on first use
        import static_ffmpeg
        static_ffmpeg.add_paths()
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ffmpeg is not available") from e
    return shutil.which("ffmpeg") or ""
