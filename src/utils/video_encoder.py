"""Re-encode video files to H.264 MP4 so HTML5 <video> can play them.

OpenCV's default `mp4v` codec produces MPEG-4 Part 2 streams that browsers
(especially Chrome / Edge) refuse to play. ffmpeg is used to convert the file
to H.264 (avc1) in place. Without re-encoding the result, the web UI shows
"0:00" duration and unclickable play buttons.

Falls back gracefully when ffmpeg is not on PATH — caller can decide what to do.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def find_ffmpeg() -> str | None:
    """Return the path to ffmpeg on PATH, or None if not found."""
    return shutil.which("ffmpeg")


def reencode_to_h264(path: Path, preset: str = "ultrafast", crf: int = 23) -> bool:
    """Re-encode `path` in place to H.264 MP4 (with +faststart for streaming).

    Returns
    -------
    True on success, False if ffmpeg unavailable or encoding failed.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False

    path = Path(path)
    if not path.exists():
        return False

    tmp = path.with_suffix(path.suffix + ".tmp_h264.mp4")
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(path),
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",       # required for broad browser support
        "-movflags", "+faststart",   # MOOV atom up front -> instant playback
        "-an",                        # no audio (our videos have none)
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True)
        tmp.replace(path)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg re-encode failed for {path}: {e}")
        if tmp.exists():
            tmp.unlink()
        return False
