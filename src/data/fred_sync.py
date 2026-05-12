"""Timestamp-based pairing of FRED RGB and event frames.

Filename conventions in FRED (confirmed for test seq 101):
  RGB   : "Video_<seq>_HH_MM_SS.uuuuuu.jpg"   (wall-clock; alphabetic sort = time order)
  Event : "Video_<seq>_frame_<microseconds>.png"   (NUMERIC microseconds — variable digit count)

Common bug: sorting event filenames alphabetically puts "100032333" BEFORE "99999000"
because '1' < '9' lexicographically. This module sorts by the numeric microsecond value.

Use `sorted_event_frames()` and `sorted_rgb_frames()` to get correctly-ordered lists.
Use `pair_by_time()` to align two sequences of (path, time-seconds) tuples.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _event_microseconds(path: Path) -> int:
    """Parse the trailing microseconds integer from an event frame filename."""
    return int(path.stem.rsplit("_", 1)[-1])


def _rgb_wallclock_seconds(path: Path) -> float:
    """Parse the wall-clock time from an RGB filename — returns absolute seconds since midnight.

    Filename format: "Video_<seq>_HH_MM_SS.uuuuuu.jpg"
    """
    parts = path.stem.split("_")
    hh, mm, ss = int(parts[2]), int(parts[3]), float(parts[4])
    return hh * 3600 + mm * 60 + ss


def sorted_event_frames(event_dir: Path) -> list[tuple[Path, float]]:
    """Return event frame paths sorted by numeric timestamp, paired with seconds-from-start."""
    frames = [p for p in event_dir.iterdir() if p.suffix.lower() == ".png"]
    frames.sort(key=_event_microseconds)
    if not frames:
        return []
    t0_us = _event_microseconds(frames[0])
    return [(p, (_event_microseconds(p) - t0_us) / 1e6) for p in frames]


def sorted_rgb_frames(rgb_dir: Path) -> list[tuple[Path, float]]:
    """Return RGB frame paths sorted by wall-clock time, paired with seconds-from-start."""
    frames = [p for p in rgb_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}]
    frames.sort(key=_rgb_wallclock_seconds)
    if not frames:
        return []
    t0 = _rgb_wallclock_seconds(frames[0])
    return [(p, _rgb_wallclock_seconds(p) - t0) for p in frames]


def pair_by_time(
    rgb_frames:   list[tuple[Path, float]],
    event_frames: list[tuple[Path, float]],
    fps: float = 30.0,
) -> list[tuple[Path, Path, float]]:
    """Resample both lists onto a common time grid at the given fps.

    Both modalities are assumed to start at the same physical moment (FRED records
    them simultaneously). For each sample time t in [0, min_duration], we pick the
    RGB frame and event frame with timestamps nearest to t.

    Returns
    -------
    list of (rgb_path, event_path, t_seconds)
    """
    if not rgb_frames or not event_frames:
        return []
    duration = min(rgb_frames[-1][1], event_frames[-1][1])
    times = np.arange(0.0, duration, 1.0 / fps)

    rgb_times   = np.array([t for _, t in rgb_frames])
    event_times = np.array([t for _, t in event_frames])

    pairs: list[tuple[Path, Path, float]] = []
    for t in times:
        i_rgb   = int(np.argmin(np.abs(rgb_times   - t)))
        i_event = int(np.argmin(np.abs(event_times - t)))
        pairs.append((rgb_frames[i_rgb][0], event_frames[i_event][0], float(t)))
    return pairs
