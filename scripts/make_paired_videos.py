"""Build a pair of synchronised RGB.mp4 and Event.mp4 from a FRED test sequence.

These two videos are the canonical "input" pair for the web UI — they have:
  - the same fps
  - the same frame count
  - the same time axis (frame i in RGB.mp4 == frame i in Event.mp4 in absolute time)

So uploading both to the web UI and processing frame-by-frame yields properly
aligned RGB + Event detections.

Usage
-----
    .venv/Scripts/python.exe scripts/make_paired_videos.py
    .venv/Scripts/python.exe scripts/make_paired_videos.py --seq 102 --fps 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.fred_sync import sorted_event_frames, sorted_rgb_frames, pair_by_time


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq",    default="101", help="Test sequence ID (default: 101)")
    p.add_argument("--fps",    type=float, default=15.0, help="Output fps (default: 15)")
    p.add_argument("--out-dir", default="docs/demo_inputs", help="Output directory (default: docs/demo_inputs)")
    p.add_argument("--width",  type=int, default=640, help="Resize each frame to this width (default: 640)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seq_dir = ROOT / "data/raw/FRED/test" / args.seq
    if not seq_dir.exists():
        raise SystemExit(f"ERROR: sequence not found: {seq_dir}")

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_list   = sorted_rgb_frames(seq_dir / "RGB")
    event_list = sorted_event_frames(seq_dir / "Event" / "Frames")

    print(f"Sequence    : {args.seq}")
    print(f"  RGB frames   : {len(rgb_list)}  ({rgb_list[0][1]:.2f}s -> {rgb_list[-1][1]:.2f}s)")
    print(f"  Event frames : {len(event_list)}  ({event_list[0][1]:.2f}s -> {event_list[-1][1]:.2f}s)")

    pairs = pair_by_time(rgb_list, event_list, fps=args.fps)
    print(f"  Paired frames at {args.fps} fps: {len(pairs)}  (~{len(pairs)/args.fps:.1f}s of video)")

    # Determine output resolution from first frame
    sample = cv2.imread(str(rgb_list[0][0]))
    oh, ow = sample.shape[:2]
    w = args.width
    h = int(oh * w / ow)
    print(f"  Resolution: {ow}x{oh} -> {w}x{h}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    rgb_path   = out_dir / f"RGB_seq{args.seq}.mp4"
    event_path = out_dir / f"Event_seq{args.seq}.mp4"
    rgb_writer   = cv2.VideoWriter(str(rgb_path),   fourcc, args.fps, (w, h))
    event_writer = cv2.VideoWriter(str(event_path), fourcc, args.fps, (w, h))

    print("\nWriting…")
    for i, (rgb_p, ev_p, t) in enumerate(pairs):
        rgb_frame = cv2.resize(cv2.imread(str(rgb_p)),   (w, h))
        ev_frame  = cv2.resize(cv2.imread(str(ev_p)),    (w, h))
        rgb_writer.write(rgb_frame)
        event_writer.write(ev_frame)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(pairs)} ({100*(i+1)/len(pairs):.0f}%)")

    rgb_writer.release()
    event_writer.release()

    print(f"\nWrote:")
    print(f"  {rgb_path}    ({rgb_path.stat().st_size/1e6:.1f} MB)")
    print(f"  {event_path}  ({event_path.stat().st_size/1e6:.1f} MB)")
    print("\nBoth videos have identical frame count, fps, and time axis — frame i in")
    print("RGB.mp4 corresponds to frame i in Event.mp4 at the same moment.")


if __name__ == "__main__":
    main()
