"""Generate a side-by-side demo video from a FRED test sequence.

Produces a video with three panels:
  Left  — RGB frame with RGB-model detections  (red boxes)
  Middle — Event frame with Event-model detections  (cyan boxes)
  Right  — RGB frame with Fusion detections  (green boxes)

Usage
-----
    .venv/Scripts/python.exe scripts/make_demo_video.py
    .venv/Scripts/python.exe scripts/make_demo_video.py --seq 102 --every 3 --out docs/demo_seq102.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.fusion import LateFusionDetector
from src.models.baseline import Detection
from src.data.fred_sync import sorted_rgb_frames, sorted_event_frames, pair_by_time


FRED_TEST = ROOT / "data/raw/FRED/test"

# Colour: BGR for cv2
_RED   = (50,  50,  220)
_CYAN  = (200, 180,  30)
_GREEN = (50,  200,  80)


def _draw(frame: np.ndarray, detections: list[Detection], color: tuple, label: str) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    for d in detections:
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        txt = f"{d.class_name} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw + 2, y1), color, -1)
        cv2.putText(out, txt, (x1 + 1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    # Panel label
    cv2.putText(out, label, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


def _to_bgr(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq",    default="101", help="Test sequence ID (default: 101)")
    p.add_argument("--every",  type=int, default=2, help="Use every Nth frame pair (default: 2 = half fps)")
    p.add_argument("--fps",    type=int, default=15, help="Output video FPS (default: 15)")
    p.add_argument("--conf",   type=float, default=0.15, help="Detection confidence threshold (default: 0.15)")
    p.add_argument("--width",  type=int, default=640, help="Width of each panel in pixels (default: 640)")
    p.add_argument("--out",    default=None, help="Output path (default: docs/demo_seq<ID>.mp4)")
    p.add_argument("--device", default="0", help="Device: '0' for GPU, 'cpu' for CPU (default: 0)")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frame pairs (0 = all)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seq_dir = FRED_TEST / args.seq
    if not seq_dir.exists():
        raise SystemExit(f"ERROR: sequence not found: {seq_dir}")

    rgb_list   = sorted_rgb_frames(seq_dir / "RGB")
    event_list = sorted_event_frames(seq_dir / "Event" / "Frames")
    if not rgb_list:
        raise SystemExit(f"ERROR: no RGB frames in {seq_dir / 'RGB'}")
    if not event_list:
        raise SystemExit(f"ERROR: no Event frames in {seq_dir / 'Event' / 'Frames'}")

    # Pair RGB+Event by absolute time at 30 fps, then optionally subsample.
    paired = pair_by_time(rgb_list, event_list, fps=30.0)
    pairs  = [(r, e) for r, e, _ in paired[::args.every]]
    if args.max_frames > 0:
        pairs = pairs[:args.max_frames]

    out_path = Path(args.out) if args.out else ROOT / f"docs/demo_seq{args.seq}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Sequence  : {args.seq}  ({len(pairs)} frame pairs after stride {args.every})")
    print(f"Confidence: {args.conf}")
    print(f"Device    : {args.device}")
    print(f"Output    : {out_path}")

    device = args.device if args.device != "0" else "cuda:0"
    print("\nLoading models…")
    detector = LateFusionDetector(confidence=args.conf, device=device)
    print("Models loaded. Generating video…\n")

    # Determine panel size from first frame
    sample_rgb = cv2.imread(str(rgb_list[0][0]))
    oh, ow = sample_rgb.shape[:2]
    panel_w = args.width
    panel_h = int(oh * panel_w / ow)
    total_w = panel_w * 3
    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    writer  = cv2.VideoWriter(str(out_path), fourcc, args.fps, (total_w, panel_h))

    for i, (rgb_p, ev_p) in enumerate(pairs):
        rgb_arr   = np.asarray(cv2.cvtColor(cv2.imread(str(rgb_p)),   cv2.COLOR_BGR2RGB))
        event_arr = np.asarray(cv2.cvtColor(cv2.imread(str(ev_p)),    cv2.COLOR_BGR2RGB))

        rgb_dets, event_dets, fused_dets = detector.predict(rgb_arr, event_arr)

        panel_rgb   = cv2.resize(_to_bgr(_draw(rgb_arr,   rgb_dets,   (220,  50,  50), "RGB model")),   (panel_w, panel_h))
        panel_event = cv2.resize(_to_bgr(_draw(event_arr, event_dets, ( 30, 200, 200), "Event model")), (panel_w, panel_h))
        panel_fused = cv2.resize(_to_bgr(_draw(rgb_arr,   fused_dets, ( 50, 200,  80), "Late Fusion")), (panel_w, panel_h))

        frame = np.concatenate([panel_rgb, panel_event, panel_fused], axis=1)
        writer.write(frame)

        if (i + 1) % 50 == 0:
            pct = 100 * (i + 1) / len(pairs)
            print(f"  {i+1}/{len(pairs)} frames ({pct:.0f}%)")

    writer.release()
    print(f"\nDone. Video saved to: {out_path}")
    size_mb = out_path.stat().st_size / 1e6
    print(f"File size : {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
