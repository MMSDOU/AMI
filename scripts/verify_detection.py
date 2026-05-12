"""Sanity-check: run RGB / Event / Fusion on a known drone-positive frame
and overlay ground-truth box for visual comparison.

Picks a real drone-positive frame (non-empty Event_YOLO label) from test seq 101.
Saves an annotated grid PNG to docs/verify_detection_<frame>.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.fusion import LateFusionDetector
from src.models.baseline import Detection


SEQ_DIR  = ROOT / "data/raw/FRED/test/101"
EVENT_TS = 50000000  # 50 seconds — known drone-positive area (we'll find nearest)


def _parse_event_us(p: Path) -> int:
    return int(p.stem.rsplit("_", 1)[-1])


def _find_drone_event_frame(target_us: int) -> Path:
    """Find the drone-positive event frame nearest to target_us microseconds."""
    yolo_dir = SEQ_DIR / "Event_YOLO"
    positive = [p for p in yolo_dir.glob("*.txt") if p.stat().st_size > 0]
    if not positive:
        raise SystemExit("No drone-positive event labels found")
    nearest = min(positive, key=lambda p: abs(_parse_event_us(p) - target_us))
    return (SEQ_DIR / "Event" / "Frames" / (nearest.stem + ".png"))


def _read_yolo_label(label_path: Path, img_w: int, img_h: int) -> list[tuple]:
    out = []
    if not label_path.exists() or label_path.stat().st_size == 0:
        return out
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = map(float, parts)
        x1 = int((cx - w/2) * img_w); y1 = int((cy - h/2) * img_h)
        x2 = int((cx + w/2) * img_w); y2 = int((cy + h/2) * img_h)
        out.append((x1, y1, x2, y2))
    return out


def _draw(img_rgb: np.ndarray, detections: list[Detection], gt_boxes: list[tuple],
          color: tuple, label: str) -> np.ndarray:
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()
    # Ground truth in yellow
    for x1, y1, x2, y2 in gt_boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(out, "GT", (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    # Detections in the panel colour
    for d in detections:
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{d.confidence:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.putText(out, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out


def _find_nearest_rgb(target_us: int) -> Path:
    """Find RGB frame whose seconds-from-first-frame is closest to target_us/1e6."""
    rgb_dir = SEQ_DIR / "RGB"
    rgb_files = sorted(rgb_dir.glob("*.jpg"))  # wall-clock format sorts correctly
    if not rgb_files:
        raise SystemExit("No RGB frames found")

    def _wallclock_seconds(p: Path) -> float:
        # e.g. "Video_101_18_31_06.032617" -> hh*3600 + mm*60 + ss.uuuuuu
        parts = p.stem.split("_")
        hh, mm, ss = int(parts[2]), int(parts[3]), float(parts[4])
        return hh * 3600 + mm * 60 + ss

    t0 = _wallclock_seconds(rgb_files[0])
    target_s = target_us / 1e6
    nearest = min(rgb_files, key=lambda p: abs((_wallclock_seconds(p) - t0) - target_s))
    return nearest


def main() -> None:
    print("Loading models on GPU…")
    detector = LateFusionDetector(confidence=0.10, device="cuda:0")

    event_path = _find_drone_event_frame(EVENT_TS)
    event_us   = _parse_event_us(event_path)
    rgb_path   = _find_nearest_rgb(event_us)
    print(f"\nPicked drone-positive frame:")
    print(f"  Event : {event_path.name}  (at {event_us/1e6:.3f}s)")
    print(f"  RGB   : {rgb_path.name}  (paired by timestamp)")

    rgb_arr   = cv2.cvtColor(cv2.imread(str(rgb_path)),   cv2.COLOR_BGR2RGB)
    event_arr = cv2.cvtColor(cv2.imread(str(event_path)), cv2.COLOR_BGR2RGB)

    # Ground-truth boxes
    h, w = event_arr.shape[:2]
    gt_event = _read_yolo_label(SEQ_DIR / "Event_YOLO" / (event_path.stem + ".txt"), w, h)
    gt_rgb   = _read_yolo_label(SEQ_DIR / "RGB_YOLO"   / (rgb_path.stem   + ".txt"), w, h)
    print(f"  GT boxes: event={len(gt_event)}  rgb={len(gt_rgb)}")

    # Inference
    rgb_dets, event_dets, fused_dets = detector.predict(rgb_arr, event_arr)
    print(f"\nDetections:")
    print(f"  RGB model  : {len(rgb_dets)}   {[f'{d.confidence:.2f}' for d in rgb_dets]}")
    print(f"  Event model: {len(event_dets)} {[f'{d.confidence:.2f}' for d in event_dets]}")
    print(f"  Fusion     : {len(fused_dets)} {[f'{d.confidence:.2f}' for d in fused_dets]}")

    # Build 2x2 grid
    panel_rgb   = _draw(rgb_arr,   rgb_dets,   gt_rgb,   (50,  50, 220), "RGB model")
    panel_event = _draw(event_arr, event_dets, gt_event, (200, 180, 30), "Event model")
    panel_fused = _draw(rgb_arr,   fused_dets, gt_rgb,   (50, 200,  80), "Late Fusion (on RGB)")
    panel_gt    = _draw(event_arr, [],         gt_event, (0,   255, 255), "Ground truth (Event)")

    row1 = np.concatenate([panel_rgb,   panel_event], axis=1)
    row2 = np.concatenate([panel_fused, panel_gt],    axis=1)
    grid = np.concatenate([row1, row2], axis=0)

    out_path = ROOT / f"docs/verify_detection_{event_us}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"\nSaved: {out_path}")
    print("Yellow box = ground truth.  Model boxes are in the panel colour.")


if __name__ == "__main__":
    main()
