"""Render docs/images/demo.png — a side-by-side input + detection panel.

Reproducible offline alternative to a GUI screenshot of the web app:
load the baseline detector, run it on one FRED test frame, and stitch the
input next to the bbox overlay into a single PNG. Used for the Phase 1
"demo screenshot" deliverable so a teammate can see what the model does
without spinning up a browser.

Usage
-----
Default — uses baseline_v1 weights, a sample frame from FRED test seq 101:
    python scripts/render_demo.py

Custom weights / input / output:
    python scripts/render_demo.py \\
        --weights runs/detect/baseline_v1/weights/best.pt \\
        --input  data/raw/FRED/test/101/RGB/<some>.jpg \\
        --output docs/images/demo.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.baseline import BaselineDetector  # noqa: E402
from src.utils.visualize import draw_detections    # noqa: E402


CANDIDATE_WEIGHTS = [
    "runs/detect/baseline_v1/weights/best.pt",
    "runs/detect/runs/baseline_v1/weights/best.pt",   # in case Ultralytics doubles up the project segment
    "runs/detect/runs/baseline_smoke/weights/best.pt",  # fallback — archived smoke run
]


def _pick_default_weights() -> str:
    for w in CANDIDATE_WEIGHTS:
        if (ROOT / w).exists():
            return w
    return CANDIDATE_WEIGHTS[0]  # let BaselineDetector fall back to yolov8n.pt


def _pick_default_frame() -> Path:
    """Pick a deterministic FRED test frame so the demo is reproducible."""
    frames_dir = ROOT / "data" / "raw" / "FRED" / "test" / "101" / "RGB"
    if not frames_dir.exists():
        raise SystemExit(
            f"ERROR: {frames_dir} not found. Make sure data/raw/FRED is the "
            "junction to c:\\projects\\fred data."
        )
    frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not frames:
        raise SystemExit(f"ERROR: no images in {frames_dir}")
    # Take a frame ~1/3 of the way in — most sequences have a drone present there.
    return frames[len(frames) // 3]


def _label_panel(img: np.ndarray, text: str) -> np.ndarray:
    """Draw a translucent caption strip at the top of an image."""
    h, w = img.shape[:2]
    out = img.copy()
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 36), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _compose(left: np.ndarray, right: np.ndarray, gutter: int = 8) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])
    w = left.shape[1] + right.shape[1] + gutter
    canvas = np.full((h, w, 3), 240, dtype=np.uint8)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] + gutter :] = right
    return canvas


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=None, help="YOLO weights .pt file (auto-detected if omitted).")
    p.add_argument("--input", default=None, help="Path to one RGB frame (auto-picked from FRED test/101 if omitted).")
    p.add_argument("--output", default="docs/images/demo.png")
    p.add_argument("--confidence", type=float, default=0.25)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights or _pick_default_weights()
    in_path = Path(args.input) if args.input else _pick_default_frame()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Weights: {weights}")
    print(f"Input  : {in_path}")
    print(f"Output : {out_path}")

    detector = BaselineDetector(weights=weights, confidence=args.confidence)
    rgb = np.asarray(Image.open(in_path).convert("RGB"))
    detections = detector.predict(rgb)
    overlay = draw_detections(rgb, detections)

    left = _label_panel(rgb, "Input - FRED RGB frame")
    right = _label_panel(overlay, f"Detections ({len(detections)})")
    composite = _compose(left, right)

    # PIL writes RGB; cv2 expects BGR — keep array in RGB and use PIL for output.
    Image.fromarray(composite).save(out_path)
    print(f"Saved {out_path} - {composite.shape[1]}x{composite.shape[0]} px, "
          f"{len(detections)} detections")


if __name__ == "__main__":
    main()
