"""Evaluate a trained FRED detector and print COCO-style metrics.

Usage
-----
Evaluate the best RGB baseline on the val split:
    python -m src.training.evaluate \\
        --weights runs/detect/runs/baseline_v1/weights/best.pt \\
        --data    data/processed/yolo_rgb/data.yaml \\
        --split   val

Evaluate on the FRED test sequences:
    python -m src.training.evaluate \\
        --weights runs/detect/runs/baseline_v1/weights/best.pt \\
        --data    data/processed/yolo_rgb/data.yaml \\
        --split   test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="runs/detect/runs/baseline_v1/weights/best.pt")
    p.add_argument("--data",    default="data/processed/yolo_rgb/data.yaml")
    p.add_argument("--split",   choices=["val", "test"], default="val")
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--device",  default="0")
    p.add_argument("--conf",    type=float, default=0.001,
                   help="Confidence threshold during evaluation (low value for recall).")
    p.add_argument("--iou",     type=float, default=0.6,
                   help="IoU threshold for NMS during evaluation.")
    p.add_argument("--out",     default=None,
                   help="Optional JSON file to write results to (for docs/results.md).")
    return p.parse_args()


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(
            f"ERROR: weights not found: {weights}\n"
            "Run src/training/train.py first."
        )

    model = YOLO(str(weights))
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        verbose=True,
    )

    results = {
        "weights": str(weights),
        "data": args.data,
        "split": args.split,
        "mAP50":    round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map),   4),
        "precision": round(float(metrics.box.mp),   4),
        "recall":    round(float(metrics.box.mr),   4),
    }

    print("\n" + "="*50)
    print("  FRED evaluation results")
    print("="*50)
    for k, v in results.items():
        print(f"  {k:<15}: {v}")
    print("="*50)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
