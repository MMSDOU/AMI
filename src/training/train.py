"""Training entry point — fine-tunes YOLOv8 on FRED.

Usage
-----
Baseline (YOLOv8n, defaults):
    python -m src.training.train

Best method for FRED tiny-drone detection (YOLOv8s-p2, lower LR):
    python -m src.training.train \\
        --model yolov8s-p2.yaml --pretrained yolov8s.pt \\
        --lr0 0.001 --epochs 50 --batch 8 --cos-lr --name baseline_v3

Resume an interrupted run:
    python -m src.training.train --resume runs/detect/baseline_v3/weights/last.pt

Note: Ultralytics appends "detect/<name>" to --project automatically, so with
--project runs/detect --name baseline_v3 the save dir is runs/detect/baseline_v3/.

Why YOLOv8s-p2?
  FRED test sequences contain drones as small as ~19px at 640px resolution.
  The standard P3 head (stride=8) gives only 2.4 feature cells for a 19px object.
  The P2 head (stride=4) gives 4.75 cells — enough for reliable detection.

Why lr0=0.001?
  Default lr0=0.01 causes the model to collapse after the warmup phase on FRED.
  Observed in both YOLOv8n and YOLOv8s runs: mAP peaks at epoch 2 then drops
  to near-zero. Lower LR prevents this.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data",         default="data/processed/yolo_rgb/data.yaml")
    p.add_argument("--model",        default="yolov8n.pt",
                   help="Model weights (.pt) or architecture config (.yaml). "
                        "Use yolov8s-p2.yaml for small-object FRED training.")
    p.add_argument("--pretrained",   default=None,
                   help="Path to .pt weights to transfer into a YAML-defined model. "
                        "Use with --model yolov8s-p2.yaml --pretrained yolov8s.pt.")
    p.add_argument("--epochs",       type=int,   default=30)
    p.add_argument("--batch",        type=int,   default=16,
                   help="Batch size. Use -1 for Ultralytics auto-batch (60%% GPU VRAM).")
    p.add_argument("--imgsz",        type=int,   default=640)
    p.add_argument("--device",       default="0")
    p.add_argument("--project",      default="runs/detect")
    p.add_argument("--name",         default="baseline")
    p.add_argument("--lr0",          type=float, default=0.01,
                   help="Initial learning rate. Use 0.001 for FRED to prevent post-warmup collapse.")
    p.add_argument("--optimizer",    default="SGD",
                   help="Optimizer: SGD, Adam, AdamW, auto. Use SGD to honour --lr0.")
    p.add_argument("--cos-lr",       action="store_true",
                   help="Cosine LR schedule (recommended for FRED).")
    p.add_argument("--patience",     type=int,   default=50)
    p.add_argument("--close-mosaic", type=int,   default=10)
    p.add_argument("--resume",       default=None,
                   help="Path to last.pt to resume an interrupted run.")
    return p.parse_args()


def main() -> None:
    from ultralytics import YOLO

    args = parse_args()

    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        return

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"ERROR: data config not found: {data_path}\n"
            "Run scripts/build_dataset.py first."
        )

    model = YOLO(args.model)
    if args.pretrained:
        model.load(args.pretrained)

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        optimizer=args.optimizer,
        lr0=args.lr0,
        cos_lr=args.cos_lr,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        single_cls=True,
        val=True,
        save=True,
        plots=True,
    )

    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best}")
    print(f"mAP@0.5    : {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")


if __name__ == "__main__":
    main()
