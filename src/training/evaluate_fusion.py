"""Evaluate RGB-only, Event-only, AND Late Fusion on the FRED test set.

Why this exists:
  Ultralytics' built-in `val()` only handles single-modality. For fusion we need
  a custom loop that pairs RGB+Event frames by timestamp, runs both models, and
  evaluates the NMS-merged predictions against ground truth.

  This script evaluates all three (RGB / Event / Fusion) through the SAME
  pipeline, so the three numbers are directly comparable.

Ground truth = Event_YOLO labels (event labels are more complete than RGB labels
because event camera catches motion the RGB misses). Predictions and labels live
in the same image coordinate system (1280x720), so the comparison is valid.

Usage
-----
    .venv/Scripts/python.exe -m src.training.evaluate_fusion --device cuda:0
    .venv/Scripts/python.exe -m src.training.evaluate_fusion --max-frames 200  # quick test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.fred_sync import sorted_rgb_frames, sorted_event_frames
from src.models.fusion import LateFusionDetector, _nms
from src.models.baseline import Detection


FRED_TEST = ROOT / "data/raw/FRED/test"
TEST_SEQS = ["101", "102"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device",     default="cuda:0", help="cuda:0 or cpu")
    p.add_argument("--conf",       type=float, default=0.001, help="Low conf for full PR curve")
    p.add_argument("--iou-nms",    type=float, default=0.5,   help="IoU threshold for fusion NMS")
    p.add_argument("--max-frames", type=int, default=0, help="Optional cap per sequence")
    p.add_argument("--out",        default="docs/results/fusion_test_eval.json")
    return p.parse_args()


def _read_yolo_label_xyxy(label_path: Path, img_w: int, img_h: int) -> list[list[float]]:
    """Read a YOLO-format label file and return list of [x1, y1, x2, y2] in pixels."""
    if not label_path.exists() or label_path.stat().st_size == 0:
        return []
    boxes = []
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = map(float, parts)
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        boxes.append([x1, y1, x2, y2])
    return boxes


def _dets_to_tensors(detections: list[Detection]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not detections:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,),   dtype=torch.float32),
            torch.zeros((0,),   dtype=torch.long),
        )
    boxes  = torch.tensor([[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=torch.float32)
    scores = torch.tensor([d.confidence for d in detections], dtype=torch.float32)
    labels = torch.zeros(len(detections), dtype=torch.long)  # single class "drone"
    return boxes, scores, labels


def _gt_to_tensors(gt_boxes: list[list[float]]) -> tuple[torch.Tensor, torch.Tensor]:
    if not gt_boxes:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,),   dtype=torch.long),
        )
    return (
        torch.tensor(gt_boxes, dtype=torch.float32),
        torch.zeros(len(gt_boxes), dtype=torch.long),
    )


def main() -> None:
    from torchmetrics.detection import MeanAveragePrecision

    args = parse_args()

    print("Loading models on", args.device)
    detector = LateFusionDetector(confidence=args.conf, iou_threshold=args.iou_nms, device=args.device)

    # Three independent metric objects so we can compare RGB / Event / Fusion fairly.
    common = dict(box_format="xyxy", iou_thresholds=[0.5], max_detection_thresholds=[1, 10, 100])
    metric_rgb    = MeanAveragePrecision(**common)
    metric_event  = MeanAveragePrecision(**common)
    metric_fusion = MeanAveragePrecision(**common)

    total_frames = 0
    n_gt_total   = 0
    t_start = time.time()

    for seq in TEST_SEQS:
        seq_dir = FRED_TEST / seq
        if not seq_dir.exists():
            print(f"WARNING: skipping missing seq {seq_dir}")
            continue

        rgb_list   = sorted_rgb_frames(seq_dir / "RGB")
        event_list = sorted_event_frames(seq_dir / "Event" / "Frames")
        rgb_times  = np.array([t for _, t in rgb_list])

        # For each event frame, find the nearest RGB frame in time.
        n_seq = len(event_list)
        if args.max_frames > 0:
            n_seq = min(n_seq, args.max_frames)
        print(f"\nSeq {seq}: pairing {n_seq} event frames with RGB frames…")

        for i in range(n_seq):
            ev_path, ev_t = event_list[i]
            rgb_idx = int(np.argmin(np.abs(rgb_times - ev_t)))
            rgb_path = rgb_list[rgb_idx][0]

            rgb_bgr = cv2.imread(str(rgb_path))
            ev_bgr  = cv2.imread(str(ev_path))
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            ev  = cv2.cvtColor(ev_bgr,  cv2.COLOR_BGR2RGB)
            h, w = ev.shape[:2]

            # Inference — one pass each, then NMS-merge for fusion
            rgb_dets   = detector._rgb.predict(rgb, confidence=args.conf)
            event_dets = detector._event.predict(ev, confidence=args.conf)
            fused_dets = _nms(rgb_dets + event_dets, iou_threshold=args.iou_nms)

            # Ground truth from event label (image coords share the same 1280x720 canvas)
            gt_boxes = _read_yolo_label_xyxy(seq_dir / "Event_YOLO" / (ev_path.stem + ".txt"), w, h)
            n_gt_total += len(gt_boxes)
            gt_b, gt_l = _gt_to_tensors(gt_boxes)
            target = {"boxes": gt_b, "labels": gt_l}

            for dets, metric in ((rgb_dets, metric_rgb),
                                  (event_dets, metric_event),
                                  (fused_dets, metric_fusion)):
                b, s, l = _dets_to_tensors(dets)
                metric.update([{"boxes": b, "scores": s, "labels": l}], [target])

            total_frames += 1
            if total_frames % 200 == 0:
                elapsed = time.time() - t_start
                rate = total_frames / elapsed
                eta = (len(event_list) + (len(sorted_event_frames(FRED_TEST / "102" / "Event" / "Frames")) if seq == "101" else 0) - total_frames) / rate
                print(f"  {total_frames} frames done · {rate:.1f} fps · ETA ~{eta/60:.1f} min")

    elapsed = time.time() - t_start
    print(f"\nProcessed {total_frames} frames in {elapsed/60:.1f} min  ({total_frames/elapsed:.1f} fps)")
    print(f"Total GT boxes: {n_gt_total}")

    print("\nComputing metrics…")
    res_rgb    = metric_rgb.compute()
    res_event  = metric_event.compute()
    res_fusion = metric_fusion.compute()

    def _row(label: str, r: dict) -> dict:
        return {
            "method":   label,
            "mAP_50":   round(float(r["map_50"]), 4),
            "mAP_5095": round(float(r["map"]),    4),
            "mAR_100":  round(float(r["mar_100"]),4),
        }

    summary = [
        _row("RGB-only",   res_rgb),
        _row("Event-only", res_event),
        _row("Late Fusion", res_fusion),
    ]

    print("\n" + "="*70)
    print(f"  FRED test-set evaluation  ·  {total_frames} frames  ·  IoU=0.5")
    print("="*70)
    print(f"  {'Method':<14} {'mAP@0.5':>10} {'mAP@.5:.95':>12} {'mAR@100':>10}")
    for row in summary:
        print(f"  {row['method']:<14} {row['mAP_50']:>10.4f} {row['mAP_5095']:>12.4f} {row['mAR_100']:>10.4f}")
    print("="*70)

    delta = summary[2]["mAP_50"] - summary[1]["mAP_50"]
    arrow = "increased" if delta > 0 else ("decreased" if delta < 0 else "unchanged")
    print(f"\nFusion vs Event-only mAP@0.5: {delta:+.4f}  ({arrow})")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frames_evaluated": total_frames,
        "total_gt_boxes": n_gt_total,
        "elapsed_min": round(elapsed / 60, 2),
        "iou_threshold": 0.5,
        "fusion_nms_iou": args.iou_nms,
        "confidence_threshold": args.conf,
        "results": summary,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()
