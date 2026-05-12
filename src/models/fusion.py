"""Late-fusion detector: NMS merge of RGB-only and Event-only YOLO predictions.

Architecture:
  RGB frame  → YOLOv8s-p2 (baseline_v3)  → boxes + scores
  Event frame → YOLOv8s-p2 (baseline_event_v1) → boxes + scores
                                    ↓
                           NMS over union of both
                                    ↓
                            Final detections

This is the Phase 4 hybrid model. Late-fusion chosen over mid/early fusion
because event-only already reaches 0.80 mAP@0.5 on val (vs 0.28 for RGB),
so the fusion just adds the small complementary signal from RGB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.models.baseline import BaselineDetector, Detection


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU between one box and an array of boxes (xyxy format)."""
    xi1 = np.maximum(box[0], boxes[:, 0])
    yi1 = np.maximum(box[1], boxes[:, 1])
    xi2 = np.minimum(box[2], boxes[:, 2])
    yi2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(xi2 - xi1, 0) * np.maximum(yi2 - yi1, 0)
    area_box = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter
    return np.where(union > 0, inter / union, 0.0)


def _nms(detections: list[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    """Greedy NMS over a mixed list of detections."""
    if not detections:
        return []
    boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections])
    scores = np.array([d.confidence for d in detections])
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _iou(boxes[i], boxes[rest])
        order = rest[ious < iou_threshold]
    return [detections[i] for i in keep]


class LateFusionDetector:
    """RGB + Event late-fusion detector.

    Parameters
    ----------
    rgb_weights
        Path to RGB YOLOv8s-p2 weights (.pt).
    event_weights
        Path to Event YOLOv8s-p2 weights (.pt).
    confidence
        Default confidence threshold applied to both sub-models.
    iou_threshold
        IoU threshold for NMS when merging predictions.
    device
        "cpu" or "cuda:0". Both sub-models run on the same device.
    """

    RGB_WEIGHTS   = "runs/detect/runs/detect/baseline_v3-2/weights/best.pt"
    EVENT_WEIGHTS = "runs/detect/runs/detect/baseline_event_v1-2/weights/best.pt"

    def __init__(
        self,
        rgb_weights: str | Path = RGB_WEIGHTS,
        event_weights: str | Path = EVENT_WEIGHTS,
        confidence: float = 0.25,
        iou_threshold: float = 0.5,
        device: str | None = "cpu",
    ) -> None:
        self._rgb   = BaselineDetector(weights=rgb_weights,   confidence=confidence, device=device)
        self._event = BaselineDetector(weights=event_weights, confidence=confidence, device=device)
        self._conf  = confidence
        self._iou   = iou_threshold

    def predict(
        self,
        rgb_frame: np.ndarray,
        event_frame: np.ndarray,
        confidence: float | None = None,
    ) -> tuple[list[Detection], list[Detection], list[Detection]]:
        """Run fusion detection on an RGB + Event frame pair.

        Returns
        -------
        rgb_dets
            Detections from the RGB model alone.
        event_dets
            Detections from the Event model alone.
        fused_dets
            NMS-merged result from both models.
        """
        conf = confidence if confidence is not None else self._conf
        rgb_dets   = self._rgb.predict(rgb_frame,   confidence=conf)
        event_dets = self._event.predict(event_frame, confidence=conf)
        fused_dets = _nms(rgb_dets + event_dets, iou_threshold=self._iou)
        return rgb_dets, event_dets, fused_dets
