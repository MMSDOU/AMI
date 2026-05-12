"""Visualisation helpers — draw bounding boxes on a frame."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from src.models.baseline import Detection


def draw_detections(
    image: np.ndarray,
    detections: Iterable[Detection],
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of `image` with detection bounding boxes drawn on it."""
    out = image.copy()
    for det in detections:
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(out, p1, p2, color, thickness)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(
            out, label, (p1[0], max(0, p1[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )
    return out
