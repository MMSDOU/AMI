"""RGB-only baseline detector — wraps Ultralytics YOLO for inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_name: str


class BaselineDetector:
    """RGB-only YOLO detector.

    Parameters
    ----------
    weights
        Path to a `.pt` file. If the path does not exist, fall back to
        Ultralytics-hosted pretrained `yolov8n.pt`.
    confidence
        Default confidence threshold (overridable per-call).
    device
        Device to pin the model to: "cuda:0", "cpu", or None (Ultralytics default).
        Pass "cpu" for the web app — keeps inference off the GPU so training
        and inference don't compete for the 6 GB VRAM.
    """

    def __init__(
        self,
        weights: str | Path = "runs/baseline/weights/best.pt",
        confidence: float = 0.25,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        weights_path = Path(weights)
        if not weights_path.exists():
            alt = Path("runs/detect") / weights_path
            weights_path = alt if alt.exists() else weights_path
        chosen = str(weights_path) if weights_path.exists() else "yolov8n.pt"

        self._model = YOLO(chosen)
        # Pin the model to the requested device ONCE — no per-call switching.
        if device is not None:
            self._model.to(device)
        self._confidence = confidence
        self._device = device
        self.weights_used = chosen

    def predict(self, rgb: np.ndarray, confidence: float | None = None) -> list[Detection]:
        """Run inference on a single RGB frame (HxWx3, uint8)."""
        results = self._model.predict(
            source=rgb,
            conf=confidence if confidence is not None else self._confidence,
            verbose=False,
        )
        out: list[Detection] = []
        if not results:
            return out
        r = results[0]
        names = r.names
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            out.append(
                Detection(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    confidence=conf,
                    class_name=names.get(cls_id, str(cls_id)),
                )
            )
        return out
