"""FRED dataset loader.

Confirmed on-disk structure (examined sequence 0, 2026-05-01):

    FRED/
      train/
        <seq_id>/                     e.g. "0", "1", ...
          RGB/                        *.jpg  1280×720  30 fps
          RGB_YOLO/                   *.txt  YOLO fmt, class 0 = drone, empty = no drone
          Event/
            Frames/                   *.png  1280×720  30 fps event accumulation
            events.raw                raw Prophesee event stream (.raw)
          Event_YOLO/                 *.txt  YOLO fmt for event frames
          Removed_frames/             *.jpg  explicitly excluded from training
          coordinates.txt             bare bbox: "timestamp: x1,y1,x2,y2"
          interpolated_coordinates.txt
          tracks.txt
      test/
        <seq_id>/                     e.g. "100", "200", ...
          ... (same structure)

Key facts:
- RGB and RGB_YOLO are 1:1 by sorted filename stem (confirmed).
- Event/Frames and Event_YOLO are 1:1 by sorted filename stem (confirmed).
- RGB ≈ 3 233 frames / seq; Event ≈ 3 348 frames / seq (slight difference → pair by index).
- Empty label file = no drone present = valid negative sample.
- Only one class: 0 = drone.
- Train/test split: sequences < 100 are training; ≥ 100 are test (assumed from FRED docs;
  verify against the official FRED split file when available).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class YOLOBox:
    """One bounding box in YOLO normalised format."""
    class_id: int        # always 0 for drone
    cx: float            # centre-x  ∈ [0, 1]
    cy: float            # centre-y  ∈ [0, 1]
    w: float             # width     ∈ [0, 1]
    h: float             # height    ∈ [0, 1]

    def to_xyxy(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        """Return absolute (x1, y1, x2, y2) pixel coordinates."""
        x1 = int((self.cx - self.w / 2) * img_w)
        y1 = int((self.cy - self.h / 2) * img_h)
        x2 = int((self.cx + self.w / 2) * img_w)
        y2 = int((self.cy + self.h / 2) * img_h)
        return x1, y1, x2, y2


@dataclass
class FREDFrame:
    """One synchronised (RGB, event, labels) sample from a FRED sequence."""
    sequence_id: str
    frame_index: int
    rgb_path: Path
    event_path: Path
    boxes: list[YOLOBox] = field(default_factory=list)

    @property
    def rgb(self) -> np.ndarray:
        return np.asarray(Image.open(self.rgb_path).convert("RGB"))

    @property
    def event_frame(self) -> np.ndarray:
        return np.asarray(Image.open(self.event_path).convert("RGB"))

    @property
    def has_drone(self) -> bool:
        return len(self.boxes) > 0


# ---------------------------------------------------------------------------
# Per-sequence helpers
# ---------------------------------------------------------------------------

def _sorted_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def _read_yolo_labels(label_path: Path) -> list[YOLOBox]:
    boxes: list[YOLOBox] = []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return boxes
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            boxes.append(YOLOBox(int(parts[0]), float(parts[1]), float(parts[2]),
                                 float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return boxes


class FREDSequence:
    """Iterate over one FRED sequence directory.

    Parameters
    ----------
    seq_dir
        Path to a single sequence directory (contains RGB/, RGB_YOLO/, Event/, …).
    modality
        "rgb"   — yield RGB frames + RGB_YOLO labels.
        "event" — yield Event/Frames + Event_YOLO labels.
    """

    def __init__(self, seq_dir: str | Path, modality: str = "rgb") -> None:
        self.seq_dir = Path(seq_dir)
        self.seq_id = self.seq_dir.name
        if modality not in {"rgb", "event"}:
            raise ValueError(f"modality must be 'rgb' or 'event', got {modality!r}")
        self.modality = modality

        if modality == "rgb":
            self._img_dir = self.seq_dir / "RGB"
            self._lbl_dir = self.seq_dir / "RGB_YOLO"
        else:
            self._img_dir = self.seq_dir / "Event" / "Frames"
            self._lbl_dir = self.seq_dir / "Event_YOLO"

        self._frames = _sorted_images(self._img_dir)
        # Cross-check: label files should have same stems
        lbl_stems = {p.stem for p in self._lbl_dir.iterdir() if p.suffix == ".txt"}
        self._frames = [f for f in self._frames if f.stem in lbl_stems]

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[FREDFrame]:
        # Event/Frames and RGB don't always share the same frame count; for
        # the paired iterator we walk RGB (default) and pair events by index.
        if self.modality == "rgb":
            ev_frames = _sorted_images(self.seq_dir / "Event" / "Frames")
        else:
            ev_frames = []

        for i, img_path in enumerate(self._frames):
            lbl_path = self._lbl_dir / (img_path.stem + ".txt")
            boxes = _read_yolo_labels(lbl_path)

            # Paired event frame (by index, clipped if counts differ)
            if self.modality == "rgb" and ev_frames:
                ev_path = ev_frames[min(i, len(ev_frames) - 1)]
            else:
                ev_path = img_path  # same when modality == "event"

            yield FREDFrame(
                sequence_id=self.seq_id,
                frame_index=i,
                rgb_path=img_path if self.modality == "rgb" else ev_path,
                event_path=ev_path,
                boxes=boxes,
            )

    def statistics(self) -> dict:
        n_total = len(self._frames)
        n_pos = sum(
            1 for f in self._frames
            if (_read_yolo_labels(self._lbl_dir / (f.stem + ".txt")))
        )
        return {
            "sequence_id": self.seq_id,
            "modality": self.modality,
            "total_frames": n_total,
            "positive_frames": n_pos,
            "negative_frames": n_total - n_pos,
        }


# ---------------------------------------------------------------------------
# Multi-sequence dataset
# ---------------------------------------------------------------------------

class FREDDataset:
    """Iterate over multiple FRED sequences.

    Parameters
    ----------
    root
        Path to FRED root containing train/ and test/ subdirectories.
    split
        "train" or "test".
    modality
        "rgb" or "event".
    seq_ids
        Optional list of sequence IDs (folder names) to restrict to.
        If None, all sequences under the split directory are used.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        modality: str = "rgb",
        seq_ids: list[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.modality = modality
        split_dir = self.root / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}\n"
                "Run scripts/download_fred.py and extract sequences there first."
            )
        all_seq_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
        if seq_ids is not None:
            all_seq_dirs = [d for d in all_seq_dirs if d.name in seq_ids]
        self._sequences = [FREDSequence(d, modality) for d in all_seq_dirs]

    def __len__(self) -> int:
        return sum(len(s) for s in self._sequences)

    def __iter__(self) -> Iterator[FREDFrame]:
        for seq in self._sequences:
            yield from seq

    def sequence_ids(self) -> list[str]:
        return [s.seq_id for s in self._sequences]

    def statistics(self) -> list[dict]:
        return [s.statistics() for s in self._sequences]
