"""Tests for the FRED loader.

Tier 1 — pure unit tests: run always, no data needed.
Tier 2 — integration tests: run only when sequence 0 is present at
          data/raw/FRED/train/0/  (skipped otherwise, not failures).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.fred_loader import (
    FREDDataset,
    FREDSequence,
    YOLOBox,
    _read_yolo_labels,
)

# ---------------------------------------------------------------------------
# Shared fixture path
# ---------------------------------------------------------------------------

SEQ0 = Path("data/raw/FRED/train/0")


def seq0_available() -> bool:
    return (SEQ0 / "RGB").exists() and (SEQ0 / "RGB_YOLO").exists()


# ---------------------------------------------------------------------------
# Tier 1: unit tests (no data required)
# ---------------------------------------------------------------------------

def test_yolobox_to_xyxy_basic():
    box = YOLOBox(class_id=0, cx=0.5, cy=0.5, w=0.1, h=0.2)
    x1, y1, x2, y2 = box.to_xyxy(1280, 720)
    assert x1 == 576 and x2 == 704
    assert y1 == 288 and y2 == 432


def test_yolobox_to_xyxy_clipped_at_image_edge():
    # box centred at top-left corner
    box = YOLOBox(class_id=0, cx=0.0, cy=0.0, w=0.1, h=0.1)
    x1, y1, x2, y2 = box.to_xyxy(1280, 720)
    assert x1 < 0 or x1 == 0  # may be negative before clipping
    assert y1 < 0 or y1 == 0


def test_read_yolo_labels_positive(tmp_path: Path):
    lbl = tmp_path / "frame.txt"
    lbl.write_text("0 0.5 0.5 0.1 0.2\n")
    boxes = _read_yolo_labels(lbl)
    assert len(boxes) == 1
    assert boxes[0].class_id == 0
    assert abs(boxes[0].cx - 0.5) < 1e-9
    assert abs(boxes[0].w - 0.1) < 1e-9


def test_read_yolo_labels_empty_file(tmp_path: Path):
    lbl = tmp_path / "frame.txt"
    lbl.write_text("")
    assert _read_yolo_labels(lbl) == []


def test_read_yolo_labels_multiple_boxes(tmp_path: Path):
    lbl = tmp_path / "frame.txt"
    lbl.write_text("0 0.3 0.4 0.05 0.06\n0 0.7 0.8 0.04 0.05\n")
    boxes = _read_yolo_labels(lbl)
    assert len(boxes) == 2


def test_read_yolo_labels_skips_malformed(tmp_path: Path):
    lbl = tmp_path / "frame.txt"
    lbl.write_text("0 0.5 0.5 0.1 0.2\nnot valid\n0 0.6 0.6 0.1 0.1\n")
    boxes = _read_yolo_labels(lbl)
    assert len(boxes) == 2


# ---------------------------------------------------------------------------
# Tier 2: integration tests — skipped when sequence 0 is not available
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not seq0_available(), reason="FRED sequence 0 not in data/raw/FRED/train/0")
def test_fred_sequence_len():
    seq = FREDSequence(SEQ0, modality="rgb")
    assert len(seq) > 3000, "Sequence 0 should have >3000 RGB frames"


@pytest.mark.skipif(not seq0_available(), reason="FRED sequence 0 not in data/raw/FRED/train/0")
def test_fred_sequence_yields_correct_types():
    seq = FREDSequence(SEQ0, modality="rgb")
    frame = next(iter(seq))
    assert frame.sequence_id == "0"
    assert frame.frame_index == 0
    assert frame.rgb_path.exists()
    assert frame.event_path.exists()
    assert isinstance(frame.boxes, list)


@pytest.mark.skipif(not seq0_available(), reason="FRED sequence 0 not in data/raw/FRED/train/0")
def test_fred_frame_rgb_array_shape():
    seq = FREDSequence(SEQ0, modality="rgb")
    frame = next(iter(seq))
    rgb = frame.rgb
    assert isinstance(rgb, np.ndarray)
    assert rgb.shape == (720, 1280, 3)
    assert rgb.dtype == np.uint8


@pytest.mark.skipif(not seq0_available(), reason="FRED sequence 0 not in data/raw/FRED/train/0")
def test_fred_sequence_has_positive_and_negative_frames():
    seq = FREDSequence(SEQ0, modality="rgb")
    stats = seq.statistics()
    assert stats["positive_frames"] > 0, "Sequence 0 must contain frames with drones"
    assert stats["negative_frames"] > 0, "Sequence 0 must contain frames without drones"


@pytest.mark.skipif(not seq0_available(), reason="FRED sequence 0 not in data/raw/FRED/train/0")
def test_fred_dataset_wraps_sequences():
    ds = FREDDataset("data/raw/FRED", split="train", modality="rgb")
    assert "0" in ds.sequence_ids()
    assert len(ds) > 0


@pytest.mark.skipif(not seq0_available(), reason="FRED sequence 0 not in data/raw/FRED/train/0")
def test_fred_dataset_seq_id_filter():
    ds = FREDDataset("data/raw/FRED", split="train", seq_ids=["0"])
    assert ds.sequence_ids() == ["0"]
