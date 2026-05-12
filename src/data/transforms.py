"""Image transforms for RGB and event frames.

Phase 1 placeholder — only resize + uint8→float normalisation. Augmentations
(flip, jitter, mosaic) land in Phase 2 once the training loop is wired up.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize HxWxC uint8 image to (height, width)."""
    h, w = size
    return np.asarray(Image.fromarray(image).resize((w, h), Image.BILINEAR))


def to_float01(image: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [0, 1]."""
    return image.astype(np.float32) / 255.0
