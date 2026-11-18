"""Telling whether a picture is useful for training: not blank, and optionally not blurry."""

from __future__ import annotations

import numpy as np
from PIL import Image

from jdas.media import laplacian_variance

TOO_DARK = 0.08   # mean brightness, as a share of the full range
TOO_LIGHT = 0.92
TOO_FLAT = 0.10   # gap between the 5th and 95th percentile brightness
DEFAULT_BLUR_THRESHOLD = 50.0
_BLANK_CHECK_SIDE = 256
_BLUR_CHECK_WIDTH = 640


def blank_reason(picture: Image.Image) -> str | None:
    """Why a picture is too dark, too light or too flat to train on, or None if it is fine."""
    small = picture.convert("L")
    small.thumbnail((_BLANK_CHECK_SIDE, _BLANK_CHECK_SIDE))
    brightness = np.asarray(small, dtype=np.float32) / 255
    mean = float(brightness.mean())
    if mean < TOO_DARK:
        return f"too dark (mean brightness {mean:.0%})"
    if mean > TOO_LIGHT:
        return f"too light (mean brightness {mean:.0%})"
    low, high = np.percentile(brightness, [5, 95])
    if high - low < TOO_FLAT:
        return f"too flat (brightness spread {high - low:.0%})"
    return None


def blur_score(picture: Image.Image) -> float:
    """Laplacian variance of a greyscale copy scaled to 640 px wide; higher is sharper."""
    height = max(1, round(picture.height * _BLUR_CHECK_WIDTH / picture.width))
    return laplacian_variance(picture.convert("L").resize((_BLUR_CHECK_WIDTH, height)))
