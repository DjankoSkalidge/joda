"""Images as the web pages get them: upright JPEGs of a bounded size, the last few kept (ADR 0036, 0041)."""

from __future__ import annotations

import io
import threading
from pathlib import Path

from PIL import Image

from joda.annotation import read_upright

MAX_SIDE = 2560  # the longest side an image is sent with: sharp when zoomed in, small enough for Wi-Fi
JPEG_QUALITY = 85
KEPT_IMAGES = 4  # encoded images kept, so going back and forth or a prefetch costs no second encoding


class Unreadable(Exception):
    """The image cannot be read; the message says why."""


class Images:
    """Encoded images by path, the last few only."""

    def __init__(self, kept: int = KEPT_IMAGES):
        self._lock = threading.Lock()
        self._kept: dict[Path, bytes] = {}
        self._size = kept

    def get(self, path: Path) -> bytes:
        with self._lock:
            if path in self._kept:
                return self._kept[path]
        data = encode(path)
        with self._lock:
            self._kept[path] = data
            while len(self._kept) > self._size:
                del self._kept[next(iter(self._kept))]
        return data


def encode(path: Path) -> bytes:
    """`path` upright, as a JPEG at most MAX_SIDE on its longest side; Boxes are relative, so any size fits them."""
    image, error = read_upright(path)
    if image is None:
        raise Unreadable(error or f"cannot read {path.name}")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()
