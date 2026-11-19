"""Bake EXIF orientation into an image's pixels (see ADR 0003)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

ORIENTATION_TAG = 0x0112
JPEG_QUALITY = 95


def normalize_orientation(path: Path | str) -> bool:
    """Rewrite `path` upright and drop its orientation tag, if it has a rotating one.

    Returns True if the file was rewritten. Files without a rotating tag are not
    touched. Other EXIF data and the colour profile are kept.
    """
    path = Path(path)
    with Image.open(path) as image:
        orientation = image.getexif().get(ORIENTATION_TAG, 1)
        if orientation == 1:
            return False
        fmt = image.format
        icc_profile = image.info.get("icc_profile")
        upright = ImageOps.exif_transpose(image)

    exif = upright.getexif()
    exif.pop(ORIENTATION_TAG, None)
    options: dict = {"exif": exif.tobytes()}
    if icc_profile:
        options["icc_profile"] = icc_profile
    if fmt == "JPEG":
        options["quality"] = JPEG_QUALITY
    elif fmt == "WEBP":
        # Pillow's WebP default is lossy at quality 80; keep lossless files lossless.
        if _is_lossless_webp(path):
            options["lossless"] = True
        else:
            options["quality"] = JPEG_QUALITY

    # Temp file + rename, so a crash never leaves a half-written image.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=path.suffix)
    os.close(fd)
    try:
        upright.save(tmp, fmt, **options)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


def _is_lossless_webp(path: Path) -> bool:
    """Whether a WebP file's image data is lossless (a VP8L chunk) rather than lossy (VP8)."""
    with path.open("rb") as file:
        header = file.read(12)
        if header[:4] != b"RIFF" or header[8:12] != b"WEBP":
            return False
        while chunk := file.read(8):
            if len(chunk) < 8:
                return False
            fourcc, size = chunk[:4], int.from_bytes(chunk[4:], "little")
            if fourcc == b"VP8L":
                return True
            if fourcc in (b"VP8 ", b"ANMF"):
                return False
            file.seek(size + (size & 1), 1)  # chunks are padded to an even length
    return False
