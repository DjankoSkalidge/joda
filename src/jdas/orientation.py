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
