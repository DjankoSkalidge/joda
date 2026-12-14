"""Reading Source Media: finding photos and videos, grabbing video frames, measuring detail.

Copied from another tool (its library, frames and pictures modules) when dataset-picker
moved here as add-to-pool; the two copies are independent.
"""

from __future__ import annotations

import enum
import fnmatch
import io
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from joda.atomic import atomic_replace
from joda.image_formats import IMAGE_EXTENSIONS

# Files another tool writes into a media library; never picked as Source Media.
RESERVED_FILENAMES = frozenset({"profile.png"})

# Images read but never trained on: add-to-pool rewrites them as JPEG, inspect only shows them.
SOURCE_IMAGE_EXTENSIONS = IMAGE_EXTENSIONS | {".gif"}
VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv"})
_FFMPEG_TIMEOUT_SECONDS = 60


class MediaTypes(enum.Enum):
    """Which kinds of Source Media to pick from."""

    IMAGES = "images"
    VIDEOS = "videos"
    BOTH = "both"


@dataclass(frozen=True)
class SourceMedia:
    images: list[Path]
    videos: list[Path]


def source_media_by_folder(
    root: Path,
    ignore: frozenset[str] = frozenset(),
    prune: Callable[[Path], bool] = lambda folder: False,
) -> dict[Path, SourceMedia]:
    """The images and videos under `root`, keyed by the folder that directly holds them.

    Only folders holding Source Media appear, in sorted order. Hidden files and
    folders, reserved filenames and filenames matching a glob pattern in
    `ignore` (compared without case) are left out, and so is every subfolder
    for which `prune` is true, along with everything below it.
    """
    patterns = [pattern.lower() for pattern in ignore]

    def skipped(filename: str) -> bool:
        name = filename.lower()
        return name in RESERVED_FILENAMES or any(fnmatch.fnmatchcase(name, p) for p in patterns)

    found: dict[Path, SourceMedia] = {}
    for folder, subfolders, filenames in root.walk():
        subfolders[:] = sorted(
            name for name in subfolders if not name.startswith(".") and not prune(folder / name)
        )
        media = SourceMedia(images=[], videos=[])
        for filename in sorted(filenames):
            if filename.startswith(".") or skipped(filename):
                continue
            extension = Path(filename).suffix.lower()
            if extension in SOURCE_IMAGE_EXTENSIONS:
                media.images.append(folder / filename)
            elif extension in VIDEO_EXTENSIONS:
                media.videos.append(folder / filename)
        if media.images or media.videos:
            found[folder] = media
    return dict(sorted(found.items()))


@dataclass(frozen=True)
class VideoInfo:
    """What ffprobe can tell about a video; None where it cannot tell."""

    duration: float | None  # seconds
    width: int | None
    height: int | None
    frames: int | None = None


def probe_video(video: Path) -> VideoInfo:
    """Length, frame size and frame count of a video, from one ffprobe call."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "format=duration:stream=width,height,nb_frames,avg_frame_rate",
             "-of", "json", str(video)],
            capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT_SECONDS, check=False,
        )
        data = json.loads(result.stdout or "{}")
    except (OSError, subprocess.SubprocessError, ValueError):
        return VideoInfo(None, None, None)
    stream = (data.get("streams") or [{}])[0]
    duration = _number(data.get("format", {}).get("duration"), float)
    return VideoInfo(
        duration=duration,
        width=_number(stream.get("width"), int),
        height=_number(stream.get("height"), int),
        frames=_frame_count(stream, duration),
    )


def _frame_count(stream: dict, duration: float | None) -> int | None:
    """The stream's frame count, or its length times its frame rate when the container does not say."""
    frames = _number(stream.get("nb_frames"), int)
    if frames is not None:
        return frames
    numerator, _, denominator = str(stream.get("avg_frame_rate", "")).partition("/")
    rate = _number(numerator, float)
    per = _number(denominator or "1", float)
    if duration is None or not rate or not per:
        return None
    return round(duration * rate / per)


def _number(value, kind):
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def frame_at(video: Path, seconds: float) -> Image.Image | None:
    """One frame of a video, or None when it cannot be read."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(video),
             "-frames:v", "1", "-f", "image2pipe", "-c:v", "bmp", "-"],
            capture_output=True, timeout=_FFMPEG_TIMEOUT_SECONDS, check=False,
        )
        if not result.stdout:
            return None
        return Image.open(io.BytesIO(result.stdout)).convert("RGB")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def laplacian_variance(grey: Image.Image) -> float:
    """How much fine detail a greyscale picture has; blurry pictures score low."""
    pixels = np.asarray(grey, dtype=np.float32)
    laplacian = (
        pixels[1:-1, :-2] + pixels[1:-1, 2:] + pixels[:-2, 1:-1] + pixels[2:, 1:-1]
        - 4 * pixels[1:-1, 1:-1]
    )
    return float(laplacian.var())


def save_jpeg(picture: Image.Image, destination: Path, quality: int = 95) -> None:
    """Write a JPEG without metadata, under a temporary name first so a crash never leaves half a file."""
    with atomic_replace(destination) as temporary:
        picture.save(temporary, format="JPEG", quality=quality)
