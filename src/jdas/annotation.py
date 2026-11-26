"""The annotation tool's behaviour, independent of any GUI toolkit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from jdas.box import Box
from jdas.orientation import normalize_orientation
from jdas.pool import Pool

# Normalised coordinates are stored with this many decimals (sub-pixel for any
# realistic image size, and keeps the Metadata file readable).
PRECISION = 6


def box_from_corners(label: str, x0: float, y0: float, x1: float, y1: float) -> Box:
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    return Box(
        label,
        round((left + right) / 2, PRECISION),
        round((top + bottom) / 2, PRECISION),
        round(right - left, PRECISION),
        round(bottom - top, PRECISION),
    )


@dataclass
class Summary:
    """What happened to images during one session."""

    annotated: int = 0  # saved with at least one Box
    negative: int = 0  # saved with no Boxes
    skipped: int = 0
    discarded: int = 0


class AnnotationSession:
    """Annotating a queue of Pool images one at a time.

    `image` is the current image, upright. When it cannot be read, `image` is None and
    `error` says why: the image can then be Skipped or Discarded, but not saved.
    """

    image: Image.Image | None
    error: str | None

    def __init__(self, pool: Pool, queue: list[str]):
        self.pool = pool
        self._queue = list(queue)
        self._index = 0
        self.label = pool.labels[0]
        self.summary = Summary()
        self._load_current()

    @property
    def done(self) -> bool:
        return self._index >= len(self._queue)

    @property
    def image_name(self) -> str | None:
        return None if self.done else self._queue[self._index]

    @property
    def still_to_check(self) -> list[str]:
        """Labels the current Incomplete image has not been checked for yet."""
        if self.done:
            return []
        checked = self.pool.checked_labels(self.image_name)
        if checked is None:
            return []
        return [label for label in self.pool.labels if label not in checked]

    @property
    def image_path(self) -> Path | None:
        return None if self.done else self.pool.folder / self.image_name

    @property
    def position(self) -> tuple[int, int]:
        return self._index + 1, len(self._queue)

    def select_label(self, label: str) -> None:
        if label not in self.pool.labels:
            raise ValueError(f"unknown label {label!r}")
        self.label = label

    def select_label_number(self, number: int) -> None:
        """Keyboard shortcut: 1 selects the first Label. Out of range is ignored."""
        if 1 <= number <= len(self.pool.labels):
            self.label = self.pool.labels[number - 1]

    @property
    def has_unsaved_changes(self) -> bool:
        return self.boxes != self._saved_boxes

    def add_box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Add a Box with the current Label from two normalised corners."""
        self.boxes.append(box_from_corners(self.label, x0, y0, x1, y1))

    def undo(self) -> None:
        """Remove the most recently added Box, if any."""
        if self.boxes:
            self.boxes.pop()

    def delete_at(self, x: float, y: float) -> bool:
        """Delete the topmost (last drawn) Box containing the normalised point."""
        for i in range(len(self.boxes) - 1, -1, -1):
            box = self.boxes[i]
            if abs(x - box.cx) <= box.w / 2 and abs(y - box.cy) <= box.h / 2:
                del self.boxes[i]
                return True
        return False

    def save_next(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"{self.image_name} cannot be read, so it cannot be annotated")
        # Boxes were drawn on the EXIF-rotated view; bake the rotation into the
        # file first so pixels and Annotation always agree (ADR 0003).
        normalize_orientation(self.image_path)
        self.pool.save_annotation(self.image_name, self.boxes)
        if self.boxes:
            self.summary.annotated += 1
        else:
            self.summary.negative += 1
        self._advance()

    def skip(self) -> None:
        self.summary.skipped += 1
        self._advance()

    def discard(self) -> None:
        # An unreadable image has no pixels to make upright; it is only recorded as Discarded.
        if self.error is None:
            normalize_orientation(self.image_path)
        self.pool.discard(self.image_name)
        self.summary.discarded += 1
        self._advance()

    @property
    def can_go_back(self) -> bool:
        return self._index > 0

    def previous(self) -> None:
        """Show the image before this one in the session, with its Annotation as saved now.

        Unsaved Boxes on the current image are dropped. Saving it again replaces its
        Annotation and counts in the Summary again.
        """
        if self.can_go_back:
            self._index -= 1
            self._load_current()

    def _advance(self) -> None:
        self._index += 1
        self._load_current()

    def _load_current(self) -> None:
        self.image, self.error = (None, None) if self.done else _read_upright(self.image_path)
        existing = None if self.done else self.pool.annotation(self.image_name)
        self._saved_boxes: list[Box] = existing or []
        self.boxes = list(self._saved_boxes)
        if self.still_to_check:
            self.label = self.still_to_check[0]


def _read_upright(path: Path) -> tuple[Image.Image | None, str | None]:
    """The image upright per its EXIF tag (Boxes are relative to this view), or why it cannot be read."""
    try:
        with Image.open(path) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB"), None
    except (OSError, Image.DecompressionBombError) as e:
        return None, f"cannot read this image: {e}"
