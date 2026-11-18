"""The annotation tool's behaviour, independent of any GUI toolkit."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from jdas.dataset import Box, Dataset
from jdas.orientation import normalize_orientation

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
    lost: int = 0


class AnnotationSession:
    def __init__(self, dataset: Dataset, queue: list[str]):
        self.dataset = dataset
        self._queue = list(queue)
        self._index = 0
        self.label = dataset.labels[0]
        self.summary = Summary()
        self._load_current()

    @property
    def done(self) -> bool:
        return self._index >= len(self._queue)

    @property
    def image_name(self) -> str | None:
        return None if self.done else self._queue[self._index]

    @property
    def image_path(self) -> Path | None:
        return None if self.done else self.dataset.folder / self.image_name

    @property
    def position(self) -> tuple[int, int]:
        return self._index + 1, len(self._queue)

    def select_label(self, label: str) -> None:
        if label not in self.dataset.labels:
            raise ValueError(f"unknown label {label!r}")
        self.label = label

    def select_label_number(self, number: int) -> None:
        """Keyboard shortcut: 1 selects the first Label. Out of range is ignored."""
        if 1 <= number <= len(self.dataset.labels):
            self.label = self.dataset.labels[number - 1]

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
        # Boxes were drawn on the EXIF-rotated view; bake the rotation into the
        # file first so pixels and Annotation always agree (ADR 0003).
        normalize_orientation(self.image_path)
        self.dataset.save_annotation(self.image_name, self.boxes)
        if self.boxes:
            self.summary.annotated += 1
        else:
            self.summary.negative += 1
        self._advance()

    def skip(self) -> None:
        self.summary.skipped += 1
        self._advance()

    def lose(self) -> None:
        normalize_orientation(self.image_path)
        self.dataset.lose(self.image_name)
        self.summary.lost += 1
        self._advance()

    def _advance(self) -> None:
        self._index += 1
        self._load_current()

    def _load_current(self) -> None:
        existing = None if self.done else self.dataset.annotation(self.image_name)
        self._saved_boxes: list[Box] = existing or []
        self.boxes = list(self._saved_boxes)
