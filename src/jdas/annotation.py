"""The annotation tool's behaviour, independent of any GUI toolkit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from jdas.box import Box
from jdas.orientation import normalize_orientation
from jdas.pool import Pool
from jdas.project_log import append_event
from jdas.project_log import now as log_now

# Normalised coordinates are stored with this many decimals (sub-pixel for any
# realistic image size, and keeps the Metadata file readable).
PRECISION = 6

# A Suggestion that overlaps a saved Box of its Label this much (IoU) is that Box already.
SAME_OBJECT_IOU = 0.5

# What gives an upright image's Suggestions (ADR 0045): Boxes over their Labels' thresholds.
Suggest = Callable[[Image.Image], list[Box]]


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
    background: int = 0  # saved with no Boxes
    skipped: int = 0
    discarded: int = 0
    suggested: int = 0  # Suggestions on the images saved (ADR 0045)
    kept: int = 0  # of those, saved as they were suggested


class AnnotationSession:
    """Annotating a queue of Pool images one at a time.

    `image` is the current image, upright. When it cannot be read, `image` is None and
    `error` says why: the image can then be Skipped or Discarded, but not saved.
    """

    image: Image.Image | None
    error: str | None

    def __init__(self, pool: Pool, queue: list[str], only: list[str] | None = None,
                 suggest: Suggest | None = None, suggesting_from: str | None = None):
        """`only`: check the images for these Labels only, leaving the others' Boxes locked (ADR 0034).

        `suggest`: start each image with Suggestions, Boxes drawn by a model, which Save & Next keeps
        as they are unless deleted (ADR 0045); `suggesting_from` names where they come from.
        """
        self.pool = pool
        self._suggest = suggest
        self.suggesting_from = suggesting_from
        if only is not None and (unknown := [label for label in only if label not in pool.labels]):
            raise ValueError(f"not in the Label set: {', '.join(unknown)}")
        # The Labels this session checks, in Label set order; every Label without `only`.
        self.checking = [label for label in pool.labels if only is None or label in only]
        self.only = only is not None
        self._queue = list(queue)
        self._index = 0
        self.label = self.checking[0]
        self.summary = Summary()
        self._load_current()

    @property
    def done(self) -> bool:
        return self._index >= len(self._queue)

    @property
    def image_name(self) -> str | None:
        return None if self.done else self._current()

    def _current(self) -> str:
        """The current image; asking for one once the session is done is a mistake, said as such."""
        if self.done:
            raise RuntimeError("the session is done: there is no current image")
        return self._queue[self._index]

    @property
    def still_to_check(self) -> list[str]:
        """Labels the current Incomplete image has not been checked for yet."""
        if self.done:
            return []
        name = self._current()
        if self.pool.checked_labels(name) is None:
            return []
        return self.pool.still_to_check(name, self.pool.labels)

    @property
    def image_path(self) -> Path | None:
        return None if self.done else self.pool.folder / self._current()

    @property
    def position(self) -> tuple[int, int]:
        return self._index + 1, len(self._queue)

    def select_label(self, label: str) -> None:
        if label not in self.checking:
            raise ValueError(f"label {label!r} is not being checked")
        self.label = label

    def select_label_number(self, number: int) -> None:
        """Keyboard shortcut: 1 selects the Label set's first Label. Out of range, or not being checked, is ignored."""
        if 1 <= number <= len(self.pool.labels) and self.pool.labels[number - 1] in self.checking:
            self.label = self.pool.labels[number - 1]

    def is_suggestion(self, box: Box) -> bool:
        """Whether `box` is one of the current image's Suggestions, as the model drew it."""
        return box in self.suggestions

    @property
    def has_unsaved_changes(self) -> bool:
        return self.boxes != self._saved_boxes

    def add_box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Add a Box with the current Label from two normalised corners."""
        self.boxes.append(box_from_corners(self.label, x0, y0, x1, y1))

    def set_boxes(self, boxes: list[Box]) -> None:
        """Replace the current image's editable Boxes, as edited elsewhere (the annotate page).

        Every Box must be tagged with a Label this session checks and lie on the image; the
        locked Boxes stay as they are. Nothing changes when one Box is refused.
        """
        checked = []
        for box in boxes:
            if box.label not in self.checking:
                raise ValueError(f"a Box with Label {box.label!r}, which this session does not check")
            if not (box.w > 0 and box.h > 0):
                raise ValueError(f"a {box.label} Box without width or height")
            left, top = box.cx - box.w / 2, box.cy - box.h / 2
            right, bottom = box.cx + box.w / 2, box.cy + box.h / 2
            slack = 10 ** -PRECISION  # rounding on either side
            if left < -slack or top < -slack or right > 1 + slack or bottom > 1 + slack:
                raise ValueError(f"a {box.label} Box that reaches past the image's edge")
            placed = box_from_corners(box.label, max(left, 0), max(top, 0), min(right, 1), min(bottom, 1))
            checked.append(placed.with_values(self._kept_values(box)))
        self.boxes = checked

    def _kept_values(self, box: Box) -> dict[str, str]:
        """The values `box` carries that its Label defines (ADR 0050).

        Moving a Box keeps them; giving it another Label drops them.
        """
        defined = {attribute.name: attribute.choices for attribute in self.pool.attributes(box.label)}
        return {name: choice for name, choice in box.values.items() if choice in defined.get(name, ())}

    def save_with(self, boxes: list[Box]) -> None:
        """Save the image with these Boxes, as edited on a page (none: a Background image), and go on."""
        if self.error is not None:
            raise ValueError(f"{self._current()} cannot be read, so it cannot be saved; Skip or Discard it")
        self.set_boxes(boxes)
        self.save_next()

    def path_at(self, position: int) -> Path | None:
        """The image at `position` (1 for the first) in this session's queue, or None outside it."""
        if not 1 <= position <= len(self._queue):
            return None
        return self.pool.folder / self._queue[position - 1]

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
        name = self._current()
        if self.error is not None:
            raise RuntimeError(f"{name} cannot be read, so it cannot be annotated")
        # Boxes were drawn on the EXIF-rotated view; bake the rotation into the
        # file first so pixels and Annotation always agree (ADR 0003).
        normalize_orientation(self.pool.folder / name)
        self.pool.save_annotation(name, [*self.locked, *self.boxes],
                                  checked=self.checking if self.only else None)
        self.summary.suggested += len(self.suggestions)
        self.summary.kept += sum(1 for box in self.suggestions if box in self.boxes)
        if self.boxes:
            self.summary.annotated += 1
        else:
            self.summary.background += 1
        self._advance()

    def skip(self) -> None:
        self.summary.skipped += 1
        self._advance()

    def discard(self) -> None:
        name = self._current()
        # An unreadable image has no pixels to make upright; it is only recorded as Discarded.
        if self.error is None:
            normalize_orientation(self.pool.folder / name)
        self.pool.discard(name)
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
        if self.done:
            self.image, self.error, existing = None, None, []
        else:
            name = self._current()
            self.image, self.error = read_upright(self.pool.folder / name)
            existing = self.pool.annotation(name) or []
        # Boxes of Labels this session does not check are shown, but locked: never edited, kept on saving.
        self.locked: list[Box] = [box for box in existing if box.label not in self.checking]
        self._saved_boxes: list[Box] = [box for box in existing if box.label in self.checking]
        self.boxes = list(self._saved_boxes)
        self.suggestions: list[Box] = self._suggestions()
        self.boxes += self.suggestions
        if to_check := [label for label in self.still_to_check if label in self.checking]:
            self.label = to_check[0]


    def _suggestions(self) -> list[Box]:
        """The model's Boxes for the Labels this image is still to be checked for, but for ones already there.

        An image already checked for a Label keeps that check as it is: going back, or --redo, suggests
        nothing for it, so a Suggestion deleted before is not brought back.
        """
        if self._suggest is None or self.image is None:
            return []
        checked = self.pool.checked_labels(self._current()) or []
        wanted = [label for label in self.checking if label not in checked]
        return [
            box for box in self._suggest(self.image)
            if box.label in wanted
            and not any(iou(box, saved) >= SAME_OBJECT_IOU for saved in self._saved_boxes if saved.label == box.label)
        ]


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two Boxes."""
    width = min(a.cx + a.w / 2, b.cx + b.w / 2) - max(a.cx - a.w / 2, b.cx - b.w / 2)
    height = min(a.cy + a.h / 2, b.cy + b.h / 2) - max(a.cy - a.h / 2, b.cy - b.h / 2)
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / (a.w * a.h + b.w * b.h - overlap)


def read_upright(path: Path) -> tuple[Image.Image | None, str | None]:
    """The image upright per its EXIF tag (Boxes are relative to this view), or why it cannot be read."""
    try:
        with Image.open(path) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB"), None
    except (OSError, Image.DecompressionBombError) as e:
        return None, f"cannot read this image: {e}"


def log_annotate(folder: Path, started: str, command_line: str, summary: Summary, added: list[str],
                 only: list[str] | None, suggesting_from: str | None, dashboard: bool = False) -> None:
    """One line in the Project log, unless the session changed nothing (ADR 0016).

    `dashboard`: the session was held by `jdas serve` over its page, and `command_line` is the
    command that does the same from a terminal (ADR 0047).
    """
    if not (summary.annotated or summary.background or summary.discarded or added):
        return
    append_event(folder, {
        "event": "annotate", "started": started, "ended": log_now(), "command": command_line,
        **({"dashboard": True} if dashboard else {}),
        "annotated": summary.annotated, "background": summary.background, "discarded": summary.discarded,
        "skipped": summary.skipped, "added_labels": added,
        "checked_labels": only,  # null: every Label (ADR 0034)
        **({"run": suggesting_from, "suggested": summary.suggested, "kept": summary.kept}
           if suggesting_from is not None else {}),  # ADR 0045
    })
