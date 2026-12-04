"""Sort Boxes: set one Attribute on a Label's Boxes, a Box at a time, independent of any UI (ADR 0050)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from jdas.attributes import Attribute
from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool
from jdas.project_log import append_event
from jdas.project_log import now as log_now


# The crop around the Box, as frontend/src/sorting/region.ts draws it on the page:
# a margin of this share of the Box's size on each side, and never less than this share of the image.
CROP_MARGIN = 0.5
CROP_MIN_SHARE = 0.12


def crop_around(box: Box) -> tuple[float, float, float, float]:
    """The region (left, top, width, height, normalised) the crop view shows around `box`, inside the image."""
    w = min(1.0, max(box.w * (1 + 2 * CROP_MARGIN), CROP_MIN_SHARE))
    h = min(1.0, max(box.h * (1 + 2 * CROP_MARGIN), CROP_MIN_SHARE))
    x = min(max(box.cx - w / 2, 0.0), 1 - w)
    y = min(max(box.cy - h / 2, 0.0), 1 - h)
    return x, y, w, h


@dataclass
class SortSummary:
    """What happened to Boxes during one session."""

    sorted: dict[str, int] = field(default_factory=dict)  # Boxes given each Choice
    deleted: int = 0
    skipped: int = 0

    @property
    def sorted_total(self) -> int:
        return sum(self.sorted.values())


@dataclass
class _Step:
    """One thing done to the queue, so Back can undo it."""

    kind: str  # "sort", "delete" or "skip"
    before: Box  # the Box as it was, unset
    after: Box | None = None  # sort: the Box it became
    at: int = 0  # delete: its place among the image's Boxes


class SortSession:
    """The Boxes of `label` whose Attribute `attribute` is unset, shown one at a time to be given a Choice.

    Each decision is saved at once; Back undoes the last one.
    """

    def __init__(self, pool: Pool, label: str, attribute: str):
        self.pool = pool
        self.label = label
        self.attribute: Attribute = pool.attribute(label, attribute)
        self.labels = list(pool.labels)  # the Label set, for the colours
        self._queue = pool.unset(label, attribute)
        if not self._queue:
            raise JdasError(f"every {label} Box has its {attribute} set already; nothing to sort")
        self._index = 0
        self._steps: list[_Step] = []
        self.summary = SortSummary(sorted={choice: 0 for choice in self.attribute.choices})

    @property
    def options(self) -> list[str]:
        """The Attribute's Choices, in order: option 1 is the first."""
        return list(self.attribute.choices)

    @property
    def done(self) -> bool:
        return self._index >= len(self._queue)

    @property
    def position(self) -> tuple[int, int]:
        return self._index + 1, len(self._queue)

    @property
    def image_name(self) -> str | None:
        return None if self.done else self._queue[self._index][0]

    @property
    def next_image_name(self) -> str | None:
        """The image of the Box after this one, to fetch ahead; None at the end of the queue."""
        if self.done or self._index + 1 >= len(self._queue):
            return None
        return self._queue[self._index + 1][0]

    @property
    def box(self) -> Box | None:
        """The Box to sort now, with the values it has of its Label's other Attributes."""
        return None if self.done else self._queue[self._index][1]

    @property
    def others(self) -> list[Box]:
        """The current image's other Boxes, as they are now: shown faintly, for context."""
        if self.done:
            return []
        boxes = list(self.pool.annotation(self._queue[self._index][0]) or [])
        if self.box in boxes:
            boxes.remove(self.box)
        return boxes

    @property
    def boxes_left(self) -> int:
        """Boxes of the Label with the Attribute unset in the whole Pool, this session's skipped ones too."""
        return len(self.pool.unset(self.label, self.attribute.name))

    def path_at(self, position: int) -> Path | None:
        """The image of the Box at `position` (1 for the first) in this session's queue, or None outside it."""
        if not 1 <= position <= len(self._queue):
            return None
        return self.pool.folder / self._queue[position - 1][0]

    def sort(self, option: int) -> None:
        """Give the current Box the Choice `option` (1 for the first)."""
        if not 1 <= option <= len(self.attribute.choices):
            raise ValueError(f"option {option} is not one of 1 to {len(self.attribute.choices)}")
        name, box = self._current()
        choice = self.attribute.choices[option - 1]
        after = box.with_value(self.attribute.name, choice)
        self.pool.replace_box(name, box, after)
        self._steps.append(_Step("sort", box, after))
        self.summary.sorted[choice] += 1
        self._index += 1

    def delete(self) -> None:
        """Delete the current Box: it was not one of the Label after all."""
        name, box = self._current()
        at = (self.pool.annotation(name) or []).index(box)
        self.pool.replace_box(name, box, None)
        self._steps.append(_Step("delete", box, at=at))
        self.summary.deleted += 1
        self._index += 1

    def skip(self) -> None:
        """Leave the current Box unset, for a later session."""
        _, box = self._current()
        self._steps.append(_Step("skip", box))
        self.summary.skipped += 1
        self._index += 1

    @property
    def can_go_back(self) -> bool:
        return bool(self._steps)

    def back(self) -> None:
        """Undo the last decision, and show its Box again."""
        if not self.can_go_back:
            return
        step = self._steps.pop()
        self._index -= 1
        name = self._queue[self._index][0]
        if step.kind == "sort":
            assert step.after is not None
            self.pool.replace_box(name, step.after, step.before)
            self.summary.sorted[step.after.value(self.attribute.name) or ""] -= 1
        elif step.kind == "delete":
            self.pool.replace_box(name, step.before, None, at=step.at)
            self.summary.deleted -= 1
        else:
            self.summary.skipped -= 1

    def _current(self) -> tuple[str, Box]:
        if self.done:
            raise RuntimeError("the session is done: there is no Box to sort")
        return self._queue[self._index]


def sort_boxes_args(folder: Path, label: str, attribute: str, remote: bool = False) -> list[str]:
    """`jdas sort-boxes`'s arguments for one Label's Attribute.

    What the Dashboard starts with --remote, and the command a session held by `jdas serve` logs
    as its own, to be run again from a terminal (ADR 0047).
    """
    return [f"--label={label}", f"--attribute={attribute}", *(["--remote"] if remote else []), "--", str(folder)]


def log_sort(folder: Path, started: str, command_line: str, session: SortSession, dashboard: bool = False) -> None:
    """One line in the Project log, for a session that set or deleted a Box (ADR 0050).

    `dashboard`: the session was held by `jdas serve` over its page, and `command_line` is the
    command that does the same from a terminal (ADR 0047).
    """
    summary = session.summary
    if not (summary.sorted_total or summary.deleted):
        return
    append_event(folder, {
        "event": "sort-boxes", "started": started, "ended": log_now(), "command": command_line,
        **({"dashboard": True} if dashboard else {}),
        "label": session.label, "attribute": session.attribute.name, "sorted": summary.sorted_total,
        "deleted": summary.deleted, "skipped": summary.skipped, "left": session.boxes_left,
    })

