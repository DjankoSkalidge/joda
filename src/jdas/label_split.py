"""Sorting a Label split's Boxes one at a time, independent of any UI (ADR 0046)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import LabelSplit, Pool
from jdas.project_log import append_event
from jdas.project_log import now as log_now


# The crop around the Box (ADR 0046), as frontend/src/label_split/region.ts draws it on the page:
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
class SplitSummary:
    """What happened to Boxes during one session."""

    sorted: dict[str, int] = field(default_factory=dict)  # Boxes given each new Label
    deleted: int = 0
    skipped: int = 0

    @property
    def sorted_total(self) -> int:
        return sum(self.sorted.values())


@dataclass
class _Step:
    """One thing done to the queue, so Back can undo it."""

    kind: str  # "sort", "delete" or "skip"
    before: Box  # the old Label's Box as it was
    after: Box | None = None  # sort: the Box it became
    at: int = 0  # delete: its place among the image's Boxes


class SplitSession:
    """The Boxes of the Label split's old Label, shown one at a time to be given a new Label.

    Each decision is saved at once. Back undoes the last one, until the split has finished:
    then the old Label has left the Label set, and there is nothing to go back to.
    """

    def __init__(self, pool: Pool):
        split = pool.label_split
        if split is None:
            raise JdasError("no Label split is in progress")
        self.pool = pool
        self.split: LabelSplit = split
        self.labels = list(pool.labels)  # the Label set as the session started, for the colours
        self._queue = pool.split_queue()
        self._index = 0
        self._steps: list[_Step] = []
        self.summary = SplitSummary(sorted={label: 0 for label in split.new})

    @property
    def options(self) -> list[str]:
        """The new Labels, in order: option 1 is the first."""
        return list(self.split.new)

    @property
    def finished(self) -> bool:
        """The last Box of the old Label was sorted: the split is over."""
        return self.pool.split_end.finished

    @property
    def done(self) -> bool:
        return self.finished or self._index >= len(self._queue)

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
        """The Box to sort now."""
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
        """Boxes of the old Label left in the whole Pool, this session's skipped ones too."""
        return 0 if self.finished else len(self.pool.split_queue())

    def path_at(self, position: int) -> Path | None:
        """The image of the Box at `position` (1 for the first) in this session's queue, or None outside it."""
        if not 1 <= position <= len(self._queue):
            return None
        return self.pool.folder / self._queue[position - 1][0]

    def sort(self, option: int) -> None:
        """Give the current Box the new Label `option` (1 for the first)."""
        if not 1 <= option <= len(self.split.new):
            raise ValueError(f"option {option} is not one of 1 to {len(self.split.new)}")
        name, box = self._current()
        label = self.split.new[option - 1]
        after = self.pool.sort_box(name, box, label)
        self._steps.append(_Step("sort", box, after))
        self.summary.sorted[label] += 1
        self._index += 1

    def delete(self) -> None:
        """Delete the current Box: it was not one of the old Label after all."""
        name, box = self._current()
        at = (self.pool.annotation(name) or []).index(box)
        self.pool.sort_box(name, box, None)
        self._steps.append(_Step("delete", box, at=at))
        self.summary.deleted += 1
        self._index += 1

    def skip(self) -> None:
        """Leave the current Box undecided, for a later session."""
        _, box = self._current()
        self._steps.append(_Step("skip", box))
        self.summary.skipped += 1
        self._index += 1

    @property
    def can_go_back(self) -> bool:
        return bool(self._steps) and not self.finished

    def back(self) -> None:
        """Undo the last decision, and show its Box again."""
        if not self.can_go_back:
            return
        step = self._steps.pop()
        self._index -= 1
        name = self._queue[self._index][0]
        if step.kind == "sort":
            assert step.after is not None
            self.pool.sort_box(name, step.after, self.split.old)
            self.summary.sorted[step.after.label] -= 1
        elif step.kind == "delete":
            self.pool.sort_box(name, step.before, None, at=step.at)
            self.summary.deleted -= 1
        else:
            self.summary.skipped -= 1

    def _current(self) -> tuple[str, Box]:
        if self.done:
            raise RuntimeError("the session is done: there is no Box to sort")
        return self._queue[self._index]


def split_label_args(folder: Path, label: str | None = None, into: list[str] | None = None,
                     remote: bool = False) -> list[str]:
    """`jdas split-label`'s arguments: start a split of `label` into `into`, or without them, continue it.

    What the Dashboard starts with --remote, and the command a session held by `jdas serve` logs
    as its own, to be run again from a terminal (ADR 0047).
    """
    args = [f"--label={label}", f"--into={','.join(into or [])}"] if label is not None else []
    return [*args, *(["--remote"] if remote else []), "--", str(folder)]


def log_split(folder: Path, started: str, command_line: str, session: SplitSession, action: str,
              dashboard: bool = False) -> None:
    """One line in the Project log; one that changed nothing is left out when it continued the split (ADR 0046).

    `dashboard`: the session was held by `jdas serve` over its page, and `command_line` is the
    command that does the same from a terminal (ADR 0047).
    """
    summary = session.summary
    if action == "continue" and not (summary.sorted_total or summary.deleted):
        return
    append_event(folder, {
        "event": "split-label", "action": action, "started": started, "ended": log_now(), "command": command_line,
        **({"dashboard": True} if dashboard else {}),
        "old": session.split.old, "new": list(session.split.new), "sorted": summary.sorted_total,
        "deleted": summary.deleted, "skipped": summary.skipped, "finished": session.finished,
    })
