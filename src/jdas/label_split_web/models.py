"""What a split page and the server holding its session send each other (ADR 0046).

Two servers hold a SplitSession: `jdas split-label`, for a phone or tablet (or a tab, from the
terminal), and `jdas serve`, which shows it over the Dashboard. Both answer with these models,
so the page's types (ADR 0012) are the same for both, and the page is one component.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from jdas.box import Box
from jdas.label_split import SplitSession
from jdas.palette import label_color


class SplitBox(BaseModel):
    """A Box, YOLO-style: centre, width and height, normalised to the upright image (0-1)."""

    label: str
    cx: float
    cy: float
    w: float
    h: float


class SplitOption(BaseModel):
    label: str = Field(description="a new Label of the split")
    number: int = Field(description="its option number, from 1: the key that chooses it")
    color: str = Field(description="the colour it is drawn in, as in annotate")
    sorted: int = Field(description="Boxes this session gave it")


class SplitCounts(BaseModel):
    """What happened to Boxes in this session so far."""

    sorted: int = Field(description="Boxes given a new Label")
    deleted: int
    skipped: int


class SplitState(BaseModel):
    """The session as it is now: the Box to sort, its image, and where in the queue it is."""

    project: str = Field(description="the Project's folder name")
    old: str = Field(description="the Label being split")
    old_color: str
    options: list[SplitOption] = Field(description="the new Labels, in order")
    position: int = Field(description="the current Box's place in the queue, from 1; total + 1 once done")
    total: int
    done: bool = Field(description="every Box of the queue has been dealt with, or the split has finished")
    finished: bool = Field(description="the split has finished: no Box of the old Label is left in the Pool, "
                           "and the old Label has left the Label set")
    image: str | None = Field(description="the current Box's image; null once done")
    next_image: str | None = Field(description="the next Box's image, to fetch ahead; null at the end of the queue")
    box: SplitBox | None = Field(description="the Box to sort; null once done")
    others: list[SplitBox] = Field(description="the image's other Boxes, for context")
    colors: dict[str, str] = Field(description="the colour of every Label, to draw `others` in")
    boxes_left: int = Field(description="Boxes of the old Label left in the whole Pool, skipped ones included")
    can_go_back: bool
    summary: SplitCounts


class SplitAt(BaseModel):
    """Where the page thinks the session is: a request for another position is refused (409)."""

    position: int


class SplitSortRequest(SplitAt):
    option: int = Field(description="the option number of the new Label, from 1")


def split_state(session: SplitSession, project: str) -> SplitState:
    """The session as the page gets it."""
    index, total = session.position
    colors = {label: label_color(i) for i, label in enumerate(session.labels)}
    box = session.box
    summary = session.summary
    return SplitState(
        project=project, old=session.split.old, old_color=colors[session.split.old],
        options=[SplitOption(label=label, number=i + 1, color=colors[label], sorted=summary.sorted[label])
                 for i, label in enumerate(session.options)],
        position=index, total=total, done=session.done, finished=session.finished,
        image=session.image_name, next_image=session.next_image_name,
        box=None if box is None else _box(box),
        others=[_box(b) for b in session.others], colors=colors,
        boxes_left=session.boxes_left, can_go_back=session.can_go_back,
        summary=SplitCounts(sorted=summary.sorted_total, deleted=summary.deleted, skipped=summary.skipped),
    )


def why_stale(session: SplitSession, position: int, back: bool = False) -> str | None:
    """Why a change asked for at `position` cannot be done now (a second tap, another tab), or None."""
    if position != session.position[0]:
        return f"the session is at Box {session.position[0]}, not {position}; it moved on"
    if back:
        return None if session.can_go_back else "there is nothing to go back to"
    return "every Box has been dealt with" if session.done else None


def _box(box: Box) -> SplitBox:
    return SplitBox(label=box.label, cx=box.cx, cy=box.cy, w=box.w, h=box.h)
