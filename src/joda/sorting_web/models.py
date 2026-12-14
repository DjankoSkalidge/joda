"""What a Sort Boxes page and the server holding its session send each other (ADR 0050).

Two servers hold a SortSession: `joda sort-boxes --remote`, for a phone or tablet, and `joda serve`,
which shows it over the Dashboard. Both answer with these models, so the page's types (ADR 0012)
are the same for both, and the page is one component.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from joda.box import Box
from joda.palette import label_color
from joda.sorting import SortSession


class SortBox(BaseModel):
    """A Box, YOLO-style: centre, width and height, normalised to the upright image (0-1)."""

    label: str
    cx: float
    cy: float
    w: float
    h: float
    values: dict[str, str] = Field(default={}, description="its Choice of each of its Label's Attributes that is set")


class SortOption(BaseModel):
    choice: str = Field(description="a Choice of the Attribute")
    number: int = Field(description="its option number, from 1: the key that chooses it")
    sorted: int = Field(description="Boxes this session gave it")


class SortCounts(BaseModel):
    """What happened to Boxes in this session so far."""

    sorted: int = Field(description="Boxes given a Choice")
    deleted: int
    skipped: int


class SortState(BaseModel):
    """The session as it is now: the Box to sort, its image, and where in the queue it is."""

    project: str = Field(description="the Project's folder name")
    label: str = Field(description="the Label whose Boxes are sorted")
    attribute: str = Field(description="the Attribute being set")
    color: str = Field(description="the Label's colour, as in annotate")
    options: list[SortOption] = Field(description="the Attribute's Choices, in order")
    position: int = Field(description="the current Box's place in the queue, from 1; total + 1 once done")
    total: int
    done: bool = Field(description="every Box of the queue has been dealt with")
    image: str | None = Field(description="the current Box's image; null once done")
    next_image: str | None = Field(description="the next Box's image, to fetch ahead; null at the end of the queue")
    box: SortBox | None = Field(description="the Box to sort, with its other values; null once done")
    others: list[SortBox] = Field(description="the image's other Boxes, for context")
    colors: dict[str, str] = Field(description="the colour of every Label, to draw `others` in")
    boxes_left: int = Field(description="Boxes of the Label with the Attribute unset in the whole Pool, skipped "
                            "ones included")
    can_go_back: bool
    summary: SortCounts


class SortAt(BaseModel):
    """Where the page thinks the session is: a request for another position is refused (409)."""

    position: int


class SortRequest(SortAt):
    option: int = Field(description="the option number of the Choice, from 1")


def sort_state(session: SortSession, project: str) -> SortState:
    """The session as the page gets it."""
    index, total = session.position
    colors = {label: label_color(i) for i, label in enumerate(session.labels)}
    box = session.box
    summary = session.summary
    return SortState(
        project=project, label=session.label, attribute=session.attribute.name, color=colors[session.label],
        options=[SortOption(choice=choice, number=i + 1, sorted=summary.sorted[choice])
                 for i, choice in enumerate(session.options)],
        position=index, total=total, done=session.done,
        image=session.image_name, next_image=session.next_image_name,
        box=None if box is None else sort_box(box),
        others=[sort_box(b) for b in session.others], colors=colors,
        boxes_left=session.boxes_left, can_go_back=session.can_go_back,
        summary=sort_counts(session),
    )


def sort_counts(session: SortSession) -> SortCounts:
    summary = session.summary
    return SortCounts(sorted=summary.sorted_total, deleted=summary.deleted, skipped=summary.skipped)


def why_stale(session: SortSession, position: int, back: bool = False) -> str | None:
    """Why a change asked for at `position` cannot be done now (a second tap, another tab), or None."""
    if position != session.position[0]:
        return f"the session is at Box {session.position[0]}, not {position}; it moved on"
    if back:
        return None if session.can_go_back else "there is nothing to go back to"
    return "every Box has been dealt with" if session.done else None


def sort_box(box: Box) -> SortBox:
    return SortBox(label=box.label, cx=box.cx, cy=box.cy, w=box.w, h=box.h, values=box.values)
