"""What an annotate page and the server holding its session send each other (ADR 0036).

Two servers hold an AnnotationSession: `jdas annotate --remote`, for a phone or tablet, and
`jdas serve`, which shows it over the Dashboard. Both answer with these models, so the page's
types (ADR 0012) are the same for both, and the page is one component, as for a Label split
(jdas.sorting_web.models).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from jdas.annotation import AnnotationSession
from jdas.box import Box
from jdas.palette import label_color


class AnnotateBox(BaseModel):
    """A Box, YOLO-style: centre, width and height, normalised to the upright image (0-1)."""

    label: str
    cx: float
    cy: float
    w: float
    h: float
    values: dict[str, str] = Field(default={}, description="its Choice of each of its Label's Attributes that is "
                                   "set; the page sends them back as they came, and drops them when it gives the "
                                   "Box another Label (ADR 0050)")


class AnnotateEditableBox(AnnotateBox):
    """A Box the page edits, as the server has it now."""

    suggested: bool = Field(description="a Suggestion, as the model drew it: saved unless deleted (ADR 0045); "
                            "the page sends it back as a plain Box")


class AnnotateLabel(BaseModel):
    name: str
    number: int = Field(description="its place in the Label set, from 1; the keyboard shortcut for 1-9")
    color: str = Field(description="the colour it is drawn in, as in the annotate window")
    checking: bool = Field(description="whether this session checks it; Boxes of the others are locked")


class AnnotateImage(BaseModel):
    name: str
    error: str | None = Field(description="why the image cannot be read; it can then only be Skipped or Discarded")


class AnnotateCounts(BaseModel):
    """What happened to images in this session so far."""

    annotated: int
    background: int
    skipped: int
    discarded: int
    suggested: int = Field(description="Suggestions on the images saved (ADR 0045)")
    kept: int = Field(description="of those, saved as they were suggested")


class AnnotateState(BaseModel):
    """The session as it is now: the current image, its Boxes, and where in the queue it is."""

    project: str = Field(description="the Project's folder name")
    labels: list[AnnotateLabel] = Field(description="the whole Label set, in order")
    only: bool = Field(description="a session for some Labels only (annotate --only-labels, ADR 0034)")
    suggesting_from: str | None = Field(description="the Training run whose model suggests Boxes "
                                        "(annotate --suggest-from, ADR 0045); null: none")
    position: int = Field(description="the current image's place in the queue, from 1; total + 1 once done")
    total: int
    done: bool = Field(description="every image of the queue has been dealt with")
    image: AnnotateImage | None = Field(description="null once done")
    label: str = Field(description="the Label to draw with first: the first one this image still has to be checked for")
    still_to_check: list[str] = Field(description="Labels an Incomplete image has not been checked for yet")
    locked: list[AnnotateBox] = Field(description="Boxes of Labels this session does not check: shown, never edited")
    boxes: list[AnnotateEditableBox] = Field(description="the current image's Boxes as saved, and its Suggestions, "
                                  "which the page edits")
    can_go_back: bool
    summary: AnnotateCounts


class AnnotateAt(BaseModel):
    """Where the page thinks the session is: a request for another position is refused (409)."""

    position: int


class AnnotateSaveRequest(AnnotateAt):
    boxes: list[AnnotateBox]


def annotate_state(session: AnnotationSession, project: str) -> AnnotateState:
    """The session as the page gets it."""
    index, total = session.position
    image = None if session.done else AnnotateImage(name=session.image_name, error=session.error)
    return AnnotateState(
        project=project,
        labels=[AnnotateLabel(name=label, number=i + 1, color=label_color(i), checking=label in session.checking)
                for i, label in enumerate(session.pool.labels)],
        only=session.only, suggesting_from=session.suggesting_from,
        position=index, total=total, done=session.done, image=image,
        label=session.label, still_to_check=session.still_to_check,
        locked=[_box(box) for box in session.locked],
        boxes=[AnnotateEditableBox(**_box(box).model_dump(), suggested=session.is_suggestion(box))
               for box in session.boxes],
        can_go_back=session.can_go_back,
        summary=annotate_counts(session),
    )


def annotate_counts(session: AnnotationSession) -> AnnotateCounts:
    summary = session.summary
    return AnnotateCounts(annotated=summary.annotated, background=summary.background, skipped=summary.skipped,
                          discarded=summary.discarded, suggested=summary.suggested, kept=summary.kept)


def why_stale(session: AnnotationSession, position: int, previous: bool = False) -> str | None:
    """Why a change asked for at `position` cannot be done now (a second tap, another tab), or None."""
    if position != session.position[0]:
        return f"the session is at image {session.position[0]}, not {position}; it moved on"
    if previous:
        return None if session.can_go_back else "this is the session's first image"
    return "every image has been dealt with" if session.done else None


def boxes_of(request: AnnotateSaveRequest) -> list[Box]:
    return [Box(b.label, b.cx, b.cy, b.w, b.h).with_values(b.values) for b in request.boxes]


def _box(box: Box) -> AnnotateBox:
    return AnnotateBox(label=box.label, cx=box.cx, cy=box.cy, w=box.w, h=box.h, values=box.values)
