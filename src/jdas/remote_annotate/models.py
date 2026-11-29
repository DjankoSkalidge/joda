"""What the annotate page and the remote annotate server send each other (ADR 0036).

The page's types are generated from these, like the Dashboard's (ADR 0012).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoxModel(BaseModel):
    """A Box, YOLO-style: centre, width and height, normalised to the upright image (0-1)."""

    label: str
    cx: float
    cy: float
    w: float
    h: float


class EditableBox(BoxModel):
    """A Box the page edits, as the server has it now."""

    suggested: bool = Field(description="a Suggestion, as the model drew it: saved unless deleted (ADR 0045); "
                            "the page sends it back as a plain Box")


class LabelInfo(BaseModel):
    name: str
    number: int = Field(description="its place in the Label set, from 1; the keyboard shortcut for 1-9")
    color: str = Field(description="the colour it is drawn in, as in the annotate window")
    checking: bool = Field(description="whether this session checks it; Boxes of the others are locked")


class ImageInfo(BaseModel):
    name: str
    error: str | None = Field(description="why the image cannot be read; it can then only be Skipped or Discarded")


class SummaryModel(BaseModel):
    """What happened to images in this session so far."""

    annotated: int
    background: int
    skipped: int
    discarded: int
    suggested: int = Field(description="Suggestions on the images saved (ADR 0045)")
    kept: int = Field(description="of those, saved as they were suggested")


class State(BaseModel):
    """The session as it is now: the current image, its Boxes, and where in the queue it is."""

    project: str = Field(description="the Project's folder name")
    labels: list[LabelInfo] = Field(description="the whole Label set, in order")
    only: bool = Field(description="a session for some Labels only (annotate --only-labels, ADR 0034)")
    suggesting_from: str | None = Field(description="the Training run whose model suggests Boxes "
                                        "(annotate --suggest-from, ADR 0045); null: none")
    position: int = Field(description="the current image's place in the queue, from 1; total + 1 once done")
    total: int
    done: bool = Field(description="every image of the queue has been dealt with")
    image: ImageInfo | None = Field(description="null once done")
    label: str = Field(description="the Label to draw with first: the first one this image still has to be checked for")
    still_to_check: list[str] = Field(description="Labels an Incomplete image has not been checked for yet")
    locked: list[BoxModel] = Field(description="Boxes of Labels this session does not check: shown, never edited")
    boxes: list[EditableBox] = Field(description="the current image's Boxes as saved, and its Suggestions, "
                                  "which the page edits")
    can_go_back: bool
    summary: SummaryModel


class At(BaseModel):
    """Where the page thinks the session is: a request for another position is refused (409)."""

    position: int


class SaveRequest(At):
    boxes: list[BoxModel]


class ErrorDetail(BaseModel):
    detail: str
