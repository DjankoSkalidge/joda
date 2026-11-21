"""What the Dashboard's API answers with (ADR 0012).

These models are the contract with the front end: its TypeScript types are
generated from the OpenAPI schema they produce, so renaming a field here breaks
the front-end build instead of failing quietly in the browser.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RunStateName = Literal["running", "finished", "stopped", "failed", "crashed"]


class ErrorDetail(BaseModel):
    """What every error answers with."""

    detail: str


class Session(BaseModel):
    """This server: a page that sees `started` change knows the server was restarted, and its link is old."""

    jdas_version: str
    started: str = Field(description="when this server started (ISO 8601)")


class ImageCounts(BaseModel):
    """The Pool's images by status; together they add up to `total`."""

    total: int
    annotated: int = Field(description="annotated, with at least one Box, for the whole Label set")
    negative: int = Field(description="Negative samples: annotated with zero Boxes")
    incomplete: int = Field(description="annotated, but not checked for every Label")
    unannotated: int
    lost: int


class LabelCount(BaseModel):
    label: str
    boxes: int
    images: int = Field(description="images with at least one Box of this Label")


class TestReserveSummary(BaseModel):
    __test__ = False  # not a pytest test class, despite the name

    fraction: float = Field(description="the share of images with Boxes reserved for Test")
    negative_ratio: float = Field(description="the share of the reserve that is Negative samples")
    reserved: int = Field(description="images reserved for Test that are in the folder")
    reserved_with_boxes: int
    reserved_negatives: int
    undecided: int = Field(description="annotated images not decided yet; annotate decides them")


class PoolSummary(BaseModel):
    labels: list[str] = Field(description="the Label set, in class-ID order")
    images: ImageCounts
    missing: int = Field(description="images recorded in the Metadata file but no longer in the folder")
    label_counts: list[LabelCount]
    test_reserve: TestReserveSummary


class ProjectSummary(BaseModel):
    name: str
    path: str
    pool: PoolSummary


class Scores(BaseModel):
    """Test (or val) scores for one Label, or for all of them together (label `all`)."""

    label: str
    images: int | None
    instances: int | None
    precision: float
    recall: float
    map50: float
    map50_95: float


class RunSummary(BaseModel):
    name: str
    state: RunStateName
    date: str | None = Field(description="when training started (ISO 8601)")
    ended: str | None = Field(description="when train ended, however it ended; null while running")
    error: str | None = Field(description="why the run failed, when it did")
    family: str | None
    model: str | None
    note: str | None = Field(description="why the run was made (train --note)")
    stopped_during: Literal["test", "export"] | None = Field(
        description="stopped after training, before this step was done"
    )
    split: str | None = Field(description="the Split the scores were measured on: test, or val")
    scores: Scores | None = Field(description="the overall scores; null until tested")
    test_fingerprint: str | None = Field(
        description="scores are directly comparable only between runs with the same fingerprint (ADR 0008)"
    )
    onnx: bool = Field(description="whether the model was exported to ONNX")
    pid: int | None = Field(description="the train process, while running")


class Epoch(BaseModel):
    """One row of Ultralytics' results.csv."""

    epoch: int
    precision: float | None
    recall: float | None
    map50: float | None
    map50_95: float | None
    values: dict[str, float | None] = Field(
        description="every column of the row, as Ultralytics names it; null for nan or inf (a diverged run)"
    )


class RunDetail(RunSummary):
    command: str | None
    training_set: str | None
    ultralytics_version: str | None
    settings: dict[str, str | int | float | bool | None] | None = Field(
        description="the training settings; only their plain values"
    )
    label_scores: list[Scores]
    epochs: list[Epoch] = Field(description="the epochs trained so far, from results.csv")
