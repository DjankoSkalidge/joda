"""What the Dashboard's API answers with (ADR 0012).

These models are the contract with the front end: its TypeScript types are
generated from the OpenAPI schema they produce, so renaming a field here breaks
the front-end build instead of failing quietly in the browser.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from joda.add_to_pool.shares import ShareType
from joda.media import MediaTypes

AttributeAction = Literal["add", "rename", "add-choice", "rename-choice", "remove-choice", "delete"]  # ADR 0050
RunStateName = Literal["running", "finished", "stopped", "failed", "crashed"]
# A Test reserve's Background ratio: a share, or "proportional", the same share of the Background images as of
# the images with Boxes (ADR 0037)
BackgroundRatio = Annotated[float, Field(ge=0, lt=1)] | Literal["proportional"]


class ErrorDetail(BaseModel):
    """What every error answers with."""

    detail: str


class Session(BaseModel):
    """This server: a page that sees `started` change knows the server was restarted, and its link is old."""

    joda_version: str
    started: str = Field(description="when this server started (ISO 8601)")


class ImageCounts(BaseModel):
    """The Pool's images by status; together they add up to `total`."""

    total: int
    annotated: int = Field(description="annotated, with at least one Box, for the whole Label set")
    background: int = Field(description="Background images: annotated with zero Boxes")
    incomplete: int = Field(description="annotated, but not checked for every Label")
    unannotated: int
    discarded: int = Field(description="never part of a Training set")


class ChoiceCount(BaseModel):
    choice: str
    boxes: int = Field(description="Boxes of the Label with this Choice")


class AttributeCount(BaseModel):
    """One of a Label's Attributes, and how far its Boxes are sorted (ADR 0050)."""

    name: str
    choices: list[ChoiceCount] = Field(description="its Choices, in order, with their Boxes")
    unset: int = Field(description="Boxes of the Label without a value for it")


class LabelCount(BaseModel):
    label: str
    boxes: int
    images: int = Field(description="images with at least one Box of this Label")
    checked: int = Field(description="annotated images checked for this Label (its Checked Labels hold it)")
    to_check: int = Field(description="annotated images not checked for this Label yet (ADR 0034)")
    attributes: list[AttributeCount] = Field(default=[], description="its Attributes, in the order they were added")


class TestReserveSummary(BaseModel):
    __test__ = False  # not a pytest test class, despite the name

    fraction: float = Field(description="the share of images with Boxes reserved for Test")
    background_ratio: BackgroundRatio = Field(description="the share of the reserve that is Background images, or "
                                          "proportional: the same share of them as of the images with Boxes")
    reserved: int = Field(description="images reserved for Test that are in the folder")
    reserved_with_boxes: int
    reserved_backgrounds: int
    undecided: int = Field(description="annotated images not decided yet; annotate decides them")
    draw: int = Field(description="the Reserve draw: 1 until the first joda reshuffle (ADR 0035)")
    drawn: str | None = Field(description="when the Reserve draw was drawn (ISO 8601); null for draw 1")


class LockHolder(BaseModel):
    """Who holds a lock; fields are null when its file could not be read."""

    pid: int | None
    started: str | None
    command: str | None


class SourceFolder(BaseModel):
    path: str = Field(description="the folder, as recorded in the Manifest; 'by-hand' for pictures added by hand")
    name: str = Field(description="how to show it: relative to `parent`, or to the folder above them all")
    parent: str | None = Field(description="the listed folder it lies in; switching that one off leaves it out too")
    images: int = Field(description="pictures in it, not Discarded, that no folder listed under it counts")
    annotated: int = Field(description="of those, the annotated ones (with Boxes or Background images)")
    left_out: bool = Field(description="the newest Training run from this Pool left it out")


class PoolSummary(BaseModel):
    labels: list[str] = Field(description="the Label set, in class-ID order")
    open_in: LockHolder | None = Field(
        description="the command that has the Pool open (annotate, add-to-pool, init); null when none (ADR 0014)"
    )
    images: ImageCounts
    missing: int = Field(description="images recorded in the Metadata file but no longer in the folder")
    label_counts: list[LabelCount]
    test_reserve: TestReserveSummary
    source_folders: list[SourceFolder] = Field(
        description="the Source folders, as a short list that splits the biggest first; the folders the newest "
        "run from this Pool left out are always listed, with left_out set (ADR 0028)"
    )
    source_folders_from: str | None = Field(
        None, description="the newest Training run from this Pool, finished or not, whose choice `left_out` shows; "
        "null when no run was made from it yet"
    )


class ProjectSummary(BaseModel):
    name: str = Field(description="the name the Project is shown by: the one set on the Dashboard, or `folder` "
                      "(ADR 0039)")
    folder: str = Field(description="the Project folder's own name, which an empty name goes back to")
    path: str
    pool: PoolSummary


class SizeSpread(BaseModel):
    """Box size √(w·h) in the image's own pixels, at five quantiles."""

    p5: float
    p25: float
    median: float
    p75: float
    p95: float


class LabelSizes(BaseModel):
    """How big a Label's Boxes are, for the Annotation numbers."""

    label: str
    boxes: int = Field(description="the Label's Boxes measured: those in images whose size could be read")
    size: SizeSpread | None = Field(description="null when it has no Boxes")


class BoxPoint(BaseModel):
    """One Box in the width × height chart."""

    w: float = Field(description="width in the image's own pixels")
    h: float = Field(description="height in the image's own pixels")
    image: str


class BoxOutlier(BaseModel):
    image: str
    index: int = Field(description="the Box's place in the image's annotation")
    w: float
    h: float
    why: str


class BoxStats(BaseModel):
    """One Label's Boxes in the annotated images: their size, shape and place, in the image's own pixels."""

    label: str
    boxes: int = Field(description="the Label's Boxes measured")
    images_unread: int = Field(description="annotated images with the Label whose size could not be read: "
                               "their Boxes are left out")
    size: SizeSpread
    median_aspect: float = Field(description="the median width / height")
    points: list[BoxPoint] = Field(description="for the width × height chart: every Box, or every `every`th")
    every: int
    centres: list[list[int]] = Field(description="Box centres per cell of the image squashed square, "
                                     "rows top to bottom")
    outliers: list[BoxOutlier] = Field(description="the most extreme outliers first, at most 50")
    outliers_total: int
    duplicates: int = Field(description="of the outliers, how many are a near-duplicate of another Box")
    images_to_redo: list[str] = Field(description="every image with an outlier, to re-annotate")


FIRST_MODEL_STEPS = (50, 100, 150)  # images per Label at which to train a first model, and say so again
POOL_RUNNING_LOW = 100  # fewer images left to annotate than this: Nudge to Add to Pool


class ProjectNameRequest(BaseModel):
    name: str = Field(description="the new name; empty goes back to the folder's name")


class AddToPoolNudge(BaseModel):
    """Why to add pictures to the Pool: fewer than `limit` images are left to annotate (GLOSSARY)."""

    left: int = Field(description="images left to annotate: Unannotated and Incomplete images")
    limit: int = Field(description="the Nudge shows while `left` is below this")


class AnnotateNudge(BaseModel):
    """Why to annotate: Unannotated or Incomplete images are left, which annotate shows (GLOSSARY)."""

    unannotated: int
    incomplete: int


class TrainNudge(BaseModel):
    """Why to start a Training run (GLOSSARY).

    `new_data`: Annotations were saved after the newest run with a model began.
    `first_model`: there is no model yet, and every Label is in at least `images_per_label` images.
    `new_draw`: the Test reserve was reshuffled after the newest run with a model was trained (ADR 0035).
    """

    kind: Literal["new_data", "first_model", "new_draw"]
    run: str | None = Field(
        description="new_data: the newest Training run with a model, that the saved Annotations are newer than; "
        "new_draw: the newest Training run with a model, trained under an earlier Reserve draw"
    )
    annotated: int = Field(
        description="new_data: images saved with Boxes since, by annotate sessions in the Project log"
    )
    background: int = Field(description="new_data: images saved as Background images since")
    sessions: int = Field(description="new_data: the annotate sessions they were saved in")
    test_reserve_changed: bool | None = Field(
        description="new_data: the test Split is no longer what the run was scored on, so a new run's scores "
        "are not directly comparable with its scores (ADR 0008); null when the Pool cannot be read"
    )
    images_per_label: int | None = Field(
        description=f"first_model: the highest of {', '.join(map(str, FIRST_MODEL_STEPS))} that every Label's "
        "images (with at least one Box of it) reach"
    )
    draw: int | None = Field(None, description="new_draw: the Pool's Reserve draw, that no model is trained under yet")


class SortNudge(BaseModel):
    """Why to sort Boxes: some Boxes have an Attribute of their Label unset (ADR 0050)."""

    boxes_left: int = Field(description="unset values, summed over every Label's Attributes")


class Nudges(BaseModel):
    """The Nudge for each step, shown under its button; null when there is no reason to take that step now."""

    add_to_pool: AddToPoolNudge | None
    annotate: AnnotateNudge | None
    train: TrainNudge | None
    sort: SortNudge | None = None


class OwnScores(BaseModel):
    """A Label's scores at the Confidence threshold where its own F1 was best on val (ADR 0033)."""

    confidence: float
    precision: float
    recall: float
    f1: float


class Scores(BaseModel):
    """Test (or val) scores for one Label, or for all of them together (label `all`)."""

    label: str
    images: int | None
    instances: int | None
    precision: float
    recall: float
    map50: float
    map50_95: float
    f1: float | None = Field(None, description="at the run's `confidence`, like precision and recall; "
                             "null for runs tested before it was recorded")
    own: OwnScores | None = Field(None, description="a Label's scores at its own Confidence threshold, chosen on "
                                  "val (ADR 0033); null for `all`, a Label without val Boxes, or a test before it")


class RunTest(BaseModel):
    """One test of a run: its own, when it was trained, or a later `joda test` on the Test reserve of then.

    See ADR 0023.
    """

    by: Literal["train", "test"] = Field(description="train: the run's own test; test: a later joda test")
    date: str | None = Field(description="when it was tested (ISO 8601)")
    split: str | None = Field(description="test, or val for a Training set without a test Split")
    test_fingerprint: str | None = Field(description="the test Split it was measured on (ADR 0008)")
    images: int | None = Field(description="how many images that test Split had")
    scores: Scores
    label_scores: list[Scores]
    confidence: float | None = Field(description="the Confidence threshold where F1 was best (ADR 0022)")


Precision = Literal["fp16", "int8"]  # what joda quantize makes (ADR 0048, 0054)


class RunProgress(BaseModel):
    """How far the run's test lock's holder has got: one bar over all its image passes (ADR 0054)."""

    step: str = Field(description="the pass that is running, such as calibrating or scoring the export")
    done: int = Field(ge=0, description="images done, over every pass so far")
    total: int = Field(ge=1, description="images in every pass together, known before the first")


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
    scores: Scores | None = Field(description="the overall scores of the newest test; null until tested")
    confidence: float | None = Field(
        description="the Confidence threshold where F1 was best when tested; precision, recall and F1 are measured "
        "there, and inspect starts there (ADR 0022); null until tested, or for runs tested before it was recorded"
    )
    test_fingerprint: str | None = Field(
        description="the test Split of the newest test: scores are directly comparable only between runs with the "
        "same fingerprint (ADR 0008)"
    )
    testing: bool = Field(False, description="joda test is testing the run now (ADR 0023), or joda quantize is "
                          "quantizing it (ADR 0048): both hold its test lock and use the GPU")
    quantizing: bool = Field(False, description="of `testing`: it is joda quantize (ADR 0048)")
    quantized: list[str] = Field([], description="the precisions it has a Quantized model of, such as fp16 (ADR 0048)")
    quantizable: list[Precision] = Field(
        [], description="the precisions it can be quantized to once it has an ONNX export (`onnx`): fp16 for every "
        "family, int8 for YOLO (ADR 0054)")
    progress: RunProgress | None = Field(
        None, description="while it is quantized: how far it has got (joda_progress.json, ADR 0054)")
    reserve_draw: int = Field(1, description="the Reserve draw it trained under; 1 when its record does not say "
                              "(ADR 0035)")
    onnx: bool = Field(description="whether the model was exported to ONNX")
    labels: list[str] | None = Field(description="the Labels it trains on, by class ID; null when not recorded")
    without_folders: list[str] | None = Field(
        None, description="the Source folders it left out of train and val (ADR 0028); null: none"
    )
    pid: int | None = Field(description="the train process, while running")


class Epoch(BaseModel):
    """One epoch's val scores, from the training tool's own file (Ultralytics' results.csv, rfdetr's metrics.csv)."""

    epoch: int
    precision: float | None
    recall: float | None
    map50: float | None
    map50_95: float | None
    values: dict[str, float | None] = Field(
        description="every column of the epoch, as its training tool names it; null for nan or inf (a diverged run)"
    )


class QuantizedModel(BaseModel):
    """A Quantized model of the run's ONNX export, scored once when it was made (ADR 0048)."""

    precision: str = Field(description="fp16 or int8; also the name of its folder in the run's models/")
    path: str = Field(description="its model.onnx, to copy to where it runs")
    made: str | None = Field(description="when it was made (ISO 8601)")
    size_bytes: int | None = Field(description="its model.onnx's size")
    export_size_bytes: int | None = Field(description="the ONNX export's size, as it is now; null when it is gone")
    split: str | None = Field(description="the Split it was scored on: test, or val for a run without one")
    test_fingerprint: str | None = Field(
        description="the test Split it was scored on (ADR 0008); when the run's newest test has another, the run's "
        "scores and these were measured on different images"
    )
    scores: Scores | None = Field(description="its overall scores; null when its record has none")
    confidence: float | None = Field(description="its own Confidence threshold where F1 was best")
    baseline: Scores | None = Field(description="the export's overall scores, measured the same way, then")
    baseline_confidence: float | None


class RunDetail(RunSummary):
    command: str | None
    training_set: str | None
    trainer: str | None = Field(description="the training tool: ultralytics or rfdetr (ADR 0031)")
    trainer_version: str | None = Field(description="the training tool's version")
    settings: dict[str, str | int | float | bool | None] | None = Field(
        description="the training settings; only their plain values"
    )
    label_scores: list[Scores] = Field(description="per Label, of the newest test")
    tests: list[RunTest] = Field(description="every test of the run, oldest first: its own, then each joda test")
    current_fingerprint: str | None = Field(
        description="the fingerprint of the current Test reserve for the run's Labels: when the newest test's "
        "differs, testing it again (joda test) makes it comparable with runs tested on the current one"
    )
    from_pool: bool = Field(
        False, description="trained from the Project's Pool, so it can be inspected on the current Test reserve")
    earlier_draw: bool = Field(
        False, description="trained under an earlier Reserve draw than the Pool's: it learned from some of the "
        "images reserved now, so joda test does not score it and its scores do not compare (ADR 0035)")
    split_counts: dict[str, int] | None = Field(
        description="images per Split of the run's Training set (train, val, test); null when it does not say"
    )
    epochs: list[Epoch] = Field(description="the epochs trained so far, numbered from 1, from the training tool's file")
    quantized_models: list[QuantizedModel] = Field(
        [], description="its Quantized models, by precision (ADR 0048)")
    trained_from_it: list[str] = Field(
        description="the other Training runs that started from this run's weights; deleting it leaves them "
        "without the file they started from (ADR 0020)"
    )


# --- the Project log (ADR 0016) ----------------------------------------------------------


class LogEvent(BaseModel):
    """One thing the Project log says happened: an annotate session, an add-to-pool run (ADR 0016), a Reshuffle,
    a Training run or the deleting of one (ADR 0038). A run's start and end lines are served as one event."""

    event: Literal["annotate", "add-to-pool", "reshuffle", "train", "delete-run", "attribute", "sort-boxes"]
    started: str | None = Field(description="ISO 8601")
    ended: str | None = Field(description="ISO 8601; null for a Training run that is running or crashed")
    command: str | None = Field(description="the command line; for a session held by joda serve, the command "
                                "that does the same from a terminal (ADR 0047)")
    dashboard: bool = Field(False, description="annotate, sort-boxes, attribute: held by joda serve, "
                            "not a joda process (ADR 0047)")
    annotated: int | None = Field(description="annotate: images saved with Boxes")
    background: int | None = Field(description="annotate: images saved as Background images")
    discarded: int | None = Field(description="annotate: images Discarded")
    skipped: int | None = Field(description="annotate: images Skipped")
    added_labels: list[str] = Field(description="annotate: Labels added to the Label set")
    checked_labels: list[str] | None = Field(None, description="annotate: the Labels the session checked; "
                                             "null: every Label (ADR 0034)")
    source: str | None = Field(description="add-to-pool: the folder picked from")
    wanted: int | None = Field(description="add-to-pool: how many pictures were asked for")
    written: int | None = Field(description="add-to-pool: how many were added")
    seed: int | None = Field(description="add-to-pool: the seed, to repeat the picks")
    error: str | None = Field(description="add-to-pool: why it stopped early; train: why it failed")
    draw: int | None = Field(None, description="reshuffle: the new Reserve draw")
    into: int | None = Field(None, description="reshuffle: images moved into the Test reserve")
    out_of: int | None = Field(None, description="reshuffle: images moved out of it")
    run: str | None = Field(None, description="train, quantize, delete-run: the Training run's name; annotate: the run "
                            "whose model suggested Boxes (ADR 0045)")
    suggested: int | None = Field(None, description="annotate: Suggestions on the images saved (ADR 0045)")
    kept: int | None = Field(None, description="annotate: of those, saved as they were suggested")
    family: str | None = Field(None, description="train, delete-run")
    model: str | None = Field(None, description="train, delete-run: the model it started from, as asked for")
    note: str | None = Field(None, description="train, delete-run: why the run was made (train --note)")
    state: RunStateName | None = Field(None, description="train: how it ended, or running, or crashed: started "
                                       "with no end line and nobody holds its lock; delete-run: its state then")
    stopped_during: Literal["test", "export"] | None = Field(None, description="train")
    split: str | None = Field(None, description="train: the Split its own test scored on")
    map50_95: float | None = Field(None, description="train: its own test's score, when it was tested; "
                                   "delete-run: its newest test's")
    trained: str | None = Field(None, description="delete-run: when the run started training")
    action: AttributeAction | None = Field(None, description="attribute: the change (ADR 0050)")
    label: str | None = Field(None, description="attribute, sort-boxes: the Label")
    attribute: str | None = Field(None, description="attribute, sort-boxes: the Attribute")
    choices: list[str] | None = Field(None, description="attribute add: its Choices")
    choice: str | None = Field(None, description="attribute add-choice, rename-choice, remove-choice: the Choice")
    to: str | None = Field(None, description="attribute rename, rename-choice: the new name")
    boxes: int | None = Field(None, description="attribute: Boxes whose values the change changed")
    sorted: int | None = Field(None, description="sort-boxes: Boxes given a Choice")
    deleted: int | None = Field(None, description="sort-boxes: Boxes deleted")
    left: int | None = Field(None, description="sort-boxes: Boxes still without a value when it ended")


# --- starting commands (ADR 0015) --------------------------------------------------------

CommandName = Literal["add-to-pool", "annotate", "train", "inspect", "test", "quantize", "reshuffle", "sort-boxes"]
StatusName = Literal["annotated", "background", "incomplete", "unannotated", "discarded"]


class Command(BaseModel):
    """A joda command this server started. Kept in its memory only, until it stops (ADR 0015)."""

    id: str
    command: CommandName
    args: list[str] = Field(description="the arguments after 'joda'")
    started: str = Field(description="ISO 8601")
    ended: str | None = Field(description="null while it runs")
    exit_code: int | None = Field(description="null while it runs; 0 when it succeeded")
    run: str | None = Field(description="train: the Training run's name")
    marked: list[str] | None = Field(description="inspect: the Marked images, once the window is closed")


class CommandDetail(Command):
    stdout: str = Field(description="the end of what it printed on stdout")
    stderr: str = Field(description="the end of what it printed on stderr: progress, warnings and errors")
    link: str | None = Field(None, description="annotate --remote and sort-boxes --remote: the link to open on "
                             "the device (ADR 0036, 0050)")
    link_qr: str | None = Field(None, description="the link as a QR code, an SVG data URI")


class AddToPoolRequest(BaseModel):
    """`joda add-to-pool`; a null field is left to the command's default (GET /api/config)."""

    source: str = Field(description="the folder of photos and videos to pick from (an absolute path)")
    count: int = Field(ge=1)
    types: MediaTypes | None = None
    share_type: ShareType | None = None
    seed: int | None = None
    min_size: int | None = Field(default=None, ge=1)
    filter_blur: float | None = Field(default=None, ge=0, description="null: no blur filter")
    frame_gap: float | None = Field(default=None, gt=0, description="seconds at least between two frames of one video")
    max_frames_per_video: int | None = Field(default=None, ge=1)
    ignore: list[str] = []
    ignore_folder: list[str] = []


class AnnotatingRequest(BaseModel):
    """Annotate over the Dashboard, held by joda serve itself (ADR 0047): what `joda annotate` takes."""

    add_labels: list[str] = Field(default=[], description="Labels to add to the end of the Label set (Add Label)")
    redo: list[str] = Field(default=[], description="only re-open these images")
    only_labels: list[str] = Field(default=[], description="check the images for these Labels only "
                                   "(annotate --only-labels, ADR 0034); empty: every Label")
    suggest_from: str | None = Field(default=None, description="the Training run whose ONNX model suggests Boxes "
                                     "(annotate --suggest-from, ADR 0045); null: no Suggestions")


class AnnotateRequest(AnnotatingRequest):
    """`joda annotate` on the Project's Pool: for a phone, tablet or another computer (ADR 0036), or in its window."""

    remote: bool = Field(default=False, description="true: on another device; false: annotate's Tk window on this "
                         "computer, which needs a display (ADR 0047). Over the Dashboard is POST /api/annotate")


class SortBoxesCommandRequest(BaseModel):
    """`joda sort-boxes` on the Project's Pool: on another device, or in its Tk window (ADR 0050, ADR 0047)."""

    label: str = Field(description="the Label whose Boxes to sort")
    attribute: str = Field(description="the Attribute to set")
    remote: bool = Field(default=False, description="true: on another device; false: sort-boxes' Tk window, which "
                         "needs a display (ADR 0047). Over the Dashboard is POST /api/sort-boxes")


class SortBoxesRequest(BaseModel):
    """Sort Boxes over the Dashboard, held by joda serve itself (ADR 0050): one Label's Attribute."""

    label: str = Field(description="the Label whose Boxes to sort")
    attribute: str = Field(description="the Attribute to set")


class AttributeRequest(BaseModel):
    """A change to a Label's Attribute, as `joda attribute` makes it (ADR 0050)."""

    action: AttributeAction
    label: str
    attribute: str = Field(description="the Attribute; add: its name")
    choices: list[str] = Field(default=[], description="add: its Choices, 2 to 6")
    choice: str | None = Field(None, description="add-choice, rename-choice, remove-choice: the Choice")
    to: str | None = Field(None, description="rename, rename-choice: the new name")


class AttributeChanged(BaseModel):
    boxes: int = Field(description="Boxes whose values the change changed")


class ClassSpec(BaseModel):
    """One class of a Class map: a Label's Boxes with these values (ADR 0051)."""

    label: str
    values: dict[str, str | list[str]] = Field(
        default={}, description="{Attribute: a Choice, or a list of them} its Boxes have one of; empty: all of them")

    model_config = {"extra": "forbid"}


ClassMap = dict[str, ClassSpec]  # class name -> its class, in class-ID order (ADR 0051)


def class_map_json(classes: ClassMap) -> dict:
    """The Class map as JSON: what train --classes-file takes."""
    return {name: spec.model_dump(exclude_defaults=True) for name, spec in classes.items()}


class ClassMapRequest(BaseModel):
    class_map: ClassMap


class ClassBoxes(BaseModel):
    name: str
    label: str
    boxes: int = Field(description="Boxes in the Pool's annotated images this class holds")


class UnheldBoxes(BaseModel):
    """Boxes of a Label the map names that are in no class, alike in the values its classes ask for."""

    label: str
    values: dict[str, str | None] = Field(description="{Attribute: Choice}, null where the Box has it unset")
    boxes: int


class ClassMapPreview(BaseModel):
    """What a Class map makes of the Pool now (ADR 0051)."""

    problem: str | None = Field(description="why the map itself is refused; then classes and unheld are empty")
    classes: list[ClassBoxes]
    unheld: list[UnheldBoxes] = Field(description="training is refused while there are any")


class TrainRequest(BaseModel):
    """What a Training run is to do (ADR 0055); a null field is left to train's default (GET /api/config)."""

    family: str = Field(description="a Model family's name, from GET /api/config")
    model: str | None = None
    name: str | None = Field(default=None, description="the run's folder name; null: the next numbered name")
    note: str | None = None
    val: float | None = Field(default=None, gt=0, lt=1)
    backgrounds: float | None = Field(default=None, ge=0, lt=1)
    count: int | None = Field(default=None, ge=1)
    seed: int | None = None
    only_labels: list[str] | None = Field(
        default=None, description="train on these Labels only (ADR 0017); null: the whole Label set"
    )
    without_folders: list[str] | None = Field(
        default=None, description="leave out these Source folders, paths or 'by-hand' (ADR 0028); null: none"
    )
    by_attribute: dict[str, str] = Field(
        default={}, description="Labels trained by one of their Attributes, {Label: Attribute}: a class per "
        "Choice (train --classes, ADR 0050); empty: each Label is one class"
    )
    class_map: ClassMap | None = Field(
        default=None, description="the classes to train on, by name in class-ID order, each a Label's Boxes with "
        "some values (train --classes-file, ADR 0051); not with only_labels or by_attribute. Null: none"
    )
    options: dict[str, int | float | str] = Field(
        default={},
        description="training settings this run changes, e.g. {\"epochs\": 200, \"lr0\": 0.001}; the keys and "
        "their limits are GET /api/config's train.options (ADR 0024, 0026)",
    )

    model_config = {"extra": "forbid"}  # a setting sent outside `options` would otherwise be dropped unseen


class QueuedRun(BaseModel):
    """A Training run waiting in the Train queue, under the name it will have (ADR 0052)."""

    id: str = Field(description="the run's name: its folder is there already (ADR 0055)")
    name: str = Field(description="the run's name, chosen when it was queued")
    request: TrainRequest = Field(description="what it will be started with, as POST /api/commands/train takes")
    queued: str = Field(description="ISO 8601")
    refused: str | None = Field(description="why it could not start when its turn came; null while it waits. "
                                "A refused run is passed over until it is retried or removed")


class TrainQueue(BaseModel):
    """The Train queue: runs started one after the other by joda serve, while it runs (ADR 0052)."""

    paused: bool = Field(description="no next run starts until the queue is resumed")
    running: str | None = Field(description="the run the queue started that is still running, or null")
    entries: list[QueuedRun] = Field(description="the runs that wait, first to start first")


class QueueOrderRequest(BaseModel):
    """Every queued run's id, in the order they are to start."""

    ids: list[str]


class InspectRequest(BaseModel):
    """`joda inspect` with a Training run's ONNX model."""

    run: str = Field(description="the Training run whose model to inspect with; it must be exported to ONNX")
    on: Literal["test", "test_reserve", "pool", "folder"] = Field(
        default="test",
        description="test: the run's test Split as it was trained (val when it has none); test_reserve: the "
        "Pool's Test reserve as it is now, for a run trained from the Pool (ADR 0027); pool: the Pool; "
        "folder: `folder`",
    )
    folder: str | None = Field(default=None, description="with on=folder: the folder to inspect (an absolute path)")
    status: list[StatusName] = Field(default=[], description="with on=pool: only images with these statuses")
    min_confidence: float | None = None
    mistakes: bool = Field(default=False, description="start with only the Mistakes shown (ADR 0025)")
    start_from: str | None = Field(
        default=None, description="open at this image, as --start-from: its file name, as printed when an "
        "earlier Inspection closed; the images before it stay reachable")
    precision: Precision | None = Field(
        default=None, description="inspect with the run's Quantized model of this precision instead of its export, "
        "at that model's own thresholds (ADR 0048)")


# --- Inspections in the Dashboard (ADR 0041) ------------------------------------------------


class InspectionLabel(BaseModel):
    name: str
    color: str = Field(description="the colour its boxes are drawn in, as in the inspect window")


class GroundTruthBox(BaseModel):
    """A Ground Truth Box, YOLO-style: centre, width and height, normalised to the upright image (0-1)."""

    label: str
    cx: float
    cy: float
    w: float
    h: float


class PredictionBox(GroundTruthBox):
    confidence: float
    from_tiles: bool = Field(description="found on a tile, not on the whole image (ADR 0029); tagged ▪")


class MistakeCount(BaseModel):
    """How the Predictions at the threshold differ from the Ground Truth (ADR 0025)."""

    missed: int = Field(description="Ground Truth Boxes no Prediction matches")
    extra: int = Field(description="Predictions that match no Ground Truth Box")


class InspectionView(BaseModel):
    """What the current image shows."""

    predictions: list[PredictionBox] = Field(description="at or above the threshold, most confident first")
    ground_truth_boxes: list[GroundTruthBox] = Field(
        description="every Ground Truth Box, whether the page shows them or not")
    ground_truth_status: str | None = Field(description="what is known of its Ground Truth, e.g. 'annotated'; "
                                            "null without Ground Truth")
    mistakes: MistakeCount | None = Field(description="null when the image is not judged: it has no complete "
                                          "Ground Truth, or the model failed on it")
    in_test_reserve: bool
    error: str | None = Field(description="why the image or its Predictions could not be shown")
    notice: str | None = Field(description="what the last scan for Mistakes has to say, until the image changes")


class Busy(BaseModel):
    """What the Inspection is doing that takes a while; other changes wait until it is done."""

    kind: Literal["model", "tiles", "scan"] = Field(
        description="model: running the model on the image; tiles: also on its tiles; scan: looking for the "
        "nearest Mistake, which POST .../stop-scan stops")
    checking: int | None = Field(description="scan: the image it checks now, from 1")


class InspectionState(BaseModel):
    """An Inspection open in the Dashboard: where it is, and what the current image shows."""

    id: str
    run: str = Field(description="the Training run whose model it inspects with")
    folder: str
    labels: list[InspectionLabel] = Field(description="the model's Labels, then the Pool's others")
    messages: list[str] = Field(description="what opening it had to say, as inspect prints it")
    has_ground_truth: bool = Field(description="the folder has Ground Truth: it can be shown, and Mistakes found")
    can_tile: bool
    position: int = Field(description="the current image's place, from 1")
    total: int
    image: str = Field(description="the current image, relative to the folder")
    threshold: float
    tiled: bool
    only_mistakes: bool
    is_marked: bool
    marked: int = Field(description="how many images are Marked")
    busy: Busy | None = Field(description="null when the Inspection waits for the page")
    view: InspectionView | None = Field(description="null while busy: the page keeps showing what it had")
    problem: str | None = Field(description="why the last thing done in the background failed, if it did")


class InspectionSummary(BaseModel):
    id: str
    run: str
    folder: str
    position: int
    total: int
    marked: int


class InspectionResult(BaseModel):
    """What a closed Inspection leaves: its Marked images, e.g. to re-annotate, and where it stopped."""

    marked: list[str] = Field(description="the Marked images, in folder order")
    stopped_at: str
    position: int
    total: int


class ThresholdRequest(BaseModel):
    value: float = Field(description="kept within the slider's range, to two decimals")


class MarkRequest(BaseModel):
    position: int = Field(description="the image the page shows; another one is refused (409)")
    marked: bool


class SwitchRequest(BaseModel):
    on: bool


class TestRequest(BaseModel):
    """`joda test PROJECT RUN ...`: test these runs again on the current Test reserve (ADR 0023)."""

    runs: list[str] = Field(min_length=1, description="the Training runs' names")


class QuantizeRequest(BaseModel):
    """`joda quantize PROJECT RUN --precision P`: a Quantized model of the run's ONNX export (ADR 0048, 0054)."""

    run: str = Field(description="the Training run; it must be exported to ONNX")
    precision: Precision = "fp16"


class ReshuffleRequest(BaseModel):
    """`joda reshuffle PROJECT -y` (ADR 0035); a null setting keeps the Test reserve's current one."""

    fraction: float | None = Field(default=None, ge=0, lt=1,
                                   description="the share of images with Boxes to reserve (--reserve)")
    background_ratio: BackgroundRatio | None = Field(
        default=None,
        description="the share of Background images the new reserve holds (--reserve-backgrounds), or proportional: "
        "the same share of them as of the images with Boxes, from now on (ADR 0037); a share given is refused "
        "when there are too few, while the current one, and proportional, take all there are, with a warning")

    model_config = {"extra": "forbid"}


class ReshufflePreview(BaseModel):
    """What a Reshuffle would do now (ADR 0035). The counts are fixed; which images are drawn is decided when
    it runs."""

    draw: int = Field(description="the new Reserve draw's number")
    fraction: float = Field(description="the share of images with Boxes the new Test reserve takes")
    background_ratio: BackgroundRatio = Field(
        description="the share of the new Test reserve that is Background images, or proportional (ADR 0037)")
    into: int = Field(description="images that go into the new Test reserve, none of them reserved now")
    into_with_boxes: int = Field(description="of those, the images with Boxes; the rest are Background images")
    out_of: int = Field(description="annotated images of the current Test reserve, that go to train and val")
    scored_runs: list[str] = Field(description="the runs with weights trained under the current Reserve draw, "
                                   "that joda test will no longer score")
    warnings: list[str]


class StopRequest(BaseModel):
    mode: Literal["test", "skip-test"] = Field(
        description="test: stop training, then test and export the best model so far; "
        "skip-test: stop without testing (ADR 0013)"
    )


class PickFolderRequest(BaseModel):
    title: str | None = None
    start: str | None = Field(default=None, description="the folder the dialog opens in")


class PickedFolder(BaseModel):
    path: str | None = Field(description="the chosen folder's absolute path; null when cancelled")


# --- the defaults the forms show (ADR 0015) ----------------------------------------------


class AddToPoolConfig(BaseModel):
    types: list[MediaTypes]
    default_types: MediaTypes
    share_types: list[ShareType]
    default_share_type: ShareType
    min_size: int = Field(description="pixels on the shorter side")
    blur_threshold: float = Field(description="the blur filter's threshold when it is on; higher is stricter")
    frame_gap: float = Field(description="seconds at least between two frames of one video")
    max_frames_per_video: int = Field(description="frames one video gives at most, over every run")
    running_low: int = Field(
        description="fewer images left to annotate than this, and the Dashboard Nudges to add more"
    )


class FamilyConfig(BaseModel):
    name: str
    title: str
    default_model: str
    models: list[str] = Field(description="the pretrained models to offer, smallest first; train takes any other too")
    settings: dict[str, str | int | float | bool] = Field(
        description="everything this family trains with, before the size of its model (ADR 0031)")
    options: list[str] = Field(description="the keys of the settings one run of it may change, in the table's order")
    sizes: dict[str, int] = Field(description="each model's own imgsz, when its models differ; else settings' imgsz")
    batch_share: bool = Field(description="batch may be a share of GPU memory (below 1); else a number, or auto")
    suffix: str = Field(description="of its weights files: .pt, or .pth for RF-DETR")


class OptionConfig(BaseModel):
    """A training setting one run may change (training_run.OPTIONS), for a field of the Train dialog."""

    key: str
    label: str
    kind: Literal["int", "float", "batch", "choice"] = Field(
        description="batch: a whole number of images, or below 1 the share of GPU memory to fill")
    help: str
    low: float | None = Field(description="the least value; allowed unless `above`")
    above: bool
    high: float | None = Field(description="the largest value, allowed")
    step: int | None = Field(description="the value must be a multiple of this")
    choices: list[str]
    default: int | float | str | None = Field(
        description="Ultralytics' own value, for a family whose settings do not set it; null: the tool picks one")


class TrainConfig(BaseModel):
    families: list[FamilyConfig]
    val: float
    backgrounds: float
    settings: dict[str, str | int | float | bool] = Field(
        description="the settings YOLO and RT-DETR train with under their own; a family's own settings say all of its")
    options: list[OptionConfig] = Field(description="the settings one run may change, in the order to show them")


class InspectConfig(BaseModel):
    min_confidence: float
    min_confidence_lowest: float
    min_confidence_highest: float
    statuses: list[StatusName]


class TestReserveConfig(BaseModel):
    __test__ = False  # not a pytest test class, despite the name

    fraction: float
    background_ratio: BackgroundRatio


class Windows(BaseModel):
    """Whether annotate, inspect and the folder dialog can open (they need a display)."""

    available: bool
    reason: str | None = Field(description="why not, when they cannot")


class AttributesConfig(BaseModel):
    min_choices: int = Field(description="the fewest Choices an Attribute has")
    max_choices: int = Field(description="the most Choices an Attribute has")


class Config(BaseModel):
    add_to_pool: AddToPoolConfig
    train: TrainConfig
    inspect: InspectConfig
    test_reserve: TestReserveConfig
    windows: Windows
    attributes: AttributesConfig
