"""Reading a Project's files into the API's models. The Dashboard stores nothing of its own (ADR 0012).

The run readers take any file as it comes: a damaged or unusual record, or a
results.csv being written, gives empty fields, never an error, so one bad run
folder cannot break the list.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from joda.dashboard.models import (
    FIRST_MODEL_STEPS,
    POOL_RUNNING_LOW,
    AddToPoolNudge,
    AnnotateNudge,
    Epoch,
    ImageCounts,
    LabelCount,
    LabelSizes,
    AttributeCount,
    BoxOutlier,
    BoxPoint,
    BoxStats,
    ChoiceCount,
    LockHolder,
    LogEvent,
    OwnScores,
    Nudges,
    PoolSummary,
    ProjectSummary,
    QuantizedModel,
    RunProgress,
    RunDetail,
    RunSummary,
    RunTest,
    Scores,
    SizeSpread,
    SourceFolder,
    SortNudge,
    TestReserveSummary,
    TrainNudge,
)
from joda.attribute_changes import ACTIONS as ATTRIBUTE_ACTIONS
from joda.box_stats import ImageSizes, label_box_stats, size_spreads
from joda.classes import Classes, classes_of
from joda.errors import JodaError
from joda.inspection import GroundTruthStatus, PoolBoxes
from joda.lock import POOL_LOCK_FILENAME, holder_of
from joda.pool import METADATA_FILENAME, Pool
from joda.project import project_name
from joda.project_layout import POOL_DIR, RUNS_DIR
from joda.project_log import read_events
from joda.quantize import precisions_for
from joda.source_folders import folder_list
from joda.structure import STRUCTURE_RECORD
from joda.training_run import (
    LOCK_FILENAME,
    MODEL_FILENAME,
    MODELS_DIR,
    PROGRESS_FILENAME,
    RunState,
    best_weights,
    family_of,
    read_model_record,
    read_record,
    reserve_draw_of,
    run_state,
    waiting_runs,
    testing,
    tests_of,
)

RESULTS_CSV = "results.csv"  # written by Ultralytics after every epoch, epochs numbered from 1
METRICS_CSV = "weights/metrics.csv"  # written by rfdetr after every epoch, numbered from 0, two rows each

# Each training tool's epoch file, its first epoch's number, and its columns → Epoch fields (ADR 0031)
_EPOCH_FILES = {
    "ultralytics": (RESULTS_CSV, 1, {
        "metrics/precision(B)": "precision",
        "metrics/recall(B)": "recall",
        "metrics/mAP50(B)": "map50",
        "metrics/mAP50-95(B)": "map50_95",
    }),
    "rfdetr": (METRICS_CSV, 0, {
        "val/precision": "precision",
        "val/recall": "recall",
        "val/mAP_50": "map50",
        "val/mAP_50_95": "map50_95",
    }),
}


def pool_version(project: Path) -> str:
    """Changes whenever the Pool's summary may have: its Metadata file is replaced, or images come or go."""
    pool_dir = project / POOL_DIR
    metadata = os.stat(pool_dir / METADATA_FILENAME)
    folder = os.stat(pool_dir)
    return f"{metadata.st_mtime_ns:x}-{metadata.st_size:x}-{folder.st_mtime_ns:x}"


def project_summary(project: Path, choice: NewestChoice | None = None) -> ProjectSummary:
    """`choice`: the newest run from the Pool and the Source folders it left out (`newest_choice`)."""
    return ProjectSummary(name=project_name(project), folder=project.name, path=str(project),
                          pool=pool_summary(project / POOL_DIR, choice))


MAX_OUTLIERS_SHOWN = 50


def label_sizes(project: Path, sizes: ImageSizes) -> list[LabelSizes]:
    """How big each Label's Boxes are, in the image's own pixels, in the Label set's order."""
    spreads = size_spreads(Pool.open(project / POOL_DIR), sizes)
    return [LabelSizes(label=label, boxes=boxes, size=None if q is None else SizeSpread(
        p5=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4])) for label, (boxes, q) in spreads.items()]


def box_stats(project: Path, label: str, sizes: ImageSizes) -> BoxStats:
    """`label`'s Boxes in the Pool: size, shape, place and outliers, in the image's own pixels."""
    pool = Pool.open(project / POOL_DIR)
    if label not in pool.labels:
        raise KeyError(label)
    stats = label_box_stats(pool, label, sizes)
    p5, p25, median, p75, p95 = stats.size_quantiles
    return BoxStats(
        label=label, boxes=stats.boxes, images_unread=stats.images_unread,
        size=SizeSpread(p5=p5, p25=p25, median=median, p75=p75, p95=p95), median_aspect=stats.median_aspect,
        points=[BoxPoint(w=b.w, h=b.h, image=b.image) for b in stats.points], every=stats.every,
        centres=stats.centres,
        outliers=[BoxOutlier(image=o.box.image, index=o.box.index, w=o.box.w, h=o.box.h, why=o.why)
                  for o in stats.outliers[:MAX_OUTLIERS_SHOWN]],
        outliers_total=len(stats.outliers), duplicates=stats.duplicates, images_to_redo=stats.images_to_redo,
    )


class NewestChoice(NamedTuple):
    """Where the Dashboard's Source folder switches start (ADR 0028)."""

    run: str | None  # the newest Training run from the Pool, finished or not; None: no run from it yet
    left_out: list[str]  # the Source folders that run left out


def newest_choice(project: Path) -> NewestChoice:
    """The newest Training run from the Project's Pool, whatever its state, and the Source folders it left out."""
    pool = project / POOL_DIR
    for run in reversed(run_folders(project)):
        record = read_record(run)
        if record and trained_from_pool(record, pool):
            return NewestChoice(run.name, _labels(record.get("without_folders")) or [])
    return NewestChoice(None, [])


def pool_summary(pool_dir: Path, choice: NewestChoice | None = None) -> PoolSummary:
    pool = Pool.open(pool_dir)
    lookup = PoolBoxes(pool).lookup
    counts = {status: 0 for status in GroundTruthStatus}
    boxes: dict[str, int] = {label: 0 for label in pool.labels}
    images_with: dict[str, int] = {label: 0 for label in pool.labels}
    checked: dict[str, int] = {label: 0 for label in pool.labels}
    with_annotation = 0  # images with an Annotation, whatever it was checked for
    reserved_with_boxes = reserved_backgrounds = 0
    # Per Label, per Attribute: the Boxes with each Choice, None counting the unset ones (ADR 0050).
    values: dict[str, dict[str, dict[str | None, int]]] = {
        label: {a.name: {} for a in pool.attributes(label)} for label in pool.labels}
    names = pool.images()
    reserved = pool.reserved()
    for name in names:
        status, image_boxes = lookup(name)
        checked_labels = pool.checked_labels(name)
        counts[status] += 1
        with_annotation += checked_labels is not None
        for label in checked_labels or ():
            checked[label] += 1
        for label in {box.label for box in image_boxes}:
            images_with[label] = images_with.get(label, 0) + 1
        for box in image_boxes:
            boxes[box.label] = boxes.get(box.label, 0) + 1
            for attribute, tally in values.get(box.label, {}).items():
                value = box.value(attribute)
                tally[value] = tally.get(value, 0) + 1
        if name in reserved:
            if image_boxes:
                reserved_with_boxes += 1
            elif status is GroundTruthStatus.BACKGROUND:
                reserved_backgrounds += 1
    return PoolSummary(
        labels=pool.labels,
        open_in=pool_holder(pool_dir),
        images=ImageCounts(
            total=len(names),
            annotated=counts[GroundTruthStatus.ANNOTATED],
            background=counts[GroundTruthStatus.BACKGROUND],
            incomplete=counts[GroundTruthStatus.INCOMPLETE],
            unannotated=counts[GroundTruthStatus.UNANNOTATED],
            discarded=counts[GroundTruthStatus.DISCARDED],
        ),
        missing=len(pool.missing_images(names)),
        label_counts=[
            LabelCount(label=label, boxes=boxes[label], images=images_with[label], checked=checked.get(label, 0),
                       to_check=with_annotation - checked.get(label, 0),
                       attributes=[AttributeCount(
                           name=a.name, unset=values[label][a.name].get(None, 0),
                           choices=[ChoiceCount(choice=c, boxes=values[label][a.name].get(c, 0)) for c in a.choices],
                       ) for a in pool.attributes(label)])
            for label in boxes
        ],
        test_reserve=TestReserveSummary(
            fraction=pool.reserve_fraction,
            background_ratio=pool.reserve_background_ratio,
            reserved=len(reserved & set(names)),
            reserved_with_boxes=reserved_with_boxes,
            reserved_backgrounds=reserved_backgrounds,
            undecided=len(pool.undecided()),
            draw=pool.reserve_draw,
            drawn=pool.reserve_drawn,
        ),
        source_folders=[
            SourceFolder(**vars(entry)) for entry in folder_list(pool, choice.left_out if choice else None)
        ],
        source_folders_from=choice.run if choice else None,
    )


def pool_holder(pool_dir: Path) -> LockHolder | None:
    """The command that has the Pool open, if any (ADR 0014)."""
    holder = holder_of(pool_dir / POOL_LOCK_FILENAME)
    return LockHolder(pid=holder.pid, started=holder.started, command=holder.command) if holder else None


def run_folders(project: Path) -> list[Path]:
    """The Training runs' folders, by name: every folder in runs/ but those of runs that wait.

    A run that waits has not trained, so it is shown in the Train queue only (ADR 0055).
    """
    runs = project / RUNS_DIR
    if not runs.is_dir():
        return []
    waiting = {run_dir for run_dir, _ in waiting_runs(runs)}
    return sorted(p for p in runs.iterdir() if p.is_dir() and not p.name.startswith(".") and p not in waiting)


def run_summary(run_dir: Path) -> RunSummary:
    return RunSummary(**_summary_fields(run_dir, read_record(run_dir)))


def trained_from_pool(record: dict, pool: Path) -> bool:
    """Whether the run's Training set was made from `pool` (its structure record says so)."""
    source = record.get("pool")
    return isinstance(source, str) and Path(source) == pool.resolve()


def run_detail(run_dir: Path, fingerprint: Callable[[Classes], str | None] | None = None,
               pool: Path | None = None, draw: int | None = None) -> RunDetail:
    """`fingerprint` gives the current Test reserve's fingerprint for a run's classes; `pool` is the Project's,
    and `draw` its Reserve draw (None when it cannot be read)."""
    record = read_record(run_dir)
    fields = _summary_fields(run_dir, record)
    record = record or {}
    tests = run_tests(record)
    settings = _dict(record.get("settings"))
    classes = classes_of(record)
    return RunDetail(
        **fields,
        tests=tests,
        current_fingerprint=fingerprint(classes) if fingerprint and classes else None,
        from_pool=pool is not None and trained_from_pool(record, pool),
        earlier_draw=draw is not None and fields["reserve_draw"] < draw,
        command=_str(record.get("command")),
        training_set=_str(record.get("training_set")),
        trainer=_trainer(record),
        trainer_version=_str(record.get("trainer_version")),
        settings={k: v for k, v in settings.items() if _plain(v)} if settings else None,
        label_scores=tests[-1].label_scores if tests else [],
        quantized_models=quantized_models(run_dir, record),
        split_counts=split_counts(_str(record.get("training_set"))),
        epochs=read_epochs(run_dir, _trainer(record)),
        trained_from_it=trained_from(run_dir),
    )


def run_tests(record: dict) -> list[RunTest]:
    """The run's own test, then each `joda test`, oldest first; one without readable scores is left out."""
    metrics = _dict(record.get("metrics"))
    raw = [("train", record.get("ended") or record.get("date"), metrics, record.get("test_fingerprint"))]
    raw += [("test", t.get("date"), t, t.get("test_fingerprint")) for t in tests_of(record)]
    tests = []
    for by, date, test, fingerprint in raw:
        scores = _scores(test.get("overall"))
        if scores is None:
            continue
        labels = test.get("labels")
        images = test.get("images", scores.images)
        tests.append(RunTest(
            by=by, date=_str(date), split=_str(test.get("split")), test_fingerprint=_str(fingerprint),
            images=images if isinstance(images, int) and not isinstance(images, bool) else None,
            scores=scores, label_scores=[s for s in map(_scores, labels if isinstance(labels, list) else []) if s],
            confidence=_confidence(test.get("confidence")),
        ))
    return tests


def split_counts(training_set: str | None) -> dict[str, int] | None:
    """Images per Split, as the Training set's structure record has them; None for a set made elsewhere."""
    if not training_set:
        return None
    try:
        counts = json.loads((Path(training_set) / STRUCTURE_RECORD).read_text()).get("counts")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(counts, dict):
        return None
    return {k: v for k, v in counts.items() if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)}


def trained_from(run_dir: Path) -> list[str]:
    """The other runs beside `run_dir` whose record says they started from a file inside it."""
    inside = run_dir.resolve()
    names = []
    for other in run_folders(run_dir.parent.parent):
        if other.name == run_dir.name:
            continue
        record = read_record(other) or {}
        started = _str(record.get("pretrained"))
        if started and Path(started).resolve().is_relative_to(inside):
            names.append(other.name)
    return names


def _trainer(record: dict) -> str | None:
    """The run's training tool (ADR 0031); None when the record does not say."""
    return _str(record.get("trainer"))


def read_epochs(run_dir: Path, trainer: str | None = "ultralytics") -> list[Epoch]:
    """The finished epochs in the training tool's own file, numbered from 1; nan and inf become None.

    The tool appends to it after every epoch, so the last line may still be being written: a
    line without its newline, or with columns missing, is left out. rfdetr writes two rows per
    epoch, its val scores and its training losses, each with the other's columns empty: they
    are merged by epoch.
    """
    if trainer not in _EPOCH_FILES:
        return []
    name, first, columns = _EPOCH_FILES[trainer]
    path = run_dir / name
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    merged: dict[int, dict[str, float | None]] = {}
    for row in csv.DictReader(io.StringIO(text), skipinitialspace=True):
        if None in row or None in row.values():  # columns missing or extra
            continue
        values: dict[str, float | None] = {}
        for key, value in row.items():
            try:
                number = float(value)
            except ValueError:  # an empty cell too
                continue
            values[key.strip()] = number if math.isfinite(number) else None
        epoch = values.get("epoch")
        if epoch is None:
            continue
        merged.setdefault(int(epoch) - first + 1, {}).update(values)
    return [
        Epoch(epoch=epoch, **{field: values.get(column) for column, field in columns.items()},
              values=values)
        for epoch, values in sorted(merged.items())
    ]


def _summary_fields(run_dir: Path, record: dict | None) -> dict:
    state = run_state(run_dir, record)
    holder = holder_of(run_dir / LOCK_FILENAME) if state is RunState.RUNNING else None
    record = record or {}
    metrics = _dict(record.get("metrics"))
    stopped_during = record.get("stopped_during")
    tests = run_tests(record)
    newest = tests[-1] if tests else None
    tester = testing(run_dir)
    return {
        "name": run_dir.name,
        "state": state.value,
        "date": _str(record.get("date")) or (holder.started if holder else None),
        "ended": _str(record.get("ended")),
        "error": _str(record.get("error")),
        "family": _str(record.get("family")),
        "model": _str(record.get("model")),
        "note": _str(record.get("note")),
        "stopped_during": stopped_during if stopped_during in ("test", "export") else None,
        "split": newest.split if newest else _str(metrics.get("split")),
        "scores": newest.scores if newest else None,
        "confidence": newest.confidence if newest else None,
        "test_fingerprint": newest.test_fingerprint if newest else _str(record.get("test_fingerprint")),
        "testing": tester is not None,
        "quantizing": _is_quantize(tester.command if tester else None),
        "quantized": [model.parent.name for model in _quantized_files(run_dir)],
        "quantizable": list(precisions_for(family_of(record))),
        "progress": _progress(run_dir) if tester is not None else None,
        "reserve_draw": reserve_draw_of(record),
        "onnx": bool(_str(record.get("onnx"))),
        "labels": _labels(record.get("labels")),
        "without_folders": _labels(record.get("without_folders")),
        "pid": holder.pid if holder else None,
    }


def quantized_models(run_dir: Path, record: dict) -> list[QuantizedModel]:
    """The run's Quantized models (ADR 0048), by precision; one whose record cannot be read shows without scores."""
    export = _str(record.get("onnx"))
    export_size = _size(Path(export)) if export else None
    models = []
    for model in _quantized_files(run_dir):
        made = read_model_record(model.parent) or {}
        test = _dict(made.get("test"))
        baseline = _dict(made.get("baseline"))
        size = made.get("size_bytes")
        models.append(QuantizedModel(
            precision=model.parent.name,
            path=str(model),
            made=_str(made.get("made")),
            size_bytes=size if isinstance(size, int) and not isinstance(size, bool) else _size(model),
            export_size_bytes=export_size,
            split=_str(test.get("split")),
            test_fingerprint=_str(test.get("test_fingerprint")),
            scores=_scores(test.get("overall")),
            confidence=_confidence(test.get("confidence")),
            baseline=_scores(baseline.get("overall")),
            baseline_confidence=_confidence(baseline.get("confidence")),
        ))
    return models


def _quantized_files(run_dir: Path) -> list[Path]:
    """Each Quantized model's model.onnx, by precision; a hidden folder is one being made or replaced."""
    models = run_dir / MODELS_DIR
    if not models.is_dir():
        return []
    return sorted(folder / MODEL_FILENAME for folder in models.iterdir()
                  if not folder.name.startswith(".") and (folder / MODEL_FILENAME).is_file())


def _progress(run_dir: Path) -> RunProgress | None:
    """The test lock's holder's joda_progress.json (ADR 0054); read only while the lock is held, so a file
    left by a killed process shows nothing. None when there is none, or it cannot be read."""
    try:
        return RunProgress.model_validate_json((run_dir / PROGRESS_FILENAME).read_text())
    except (OSError, ValueError):
        return None


def _is_quantize(command: str | None) -> bool:
    """Whether a test lock's holder is `joda quantize` (ADR 0048) rather than `joda test`."""
    try:
        words = shlex.split(command or "")
    except ValueError:
        return False
    return len(words) > 1 and words[1] == "quantize"


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _scores(raw: object) -> Scores | None:
    if not isinstance(raw, dict):
        return None
    try:
        scores = Scores.model_validate({**raw, "own": None})
    except ValueError:
        return None
    numbers = (scores.precision, scores.recall, scores.map50, scores.map50_95)
    if not all(math.isfinite(n) for n in numbers):
        return None
    if scores.f1 is not None and not math.isfinite(scores.f1):
        scores = scores.model_copy(update={"f1": None})
    return scores.model_copy(update={"own": _own(raw.get("own"))})


def _own(raw: object) -> OwnScores | None:
    """A Label's own threshold and scores there; None for anything malformed, which hides only them."""
    if not isinstance(raw, dict):
        return None
    try:
        own = OwnScores.model_validate(raw)
    except ValueError:
        return None
    if _confidence(own.confidence) is None or not all(math.isfinite(n) for n in (own.precision, own.recall, own.f1)):
        return None
    return own


def _confidence(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or not 0 < raw < 1:
        return None
    return float(raw)


def _plain(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, int, bool))


def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _str(value: object) -> str | None:
    return value if isinstance(value, str) else None


LOG_EVENTS = ("annotate", "add-to-pool", "reshuffle", "train-started", "train", "delete-run", "attribute",
              "sort-boxes")


def log_events(project: Path) -> list[LogEvent]:
    """The Project log, oldest first; a line with a field of the wrong kind gets that field empty (ADR 0016).

    A Training run's start line is left out once its end line is there; without one, it is served as
    a `train` event that is running, or crashed when nobody holds the run's lock (ADR 0038).
    """
    lines = [raw for raw in read_events(project) if raw.get("event") in LOG_EVENTS]
    ended = {(raw.get("run"), raw.get("started")) for raw in lines if raw["event"] == "train"}
    events = []
    for raw in lines:
        if raw["event"] == "train-started":
            if (raw.get("run"), raw.get("started")) in ended:
                continue
            run = _str(raw.get("run"))
            running = run is not None and "/" not in run and holder_of(project / RUNS_DIR / run / LOCK_FILENAME)
            raw = {**raw, "event": "train", "ended": None, "state": "running" if running else "crashed"}
        labels = raw.get("added_labels")
        state, stopped_during = raw.get("state"), raw.get("stopped_during")
        events.append(LogEvent(
            event=raw["event"],
            started=_str(raw.get("started")),
            ended=_str(raw.get("ended")),
            command=_str(raw.get("command")),
            dashboard=raw.get("dashboard") is True,
            annotated=_int(raw.get("annotated")),
            background=_int(raw.get("background")),
            discarded=_int(raw.get("discarded")),
            skipped=_int(raw.get("skipped")),
            added_labels=[x for x in labels if isinstance(x, str)] if isinstance(labels, list) else [],
            checked_labels=_labels(raw.get("checked_labels")),
            source=_str(raw.get("source")),
            wanted=_int(raw.get("wanted")),
            written=_int(raw.get("written")),
            seed=_int(raw.get("seed")),
            error=_str(raw.get("error")),
            draw=_int(raw.get("draw")),
            into=_int(raw.get("into")),
            out_of=_int(raw.get("out_of")),
            run=_str(raw.get("run")),
            suggested=_int(raw.get("suggested")),
            kept=_int(raw.get("kept")),
            family=_str(raw.get("family")),
            model=_str(raw.get("model")),
            note=_str(raw.get("note")),
            state=state if state in ("running", "finished", "stopped", "failed", "crashed") else None,
            stopped_during=stopped_during if stopped_during in ("test", "export") else None,
            split=_str(raw.get("split")),
            map50_95=_score(raw.get("map50_95")),
            trained=_str(raw.get("trained")),
            action=action if (action := raw.get("action")) in ATTRIBUTE_ACTIONS else None,
            label=_str(raw.get("label")),
            attribute=_str(raw.get("attribute")),
            choices=_labels(raw.get("choices")),
            choice=_str(raw.get("choice")),
            to=_str(raw.get("to")),
            boxes=_int(raw.get("boxes")),
            sorted=_int(raw.get("sorted")),
            deleted=_int(raw.get("deleted")),
            left=_int(raw.get("left")),
        ))
    return events


def _score(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def nudges(
    project: Path,
    test_fingerprint: Callable[[Classes | None], str | None],
    pool: Callable[[], PoolSummary],
) -> Nudges:
    """The Nudge for each step: Add to Pool, Annotate and Train (see the functions below)."""
    summary = pool()
    images = summary.images
    return Nudges(
        add_to_pool=add_to_pool_nudge(images),
        annotate=annotate_nudge(images),
        train=train_nudge(project, test_fingerprint, pool),
        sort=sort_nudge(summary),
    )


def sort_nudge(summary: PoolSummary) -> SortNudge | None:
    """While any Box has an Attribute of its Label unset (ADR 0050)."""
    left = sum(a.unset for count in summary.label_counts for a in count.attributes)
    return SortNudge(boxes_left=left) if left else None


def add_to_pool_nudge(images: ImageCounts) -> AddToPoolNudge | None:
    """While fewer than POOL_RUNNING_LOW images are left to annotate, also in an empty Pool."""
    left = images.unannotated + images.incomplete
    return AddToPoolNudge(left=left, limit=POOL_RUNNING_LOW) if left < POOL_RUNNING_LOW else None


def annotate_nudge(images: ImageCounts) -> AnnotateNudge | None:
    """While any image annotate would show is left: an Unannotated or an Incomplete one."""
    if not images.unannotated + images.incomplete:
        return None
    return AnnotateNudge(unannotated=images.unannotated, incomplete=images.incomplete)


def train_nudge(
    project: Path,
    test_fingerprint: Callable[[Classes | None], str | None],
    pool: Callable[[], PoolSummary],
) -> TrainNudge | None:
    """The Train Nudge, or None when there is no reason to train now.

    With a model: Annotations saved after the newest Training run with a model
    began, counted from the annotate sessions in the Project log that ended after
    it started, so an image saved again counts again. Without one: every Label in
    at least the first of FIRST_MODEL_STEPS images. While a run is running there
    is no Nudge: the Train button is busy anyway. `test_fingerprint(labels)` is
    the test Split's fingerprint now, for those Labels (all when None); `pool` is
    the Pool's summary.
    """
    runs = [(run, read_record(run)) for run in run_folders(project)]  # each record read once
    if any(run_state(run, record) is RunState.RUNNING for run, record in runs):
        return None
    for run, read in reversed(runs):  # newest first
        record = read or {}
        if best_weights(run, record.get("family")).is_file():
            draw = pool().test_reserve.draw
            if reserve_draw_of(record) < draw:  # reshuffled since: no model scores on this draw (ADR 0035)
                return TrainNudge(kind="new_draw", run=run.name, annotated=0, background=0, sessions=0,
                                  test_reserve_changed=None, images_per_label=None, draw=draw)
            return _new_data(project, run, record, test_fingerprint)
    return _first_model(pool())


def _new_data(project: Path, run: Path, record: dict, test_fingerprint) -> TrainNudge | None:
    began = _str(record.get("date"))
    if began is None:
        return None
    since = [e for e in log_events(project) if e.event == "annotate" and e.ended is not None and e.ended > began]
    annotated = sum(e.annotated or 0 for e in since)
    background = sum(e.background or 0 for e in since)
    if not annotated + background:
        return None  # only Discarded or Skipped images, or Labels added: no new data
    try:
        changed = test_fingerprint(classes_of(record)) != _str(record.get("test_fingerprint"))
    except (JodaError, OSError):
        changed = None
    return TrainNudge(kind="new_data", run=run.name, annotated=annotated, background=background,
                 sessions=sum(1 for e in since if e.annotated or e.background), test_reserve_changed=changed,
                 images_per_label=None)


def _first_model(pool: PoolSummary) -> TrainNudge | None:
    fewest = min((count.images for count in pool.label_counts), default=0)
    reached = [step for step in FIRST_MODEL_STEPS if fewest >= step]
    if not reached:
        return None
    return TrainNudge(kind="first_model", run=None, annotated=0, background=0, sessions=0, test_reserve_changed=None,
                 images_per_label=reached[-1])


def _labels(value: object) -> list[str] | None:
    return [x for x in value if isinstance(x, str)] if isinstance(value, list) else None


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
