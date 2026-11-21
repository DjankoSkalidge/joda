"""Reading a Project's files into the API's models. The Dashboard stores nothing of its own (ADR 0012)."""

from __future__ import annotations

import csv
from pathlib import Path

from jdas.dashboard.models import (
    Epoch,
    ImageCounts,
    LabelCount,
    ProjectSummary,
    RunDetail,
    RunSummary,
    Scores,
    TestReserveSummary,
)
from jdas.inspection import ManualStatus, PoolBoxes
from jdas.lock import holder_of
from jdas.pool import Pool
from jdas.project import POOL_DIR, RUNS_DIR
from jdas.train import LOCK_FILENAME, read_record, run_state

RESULTS_CSV = "results.csv"  # written by Ultralytics after every epoch

# results.csv column → Epoch field
_EPOCH_COLUMNS = {
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "map50",
    "metrics/mAP50-95(B)": "map50_95",
}


def project_summary(project: Path) -> ProjectSummary:
    pool = Pool.open(project / POOL_DIR)
    lookup = PoolBoxes(pool).lookup
    counts = {status: 0 for status in ManualStatus}
    boxes: dict[str, int] = {label: 0 for label in pool.labels}
    images_with: dict[str, int] = {label: 0 for label in pool.labels}
    reserved_with_boxes = reserved_negatives = 0
    names = pool.images()
    for name in names:
        status, image_boxes = lookup(name)
        counts[status] += 1
        for label in {box.label for box in image_boxes}:
            images_with[label] = images_with.get(label, 0) + 1
        for box in image_boxes:
            boxes[box.label] = boxes.get(box.label, 0) + 1
        if pool.is_reserved(name):
            if image_boxes:
                reserved_with_boxes += 1
            elif status is ManualStatus.NEGATIVE:
                reserved_negatives += 1
    present = set(names)
    return ProjectSummary(
        name=project.name,
        path=str(project),
        labels=pool.labels,
        images=ImageCounts(
            total=len(names),
            annotated=counts[ManualStatus.ANNOTATED],
            negative=counts[ManualStatus.NEGATIVE],
            incomplete=counts[ManualStatus.INCOMPLETE],
            unannotated=counts[ManualStatus.UNANNOTATED],
            lost=counts[ManualStatus.LOST],
        ),
        missing=len(pool.missing_images()),
        label_counts=[LabelCount(label=label, boxes=boxes[label], images=images_with[label]) for label in boxes],
        test_reserve=TestReserveSummary(
            fraction=pool.reserve_fraction,
            negative_ratio=pool.reserve_negative_ratio,
            reserved=len(pool.reserved() & present),
            reserved_with_boxes=reserved_with_boxes,
            reserved_negatives=reserved_negatives,
            undecided=len(pool.undecided()),
        ),
    )


def run_folders(project: Path) -> list[Path]:
    """The Training runs' folders, by name; every folder in runs/ is one."""
    runs = project / RUNS_DIR
    if not runs.is_dir():
        return []
    return sorted(p for p in runs.iterdir() if p.is_dir() and not p.name.startswith("."))


def run_summary(run_dir: Path) -> RunSummary:
    return RunSummary(**_summary_fields(run_dir, read_record(run_dir) or {}))


def run_detail(run_dir: Path) -> RunDetail:
    record = read_record(run_dir) or {}
    metrics = record.get("metrics") or {}
    settings = record.get("settings")
    return RunDetail(
        **_summary_fields(run_dir, record),
        command=_str(record.get("command")),
        training_set=_str(record.get("training_set")),
        ultralytics_version=_str(record.get("ultralytics_version")),
        settings=settings if isinstance(settings, dict) else None,
        label_scores=[s for s in map(_scores, metrics.get("labels") or []) if s],
        epochs=read_epochs(run_dir / RESULTS_CSV),
    )


def read_epochs(path: Path) -> list[Epoch]:
    """The rows of a results.csv; a row being written, or not a number, is left out."""
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
    except OSError:
        return []
    epochs = []
    for row in rows:
        values = {}
        for key, value in row.items():
            if key is None or value is None:
                continue
            try:
                values[key.strip()] = float(value)
            except ValueError:
                continue
        if "epoch" not in values:
            continue
        epochs.append(Epoch(
            epoch=int(values["epoch"]),
            **{field: values.get(column) for column, field in _EPOCH_COLUMNS.items()},
            values=values,
        ))
    return epochs


def _summary_fields(run_dir: Path, record: dict) -> dict:
    state = run_state(run_dir)
    holder = holder_of(run_dir / LOCK_FILENAME) if state.value == "running" else None
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    return {
        "name": run_dir.name,
        "state": state.value,
        "date": _str(record.get("date")) or (holder.started if holder else None),
        "family": _str(record.get("family")),
        "model": _str(record.get("model")),
        "note": _str(record.get("note")),
        "split": _str(metrics.get("split")),
        "scores": _scores(metrics.get("overall")),
        "test_fingerprint": _str(record.get("test_fingerprint")),
        "onnx": bool(record.get("onnx")),
        "pid": holder.pid if holder else None,
    }


def _scores(raw: object) -> Scores | None:
    if not isinstance(raw, dict):
        return None
    try:
        return Scores.model_validate(raw)
    except ValueError:
        return None


def _str(value: object) -> str | None:
    return value if isinstance(value, str) else None
