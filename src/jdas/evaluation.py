"""Testing a model on a Split: its Trainer predicts, and jdas scores the Predictions (ADR 0032, 0033).

Used by train for a run's own test, by `jdas test` to test a run again, and by quantize to
compare a Quantized model with the export it was made from.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from jdas.box import Box
from jdas.detector import Prediction
from jdas.errors import JdasError
from jdas.scoring import MIN_CONFIDENCE, label_boxes, own_thresholds, score
from jdas.stored_predictions import VAL_PREDICTIONS, read_val_predictions, write_val_predictions
from jdas.trainers.base import Attach, Trainer
from jdas.training_run import Family, sha256_of
from jdas.yolo_folder import YoloFolder, images_of


@dataclass(frozen=True)
class Scores:
    """Test or val scores for one Label, or for all of them together (label "all")."""

    label: str
    images: int | None
    instances: int | None
    precision: float
    recall: float
    map50: float
    map50_95: float
    f1: float | None = None  # at `confidence`, like precision and recall; None when the record has none
    # A Label's precision, recall and F1 at its own threshold, chosen on val (ADR 0033): `Own`, or None
    # when it has none. Not for "all", which has only the threshold every Label shares.
    own: Own | None = None


@dataclass(frozen=True)
class Own:
    """A Label's scores at the Confidence threshold where its own F1 was best on val (ADR 0033)."""

    confidence: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class Evaluation:
    split: str
    version: str
    overall: Scores
    labels: list[Scores]
    # The Confidence threshold with the best mean F1 over the Labels: precision, recall and F1 are
    # measured there (one threshold for every Label, ADR 0022). None when there was nothing to find.
    confidence: float | None = None
    note: str | None = None  # why the Labels have no thresholds of their own, when they have none


def evaluate(trainer: Trainer, weights: Path, training_set: YoloFolder, split: str, family: Family, imgsz: int,
             device: str, cwd: Path, attach: Attach = Attach(), *, run_dir: Path,
             val_set: YoloFolder | None) -> Evaluation:
    """Test `weights` on `split`: its Trainer predicts, and jdas scores, for every family alike (ADR 0032).

    Each Label is also measured at a threshold of its own, chosen on the run's val Split
    (`val_set`, None when it is gone), whose Predictions are kept in `run_dir` (ADR 0033).
    """
    labels = [training_set.names[i] for i in sorted(training_set.names)]
    images = images_of(training_set.splits[split])
    version, predictions = _predict(trainer, weights, images, labels, family, imgsz, device, cwd, attach)
    own, note = None, None
    if val_set is None or "val" not in val_set.splits:
        note = "the run's val Split is gone"
    elif [val_set.names[i] for i in sorted(val_set.names)] != labels:
        note = "the run's val Split has other Labels"
    else:
        reuse = predictions if split == "val" and val_set.root == training_set.root else None
        val_predictions = _val_predictions(trainer, weights, val_set, labels, family, imgsz, device, cwd, attach,
                                           run_dir, reuse)
        own = own_thresholds(val_predictions, split_boxes(val_set, "val"), labels)
    scored = score(predictions, split_boxes(training_set, split), labels, own)
    return evaluation_of(split, version, scored, note)


def evaluation_of(split: str, version: str, scored: dict, note: str | None = None) -> Evaluation:
    """An Evaluation from what `scoring.score` gave for `split`; `version` names what made the Predictions."""

    def scores(d: dict) -> Scores:
        own = d.get("own")
        return Scores(d["label"], d["images"], d["instances"], d["precision"], d["recall"],
                      d["map50"], d["map50_95"], d["f1"], None if own is None else Own(**own))

    return Evaluation(split, version, scores(scored["overall"]), [scores(d) for d in scored["labels"]],
                      scored["confidence"], note)


def _predict(trainer: Trainer, weights: Path, images: list[Path], labels: list[str], family: Family, imgsz: int,
             device: str, cwd: Path, attach: Attach) -> tuple[str, dict[str, list[Prediction]]]:
    predicted = trainer.predict(weights, images, labels, family, imgsz, device, cwd, attach)
    # An image left out would be scored as one without Predictions: every Box on it missed, and no error.
    if missing := {str(p) for p in images} - set(predicted.predictions):
        raise JdasError(f"the training tool gave no result for {len(missing)} of {len(images)} images "
                        f"(such as {min(missing)}); not scored, as its scores would be too low")
    # Only the Labels trained on: rfdetr also names some Predictions __background__.
    return predicted.version, {image: [p for p in found if p.box.label in labels]
                               for image, found in predicted.predictions.items()}


def split_boxes(training_set: YoloFolder, split: str) -> dict[str, list[Box]]:
    """The Ground Truth of a Split: each of its images, by path, with its Boxes (none for a Background image)."""
    return {str(image): label_boxes(image, training_set.names) for image in images_of(training_set.splits[split])}


def _val_predictions(trainer: Trainer, weights: Path, val_set: YoloFolder, labels: list[str], family: Family,
                     imgsz: int, device: str, cwd: Path, attach: Attach, run_dir: Path,
                     reuse: dict[str, list[Prediction]] | None) -> dict[str, list[Prediction]]:
    """The val Predictions kept in the run's folder, made (again) when there are none that fit `weights`."""
    images = images_of(val_set.splits["val"])
    store = run_dir / VAL_PREDICTIONS
    fits = (sha256_of(weights), imgsz, MIN_CONFIDENCE, labels)
    if reuse is None and (kept := read_val_predictions(store, val_set.root, images, *fits)) is not None:
        return kept
    predictions = reuse if reuse is not None else _predict(trainer, weights, images, labels, family, imgsz,
                                                           device, cwd, attach)[1]
    write_val_predictions(store, val_set.root, predictions, images, *fits)
    return predictions


def evaluation_record(evaluation: Evaluation) -> dict:
    """The scores as a record keeps them, in `metrics` and each of `tests`."""
    overall = asdict(evaluation.overall)
    del overall["own"]  # only the Labels have thresholds of their own
    return {"overall": overall, "labels": [asdict(s) for s in evaluation.labels], "confidence": evaluation.confidence}


def format_evaluation(evaluation: Evaluation, weights: Path) -> str:
    """The scores as a table, with a note on what they mean."""
    if evaluation.split == "test":
        title = f"{weights.name} on the test Split:"
    else:
        title = (f"{weights.name} on the val Split (no test Split; val picked the best epoch, "
                 "so these scores flatter the model):")
    header = ["Label", "Images", "Boxes", "P", "R", "F1", "mAP50", "mAP50-95"]
    rows = [header]
    for s in [evaluation.overall, *evaluation.labels]:
        rows.append([
            s.label,
            "" if s.images is None else str(s.images),
            "" if s.instances is None else str(s.instances),
            *("" if v is None else f"{v:.3f}" for v in (s.precision, s.recall, s.f1, s.map50, s.map50_95)),
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w)
                  for i, (cell, w) in enumerate(zip(row, widths, strict=True)))
        for row in rows
    ]
    notes = []
    if evaluation.confidence is not None:
        notes.append(f"P, R and F1 at Confidence threshold {evaluation.confidence:.2f}, where F1 is best; "
                     "inspect starts there")
    owns = [(s.label, s.own) for s in evaluation.labels if s.own is not None]
    if owns:
        notes.append("Each Label at its own threshold, chosen on val: " + ", ".join(
            f"{label} {own.confidence:.2f} (P {own.precision:.3f}, R {own.recall:.3f}, F1 {own.f1:.3f})"
            for label, own in owns))
    elif evaluation.note:
        notes.append(f"No Confidence thresholds per Label: {evaluation.note}")
    return "\n".join([title, *lines, *notes])
