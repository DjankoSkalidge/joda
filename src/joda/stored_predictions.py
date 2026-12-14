"""A run's val Predictions, kept in its folder (ADR 0033): `predictions/val.json`.

The best weights' Predictions on the run's own val Split, down to MIN_CONFIDENCE, as they
were scored: whole images, by the training tool, only the Labels the run trained on. Every
image of the Split is listed, one without Predictions with none. Each test chooses the
Labels' own Confidence thresholds from it, and an inference tool can choose its own.

    {"split": "val", "weights_sha256": ..., "imgsz": 576, "min_confidence": 0.01,
     "labels": ["hotdog", "pizza"],
     "images": {"images/val/p001.jpg": [["pizza", cx, cy, w, h, confidence], ...], ...}}

Images are keyed by their path in the Training set, boxes are YOLO's (centre and size, as
fractions of the image). The header says what the Predictions belong to: a file whose
weights, image size, floor, Labels or images do not match is made again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from joda.atomic import atomic_replace
from joda.box import Box
from joda.detector import Prediction

PREDICTIONS_DIR = "predictions"
VAL_PREDICTIONS = f"{PREDICTIONS_DIR}/val.json"
DECIMALS = 6


def write_val_predictions(path: Path, root: Path, predictions: Mapping[str, Sequence[Prediction]],
                          images: Sequence[Path], weights_sha256: str, imgsz: int, min_confidence: float,
                          labels: Sequence[str]) -> None:
    """Write `predictions` (image path → Predictions) of the val images of the Training set at `root`."""
    rows = {
        _key(image, root): [[p.box.label, *(round(v, DECIMALS) for v in (p.box.cx, p.box.cy, p.box.w, p.box.h,
                                                                           p.confidence))]
                            for p in predictions.get(str(image), ())]
        for image in images
    }
    data = {"split": "val", "weights_sha256": weights_sha256, "imgsz": imgsz, "min_confidence": min_confidence,
            "labels": list(labels), "images": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_replace(path) as tmp:  # never a half-written file: a stop while testing leaves none
        tmp.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def read_val_predictions(path: Path, root: Path, images: Sequence[Path], weights_sha256: str, imgsz: int,
                         min_confidence: float, labels: Sequence[str]) -> dict[str, list[Prediction]] | None:
    """The val Predictions in `path` by image path, or None when there are none that fit."""
    try:
        data = json.loads(path.read_text())
        header = (data["split"], data["weights_sha256"], data["imgsz"], data["min_confidence"], data["labels"])
        if header != ("val", weights_sha256, imgsz, min_confidence, list(labels)):
            return None
        stored = data["images"]
        if set(stored) != {_key(image, root) for image in images}:
            return None
        return {str(image): [Prediction(Box(label, float(cx), float(cy), float(w), float(h)), float(confidence))
                             for label, cx, cy, w, h, confidence in stored[_key(image, root)]]
                for image in images}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _key(image: Path, root: Path) -> str:
    return image.relative_to(root).as_posix()
