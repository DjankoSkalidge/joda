"""Test scores computed by jdas itself, from a model's Predictions on a Split (ADR 0031, 0032).

Every run is scored here, whichever tool trained it: the Trainer only predicts. So the
scores of every family are counted the same way, and a new score is added in one place.

- Predictions are matched to the Boxes of their Label as inspect matches them: the most
  confident first, each to the unmatched Box it overlaps most, from IoU 0.5 (0.5 to 0.95 for
  mAP50-95).
- AP is interpolated at COCO's 101 recall points.
- Precision, recall and F1 are measured at one Confidence threshold for every Label: the one,
  in steps of 0.01 from 0.05 to 0.95 (the range inspect can show), with the best mean F1 (ADR 0022).
- Beside that, each Label is measured at a threshold of its own, chosen where its F1 is best
  on another Split, val, so that it is not chosen on the images it is measured on (ADR 0033).
- A Label with no Boxes in the Split is left out, as Ultralytics leaves it out; "all" is the
  mean over the Labels that are scored.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np

from jdas.box import Box, iou
from jdas.detector import Prediction
from jdas.yolo_folder import yolo_label_path

MATCH_IOU = 0.5  # a Prediction matches a Box it overlaps this much, as in mAP50; inspect's Mistakes too
MIN_THRESHOLD = 0.05  # the Confidence thresholds scored, and the ones inspect can show
MAX_THRESHOLD = 0.95
SCORER = "jdas"  # recorded with every test scored here; a test without it has Ultralytics' scores (ADR 0032)
MIN_CONFIDENCE = 0.01  # the least confident Prediction a Trainer reports: AP needs the unconfident ones too
IOUS = tuple(round(MATCH_IOU + 0.05 * i, 2) for i in range(10))  # 0.5, 0.55, ... 0.95: mAP50-95
THRESHOLDS = tuple(round(t, 2) for t in np.arange(MIN_THRESHOLD, MAX_THRESHOLD + 0.005, 0.01))

Hits = list[tuple[float, bool]]  # (confidence, matched) of each Prediction


def matches(predictions: Sequence[Prediction], boxes: Sequence[Box], label: str, threshold_iou: float) -> Hits:
    """Each Prediction of `label` on one image, the most confident first, and whether it matched a Box."""
    unmatched = [box for box in boxes if box.label == label]
    hits = []
    for prediction in sorted((p for p in predictions if p.box.label == label), key=lambda p: -p.confidence):
        best, at = max(((iou(prediction.box, box), i) for i, box in enumerate(unmatched)), default=(0.0, -1))
        matched = best >= threshold_iou
        if matched:
            del unmatched[at]
        hits.append((prediction.confidence, matched))
    return hits


def average_precision(hits: Hits, boxes: int) -> float:
    """COCO's AP: precision made monotone, then averaged at 101 recall points from 0 to 1."""
    if not hits or not boxes:
        return 0.0
    hits = sorted(hits, key=lambda hit: -hit[0])
    true = np.cumsum([matched for _, matched in hits])
    precision = true / np.arange(1, len(hits) + 1)
    recall = true / boxes
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    reached = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in reached]))


def _at(hits: Hits, boxes: int, threshold: float) -> tuple[float, float, float]:
    """Precision, recall and F1 of the Predictions at `threshold` or above."""
    kept = [matched for confidence, matched in hits if confidence >= threshold]
    true = sum(kept)
    precision = true / len(kept) if kept else 0.0
    recall = true / boxes if boxes else 0.0
    return precision, recall, (2 * precision * recall / (precision + recall) if precision + recall else 0.0)


def _count(boxes: Mapping[str, Sequence[Box]], label: str) -> int:
    return sum(1 for image in boxes.values() for box in image if box.label == label)


def _hits(predictions: Mapping[str, Sequence[Prediction]], boxes: Mapping[str, Sequence[Box]], label: str,
          threshold_iou: float) -> Hits:
    return [hit for name, image in boxes.items() for hit in matches(predictions.get(name, ()), image, label,
                                                                     threshold_iou)]


def _best(candidates: Sequence[float], f1: Callable[[float], float]) -> float:
    """The first threshold with the best F1: ties go to the lower one, which keeps more Predictions."""
    return max(candidates, key=lambda t: (f1(t), -t))


def own_thresholds(predictions: Mapping[str, Sequence[Prediction]], boxes: Mapping[str, Sequence[Box]],
                   labels: Sequence[str]) -> dict[str, float | None]:
    """Each Label's Confidence threshold where its own F1 is best (ADR 0033); None for a Label without Boxes.

    Given the val Split, so that test can measure each Label at a threshold not chosen on it.
    """
    chosen: dict[str, float | None] = {}
    for label in labels:
        count = _count(boxes, label)
        hits = _hits(predictions, boxes, label, MATCH_IOU)
        # The lambda is used up within this iteration, so it cannot see a later label's values.
        chosen[label] = _best(THRESHOLDS, lambda t: _at(hits, count, t)[2]) if count else None  # noqa: B023
    return chosen


def score(predictions: Mapping[str, Sequence[Prediction]], boxes: Mapping[str, Sequence[Box]],
          labels: Sequence[str], own: Mapping[str, float | None] | None = None) -> dict:
    """The scores of `predictions` (image → Predictions) against `boxes` (image → Boxes), as Ultralytics gives them.

    Every image of the Split is in `boxes`, a Background image with no Boxes; an image missing
    from `predictions` had none. `own` is each Label's threshold of its own (`own_thresholds`
    on val): each Label row gets its precision, recall and F1 there as `own`, or None without
    one (no `own` at all: val could not be predicted).
    """
    scored: list[_Scored] = []
    for label in labels:
        count = _count(boxes, label)
        if not count:
            continue
        by_iou = {t: _hits(predictions, boxes, label, t) for t in IOUS}
        scored.append({
            "label": label, "count": count, "hits": by_iou[MATCH_IOU],
            "images": sum(1 for image in boxes.values() if any(box.label == label for box in image)),
            "map50": average_precision(by_iou[MATCH_IOU], count),
            "map50_95": float(np.mean([average_precision(by_iou[t], count) for t in IOUS])),
        })
    if not scored:
        empty = {"label": "all", "images": len(boxes), "instances": 0, "precision": 0.0, "recall": 0.0,
                 "map50": 0.0, "map50_95": 0.0, "f1": 0.0}
        return {"overall": empty, "labels": [], "confidence": None}

    confidence = _best(THRESHOLDS, lambda t: float(np.mean([_at(s["hits"], s["count"], t)[2] for s in scored])))
    rows = []
    for s in scored:
        precision, recall, f1 = _at(s["hits"], s["count"], confidence)
        rows.append({"label": s["label"], "images": s["images"], "instances": s["count"], "precision": precision,
                     "recall": recall, "map50": s["map50"], "map50_95": s["map50_95"], "f1": f1,
                     "own": _own(s, (own or {}).get(s["label"]))})
    overall = {"label": "all", "images": len(boxes), "instances": sum(s["count"] for s in scored)}
    for key in ("precision", "recall", "map50", "map50_95", "f1"):
        overall[key] = float(np.mean([r[key] for r in rows]))
    return {"overall": overall, "labels": rows, "confidence": confidence}


class _Scored(TypedDict):
    """A Label's matches before a Confidence threshold is chosen."""

    label: str
    count: int  # its Ground Truth Boxes
    hits: Hits
    images: int
    map50: float
    map50_95: float


def _own(scored: _Scored, threshold: float | None) -> dict | None:
    if threshold is None:
        return None
    precision, recall, f1 = _at(scored["hits"], scored["count"], threshold)
    return {"confidence": threshold, "precision": precision, "recall": recall, "f1": f1}


def label_boxes(image: Path, names: Mapping[int, str]) -> list[Box]:
    """The Boxes of `image`'s YOLO label file; none for a missing one (a Background image)."""
    path = yolo_label_path(image)
    if path is None or not path.is_file():
        return []
    boxes = []
    for line in path.read_text().splitlines():
        if line.strip():  # check_yolo_folder has checked every line already
            number, cx, cy, w, h = line.split()[:5]
            boxes.append(Box(names[int(number)], float(cx), float(cy), float(w), float(h)))
    return boxes
