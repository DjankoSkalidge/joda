"""Test scores computed by jdas itself, from a model's Predictions on a Split (ADR 0031, 0032).

Every run is scored here, whichever tool trained it: the Trainer only predicts. So the
scores of every family are counted the same way, and a new score is added in one place.

- Predictions are matched to the Boxes of their Label as inspect matches them: the most
  confident first, each to the unmatched Box it overlaps most, from IoU 0.5 (0.5 to 0.95 for
  mAP50-95).
- AP is interpolated at COCO's 101 recall points.
- Precision, recall and F1 are measured at one Confidence threshold for every Label: the one,
  in steps of 0.01 from 0.05 to 0.95 (the range inspect can show), with the best mean F1 (ADR 0022).
- A Label with no Boxes in the Split is left out, as Ultralytics leaves it out; "all" is the
  mean over the Labels that are scored.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from jdas.box import Box
from jdas.detector import Prediction
from jdas.inspection import MATCH_IOU, MAX_THRESHOLD, MIN_THRESHOLD, iou, yolo_label_path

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


def score(predictions: Mapping[str, Sequence[Prediction]], boxes: Mapping[str, Sequence[Box]],
          labels: Sequence[str]) -> dict:
    """The scores of `predictions` (image → Predictions) against `boxes` (image → Boxes), as Ultralytics gives them.

    Every image of the Split is in `boxes`, a Negative sample with no Boxes; an image missing
    from `predictions` had none.
    """
    scored = []
    for label in labels:
        count = sum(1 for image in boxes.values() for box in image if box.label == label)
        if not count:
            continue
        by_iou = {t: [hit for name, image in boxes.items()
                      for hit in matches(predictions.get(name, ()), image, label, t)] for t in IOUS}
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

    # The first threshold with the best mean F1: ties go to the lower one, which keeps more Predictions.
    confidence = max(THRESHOLDS, key=lambda t: (np.mean([_at(s["hits"], s["count"], t)[2] for s in scored]), -t))
    rows = []
    for s in scored:
        precision, recall, f1 = _at(s["hits"], s["count"], confidence)
        rows.append({"label": s["label"], "images": s["images"], "instances": s["count"], "precision": precision,
                     "recall": recall, "map50": s["map50"], "map50_95": s["map50_95"], "f1": f1})
    overall = {"label": "all", "images": len(boxes), "instances": sum(r["instances"] for r in rows)}
    for key in ("precision", "recall", "map50", "map50_95", "f1"):
        overall[key] = float(np.mean([r[key] for r in rows]))
    return {"overall": overall, "labels": rows, "confidence": confidence}


def label_boxes(image: Path, names: Mapping[int, str]) -> list[Box]:
    """The Boxes of `image`'s YOLO label file; none for a missing one (a Negative sample)."""
    path = yolo_label_path(image)
    if path is None or not path.is_file():
        return []
    boxes = []
    for line in path.read_text().splitlines():
        if line.strip():  # check_yolo_folder has checked every line already
            number, cx, cy, w, h = line.split()[:5]
            boxes.append(Box(names[int(number)], float(cx), float(cy), float(w), float(h)))
    return boxes
