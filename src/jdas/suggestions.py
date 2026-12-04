"""Suggestions: Boxes a Training run's model draws for annotate to start an image with (ADR 0045).

Each Label is suggested at its own Confidence threshold, the one where its F1 on val was best
(ADR 0033); a Label without one at the run's shared threshold (ADR 0022). A model that is
neither a tested run's ONNX export nor a Quantized model (ADR 0048) has no thresholds, and is refused.
A run that learned a Label by an Attribute suggests plain Boxes of that Label: the Choice its
class stands for is never set, as nobody would see it before it was saved; Sort Boxes sets it
(ADR 0050). Its classes overlapping on one object (hand_left and hand_right on one hand) are one
Suggestion, the most confident.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from jdas.annotation import SAME_OBJECT_IOU, box_from_corners
from jdas.box import Box, iou
from jdas.classes import Classes, classes_of_model
from jdas.errors import JdasError
from jdas.training_run import best_confidence, label_thresholds, run_of_model

if TYPE_CHECKING:
    from jdas.detector import Detector

Say = Callable[[str], None]
LoadModel = Callable[[Path, float], "Detector"]


@dataclass(frozen=True)
class Suggester:
    """Turns an upright image into Suggestions: the model's Boxes over their Labels' thresholds."""

    run: str
    thresholds: dict[str, float]  # only the Labels (the classes) it suggests
    detector: Detector
    classes: Classes  # the model's: each a Label, or a Label's Choice (ADR 0050)

    def __call__(self, image: Image.Image) -> list[Box]:
        boxes: list[Box] = []
        confidence: list[float] = []
        for prediction in self.detector.predict(image):
            box = prediction.box
            threshold = self.thresholds.get(box.label)
            if threshold is None or prediction.confidence < threshold:
                continue
            trained = self.classes.named(box.label)
            by_choice = trained is not None and trained.attribute is not None
            label = trained.label if trained is not None else box.label  # a class stands for its Label, unset
            left, top = max(box.cx - box.w / 2, 0), max(box.cy - box.h / 2, 0)
            right, bottom = min(box.cx + box.w / 2, 1), min(box.cy + box.h / 2, 1)
            if right <= left or bottom <= top:
                continue
            placed = box_from_corners(label, left, top, right, bottom)
            if by_choice:  # hand_left and hand_right on one hand: one hand, where the surer class put it
                same = next((i for i, kept in enumerate(boxes)
                             if kept.label == label and iou(kept, placed) >= SAME_OBJECT_IOU), None)
                if same is not None:
                    if prediction.confidence > confidence[same]:
                        boxes[same], confidence[same] = placed, prediction.confidence
                    continue
            boxes.append(placed)
            confidence.append(prediction.confidence)
        return boxes


def open_suggester(model: Path, checking: list[str], load_model: LoadModel, say: Say) -> Suggester:
    """The Suggester of `model` for the Labels a session checks; `say` is told what the user should know."""
    model = model.expanduser()
    run = run_of_model(model).name
    own, shared = label_thresholds(model), best_confidence(model)
    if not own and shared is None:
        raise JdasError(f"{model} is not the ONNX export of a tested Training run, nor a Quantized model, so "
                        "there are no Confidence thresholds to suggest Boxes at; run 'jdas test' on its run first")
    # The model's Labels are only known once it is loaded; until then, the lowest threshold it may need.
    detector = load_model(model, min([*own.values(), *([shared] if shared is not None else [])]))
    classes = classes_of_model(model, list(detector.labels))
    # Each class whose Label the session checks, in the session's Label order.
    suggested = [c.name for label in checking for c in classes.classes if c.label == label]
    if not suggested:
        raise JdasError(f"the model of {run} knows none of the Labels this session checks "
                        f"({', '.join(checking)}); its Labels: {', '.join(detector.labels)}")
    thresholds = {label: own[label] for label in suggested if label in own}
    if without := [label for label in suggested if label not in own]:
        if shared is None:
            raise JdasError(f"{run} has no Confidence threshold for {', '.join(without)}; "
                            "run 'jdas test' on it first")
        thresholds |= {label: shared for label in without}

    def described(label: str) -> str:
        return f"{label} ≥ {thresholds[label]:.2f}" + ("" if label in own else " (the run's shared threshold)")

    say(f"Suggestions from {run} on the {detector.device}: {', '.join(map(described, suggested))}")
    if unknown := [label for label in checking if label not in classes.labels]:
        say(f"No Suggestions for {', '.join(unknown)}: {run} was not trained on "
            f"{'it' if len(unknown) == 1 else 'them'}")
    return Suggester(run, thresholds, detector, classes)
