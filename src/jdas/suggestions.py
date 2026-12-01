"""Suggestions: Boxes a Training run's model draws for annotate to start an image with (ADR 0045).

Each Label is suggested at its own Confidence threshold, the one where its F1 on val was best
(ADR 0033); a Label without one at the run's shared threshold (ADR 0022). A model that is
neither a tested run's ONNX export nor a Quantized model (ADR 0048) has no thresholds, and is refused.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from jdas.annotation import box_from_corners
from jdas.box import Box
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
    thresholds: dict[str, float]  # only the Labels it suggests
    detector: Detector

    def __call__(self, image: Image.Image) -> list[Box]:
        boxes = []
        for prediction in self.detector.predict(image):
            box = prediction.box
            threshold = self.thresholds.get(box.label)
            if threshold is None or prediction.confidence < threshold:
                continue
            left, top = max(box.cx - box.w / 2, 0), max(box.cy - box.h / 2, 0)
            right, bottom = min(box.cx + box.w / 2, 1), min(box.cy + box.h / 2, 1)
            if right > left and bottom > top:
                boxes.append(box_from_corners(box.label, left, top, right, bottom))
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
    suggested = [label for label in checking if label in detector.labels]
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
    if unknown := [label for label in checking if label not in suggested]:
        say(f"No Suggestions for {', '.join(unknown)}: {run} was not trained on "
            f"{'it' if len(unknown) == 1 else 'them'}")
    return Suggester(run, thresholds, detector)
