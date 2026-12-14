"""Suggestions from a Training run's model, each Label at its own Confidence threshold (ADR 0045)."""

import json

import pytest
from PIL import Image

from joda.box import Box
from joda.detector import Prediction
from joda.errors import JodaError
from joda.suggestions import open_suggester


class FakeDetector:
    device = "CPU"

    def __init__(self, labels=("cat", "dog"), predictions=()):
        self.labels = list(labels)
        self.predictions = list(predictions)

    def predict(self, image):
        return self.predictions


def a_run(tmp_path, metrics):
    onnx = tmp_path / "runs" / "001-yolo26m" / "weights" / "best.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"onnx")
    (onnx.parent.parent / "joda_train.json").write_text(json.dumps({"onnx": str(onnx), "metrics": metrics}))
    return onnx


def own(label, confidence):
    return {"label": label, "own": None if confidence is None else {"confidence": confidence}}


def opened(onnx, checking=("cat", "dog"), detector=None):
    said, loaded = [], []

    def load(model, min_score):
        loaded.append(min_score)
        return detector or FakeDetector()

    suggester = open_suggester(onnx, list(checking), load, said.append)
    return suggester, said, loaded


def test_each_label_is_suggested_at_its_own_threshold(tmp_path):
    onnx = a_run(tmp_path, {"confidence": 0.5, "labels": [own("cat", 0.2), own("dog", 0.7)]})
    detector = FakeDetector(predictions=[
        Prediction(Box("cat", 0.5, 0.5, 0.2, 0.2), 0.3),  # over cat's 0.2
        Prediction(Box("dog", 0.5, 0.5, 0.2, 0.2), 0.6),  # under dog's 0.7
        Prediction(Box("dog", 0.95, 0.5, 0.2, 0.2), 0.9),  # reaches past the edge: cut there
    ])

    suggester, said, loaded = opened(onnx, detector=detector)

    assert suggester(Image.new("RGB", (10, 10))) == [Box("cat", 0.5, 0.5, 0.2, 0.2), Box("dog", 0.925, 0.5, 0.15, 0.2)]
    assert loaded == [0.2]
    assert said == ["Suggestions from 001-yolo26m on the CPU: cat ≥ 0.20, dog ≥ 0.70"]


def test_a_label_without_its_own_threshold_takes_the_shared_one(tmp_path):
    onnx = a_run(tmp_path, {"confidence": 0.5, "labels": [own("cat", 0.2), own("dog", None)]})

    suggester, said, _ = opened(onnx)

    assert suggester.thresholds == {"cat": 0.2, "dog": 0.5}
    assert "dog ≥ 0.50 (the run's shared threshold)" in said[0]


def test_labels_the_run_was_not_trained_on_get_no_suggestions(tmp_path):
    onnx = a_run(tmp_path, {"confidence": 0.5, "labels": [own("cat", 0.2)]})

    suggester, said, _ = opened(onnx, checking=["cat", "bird"], detector=FakeDetector(labels=["cat"]))

    assert suggester.thresholds == {"cat": 0.2}
    assert said[1] == "No Suggestions for bird: 001-yolo26m was not trained on it"


def test_a_model_knowing_none_of_the_labels_checked_is_refused(tmp_path):
    onnx = a_run(tmp_path, {"confidence": 0.5, "labels": [own("cat", 0.2)]})

    with pytest.raises(JodaError, match="knows none of the Labels this session checks"):
        opened(onnx, checking=["bird"])


def test_a_model_of_no_tested_run_is_refused_before_it_loads(tmp_path):
    onnx = tmp_path / "best.onnx"
    onnx.write_bytes(b"onnx")

    with pytest.raises(JodaError, match="not the ONNX export of a tested Training run.*joda test"):
        open_suggester(onnx, ["cat"], lambda model, min_score: pytest.fail("loaded"), print)
