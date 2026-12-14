"""The side programs' predict action (ADR 0031), run here against a stand-in for the training tool.

They run in the tool's own environment, never imported by joda; here `runpy` runs them in-process
with a fake `ultralytics` or `rfdetr` module, so a change in how they read the tool's results shows.
"""

import importlib.metadata
import json
import runpy
import sys
import types
from pathlib import Path

import pytest
from conftest import make_image

from joda.trainers.rfdetr import SIDE as RFDETR_SIDE
from joda.trainers.ultralytics import SIDE as ULTRALYTICS_SIDE


class Values(list):
    """A list with the `.tolist()` of the tensors and arrays the tools give."""

    def tolist(self):
        return list(self)


def images(tmp_path, count):
    folder = tmp_path / "images"
    for index in range(count):
        make_image(folder, f"{index:02d}.jpg")
    return [str(folder / f"{index:02d}.jpg") for index in range(count)]


def run_side(side, tmp_path, monkeypatch, args):
    out = tmp_path / "out.json"
    arguments = tmp_path / "args.json"
    arguments.write_text(json.dumps({**args, "out": str(out)}))
    monkeypatch.setattr(sys, "argv", [str(side), str(arguments)])
    runpy.run_path(str(side), run_name="__main__")
    return json.loads(out.read_text())


# --- Ultralytics ------------------------------------------------------------------------------


def fake_ultralytics(monkeypatch, drop=0):
    """Every image gets one cat Box; `drop` results are left off the end of each batch."""

    class YOLO:
        def __init__(self, weights):
            pass

        def predict(self, batch, **settings):
            boxes = types.SimpleNamespace(xywhn=Values([[0.5, 0.5, 0.2, 0.2]]), cls=Values([0.0]), conf=Values([0.9]))
            return [types.SimpleNamespace(boxes=boxes, names={0: "cat"}) for _ in batch[:len(batch) - drop]]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="8.9.9", YOLO=YOLO))


def ultralytics_args(paths):
    return {"action": "predict", "model_class": "YOLO", "weights": "best.pt", "imgsz": 640, "device": "cpu",
            "images": paths, "threshold": 0.001}


def test_ultralytics_side_gives_each_image_its_predictions_by_label_name(tmp_path, monkeypatch):
    fake_ultralytics(monkeypatch)
    paths = images(tmp_path, 10)  # two batches: 8 and 2

    result = run_side(ULTRALYTICS_SIDE, tmp_path, monkeypatch, ultralytics_args(paths))

    assert result["version"] == "8.9.9"
    assert sorted(result["predictions"]) == paths
    assert result["predictions"][paths[9]] == [["cat", 0.5, 0.5, 0.2, 0.2, 0.9]]


def test_ultralytics_side_fails_when_a_batch_comes_back_short(tmp_path, monkeypatch):
    fake_ultralytics(monkeypatch, drop=1)

    with pytest.raises(SystemExit, match="7 results for a batch of 8 images"):
        run_side(ULTRALYTICS_SIDE, tmp_path, monkeypatch, ultralytics_args(images(tmp_path, 8)))

    assert not (tmp_path / "out.json").exists()


# --- RF-DETR ----------------------------------------------------------------------------------


def fake_rfdetr(monkeypatch, drop=0, single=False):
    """Every image gets one cat Box over its middle; `single` gives one Detections instead of a list."""

    def detections(image):
        width, height = image.size
        return types.SimpleNamespace(
            xyxy=Values([[0.4 * width, 0.4 * height, 0.6 * width, 0.6 * height]]),
            class_id=[0], confidence=[0.9], data={"class_name": ["cat"]},
        )

    class RFDETRMedium:
        def __init__(self, **options):
            pass

        def predict(self, images, threshold):
            found = [detections(image) for image in images[:len(images) - drop]]
            return found[0] if single else found

    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETRMedium=RFDETRMedium))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.9.9")


def rfdetr_args(paths):
    return {"action": "predict", "model_class": "RFDETRMedium", "weights": "best.pth", "resolution": 576,
            "device": "cpu", "labels": ["cat", "dog"], "images": paths, "threshold": 0.001}


def test_rfdetr_side_gives_each_image_its_predictions_normalised_to_it(tmp_path, monkeypatch):
    fake_rfdetr(monkeypatch)
    paths = images(tmp_path, 10)

    result = run_side(RFDETR_SIDE, tmp_path, monkeypatch, rfdetr_args(paths))

    assert result["version"] == "1.9.9"
    assert sorted(result["predictions"]) == paths
    [[label, cx, cy, w, h, confidence]] = result["predictions"][paths[0]]
    assert (label, confidence) == ("cat", 0.9)
    assert (cx, cy, w, h) == pytest.approx((0.5, 0.5, 0.2, 0.2))


def test_rfdetr_side_takes_one_detections_for_a_batch_of_one(tmp_path, monkeypatch):
    fake_rfdetr(monkeypatch, single=True)
    paths = images(tmp_path, 1)

    assert sorted(run_side(RFDETR_SIDE, tmp_path, monkeypatch, rfdetr_args(paths))["predictions"]) == paths


def test_rfdetr_side_fails_when_one_detections_comes_for_a_larger_batch(tmp_path, monkeypatch):
    fake_rfdetr(monkeypatch, single=True)

    with pytest.raises(SystemExit, match="1 results for a batch of 3 images"):
        run_side(RFDETR_SIDE, tmp_path, monkeypatch, rfdetr_args(images(tmp_path, 3)))


def test_rfdetr_side_fails_when_a_batch_comes_back_short(tmp_path, monkeypatch):
    fake_rfdetr(monkeypatch, drop=2)

    with pytest.raises(SystemExit, match="6 results for a batch of 8 images"):
        run_side(RFDETR_SIDE, tmp_path, monkeypatch, rfdetr_args(images(tmp_path, 8)))


# --- joda's side ------------------------------------------------------------------------------


def test_training_fails_instead_of_scoring_when_the_tool_leaves_an_image_out(tmp_path, capsys):
    from helpers import FakeTrainer, run, training_set

    from joda.trainers.base import Predicted

    class ShortTrainer(FakeTrainer):
        def predict(self, weights, images, *rest, **options):
            found = super().predict(weights, images, *rest, **options)
            first = min(found.predictions)
            return Predicted(found.version, {k: v for k, v in found.predictions.items() if k != first})

    code, _, _ = run(["yolo", str(training_set(tmp_path / "set")), "-y"], trainer=ShortTrainer())

    assert code == 1
    assert "gave no result for 1 of 1 images" in capsys.readouterr().err
    record = json.loads(next(Path(tmp_path / "runs").glob("*/joda_train.json")).read_text())
    assert record["metrics"] is None and "gave no result" in record["error"]
