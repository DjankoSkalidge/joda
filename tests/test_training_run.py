"""What a Training run is: its families, settings, model names, weights and states."""

import json

import pytest
from helpers import a_run, run, training_set

from joda.cli import _build_parser
from joda.errors import JodaError
from joda.training_run import (
    FAMILIES,
    OPTIONS,
    base_model,
    best_confidence,
    best_weights,
    reserve_draw_of,
    check_option,
    imgsz_of,
    label_thresholds,
    resolve_model,
    run_settings,
)

RF = FAMILIES["rf-detr"]


# --- the families -------------------------------------------------------------------------


def test_every_family_offers_its_default_model_among_its_models():
    assert {name: f.default_model for name, f in FAMILIES.items()} == {
        "yolo": "yolo26m", "rt-detr": "rtdetr-l", "rf-detr": "rf-detr-medium"}
    assert all(f.default_model in f.models for f in FAMILIES.values())
    assert FAMILIES["yolo"].models == (
        "yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x", "yolo12n", "yolo12s", "yolo12m", "yolo12l", "yolo12x",
        "yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x")
    assert FAMILIES["rt-detr"].models == ("rtdetr-l", "rtdetr-x")


# --- settings -------------------------------------------------------------------------------


@pytest.mark.parametrize(("key", "value", "expected"), [
    ("batch", 0.7, 0.7), ("batch", 16.0, 16), ("imgsz", 1280, 1280), ("epochs", 3.0, 3), ("patience", 1, 1),
    ("lr0", 1, 1.0), ("lrf", 0.1, 0.1), ("weight_decay", 0, 0.0), ("optimizer", "AdamW", "AdamW"),
    ("warmup_epochs", 5, 5.0), ("warmup_epochs", 0.5, 0.5), ("warmup_epochs", 0, 0.0),
])
def test_check_option_gives_the_value_as_ultralytics_takes_it(key, value, expected):
    checked = check_option(key, value)

    assert checked == expected and type(checked) is type(expected)


@pytest.mark.parametrize(("key", "value"), [
    ("momentum", 0.9), ("batch", True), ("batch", float("nan")), ("imgsz", 640.5), ("imgsz", 16), ("epochs", "5"),
])
def test_check_option_refuses_what_a_run_cannot_change_or_train_with(key, value):
    with pytest.raises(ValueError):
        check_option(key, value)


def test_every_option_has_a_flag():
    args = _build_parser().parse_args(["train", "yolo", "folder"])

    assert all(getattr(args, option.key) is None for option in OPTIONS)


def test_an_adam_optimizer_warms_the_biases_up_from_zero_as_auto_does():
    assert run_settings(FAMILIES["yolo"], {"optimizer": "AdamW"})["warmup_bias_lr"] == 0.0
    assert "warmup_bias_lr" not in run_settings(FAMILIES["yolo"], {"optimizer": "SGD"})


def test_choosing_auto_drops_a_familys_own_lr0_which_auto_would_ignore():
    settings = run_settings(FAMILIES["rt-detr"], {"optimizer": "auto"})

    assert settings["optimizer"] == "auto" and "lr0" not in settings


def test_rt_detr_takes_lr0_with_its_own_optimizer():
    assert run_settings(FAMILIES["rt-detr"], {"lr0": 0.0002})["lr0"] == 0.0002


def test_rf_detr_trains_with_its_own_settings_only_at_its_models_size():
    assert run_settings(RF, model="rf-detr-medium.pth") == {
        "epochs": 100, "patience": 20, "batch": "auto", "lr0": 0.0001, "weight_decay": 0.0001,
        "warmup_epochs": 0.0, "imgsz": 576}
    assert run_settings(RF, model="rf-detr-nano.pth")["imgsz"] == 384
    assert run_settings(RF, model="rf-detr-large-2026.pth")["imgsz"] == 704
    assert run_settings(RF, {"imgsz": 640}, model="rf-detr-nano.pth")["imgsz"] == 640


@pytest.mark.parametrize(("options", "match"), [
    ({"optimizer": "AdamW"}, "does not take optimizer"),
    ({"lrf": 0.1}, "does not take lrf"),
    ({"batch": 0.7}, "not a share of GPU memory"),
])
def test_rf_detr_refuses_what_rfdetr_does_not_train_with(options, match):
    with pytest.raises(ValueError, match=match):
        run_settings(RF, options, model="rf-detr-medium.pth")


def test_batch_auto_is_rf_detrs_only():
    assert run_settings(RF, {"batch": 8}, model="rf-detr-medium.pth")["batch"] == 8
    with pytest.raises(ValueError, match="batch auto is RF-DETR's"):
        run_settings(FAMILIES["yolo"], {"batch": "auto"})


def test_lr0_needs_no_optimizer_for_rf_detr():
    assert run_settings(RF, {"lr0": 0.0002}, model="rf-detr-medium.pth")["lr0"] == 0.0002


@pytest.mark.parametrize(("record", "expected"), [
    ({"settings": {"imgsz": 960}}, 960), ({"settings": {}}, 640), ({}, 640), (None, 640),
    ({"settings": {"imgsz": "big"}}, 640), ({"settings": "broken"}, 640),
])
def test_imgsz_of_reads_a_runs_size_and_falls_back_to_the_default(record, expected):
    assert imgsz_of(record) == expected


# --- models and weights ---------------------------------------------------------------------


def test_model_names_get_pt_and_files_become_absolute(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")

    assert resolve_model("yolo26s") == "yolo26s.pt"
    assert resolve_model("yolo26s.pt") == "yolo26s.pt"
    assert resolve_model(str(weights)) == str(weights)
    with pytest.raises(JodaError, match="no model file"):
        resolve_model(str(tmp_path / "missing.pt"))


def test_rf_detr_model_names_get_pth():
    assert resolve_model("rf-detr-small", RF) == "rf-detr-small.pth"
    assert resolve_model("rf-detr-small.pth", RF) == "rf-detr-small.pth"


def test_a_runs_weights_lead_back_to_the_pretrained_model_through_a_chain_of_runs(tmp_path):
    first = a_run(tmp_path, "001-rf-detr-small", "rf-detr-small.pth")
    second = a_run(tmp_path, "002-checkpoint_best_total", str(first))

    assert base_model(str(second), RF) == "rf-detr-small"
    assert resolve_model(str(second), RF) == str(second)
    assert run_settings(RF, model=str(second))["imgsz"] == 512  # the base model's size


def test_rf_detr_weights_from_outside_a_run_are_refused(tmp_path):
    stray = tmp_path / "someones.pth"
    stray.write_bytes(b"?")
    other_family = a_run(tmp_path, "001-yolo26m", "yolo26m.pt", family="yolo")

    for weights in (stray, other_family):
        with pytest.raises(JodaError, match="size cannot be told"):
            resolve_model(str(weights), RF)


def test_the_best_weights_are_the_total_ones_or_emas_when_training_was_stopped(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()

    assert best_weights(tmp_path, RF) == weights / "checkpoint_best_total.pth"  # nothing there yet
    (weights / "checkpoint_best_ema.pth").write_bytes(b"ema")
    assert best_weights(tmp_path, "rf-detr") == weights / "checkpoint_best_ema.pth"
    (weights / "checkpoint_best_total.pth").write_bytes(b"total")
    assert best_weights(tmp_path, "rf-detr") == weights / "checkpoint_best_total.pth"
    assert best_weights(tmp_path, "yolo") == weights / "best.pt"
    assert best_weights(tmp_path, None) == weights / "best.pt"


def test_best_confidence_is_read_from_the_record_of_the_run_the_model_belongs_to(tmp_path):
    folder = training_set(tmp_path / "set")
    run(["yolo", str(folder), "-y"])
    onnx = tmp_path / "runs" / "001-yolo26m" / "weights" / "best.onnx"

    assert best_confidence(onnx) == 0.18
    elsewhere = tmp_path / "copy" / "weights" / "best.onnx"  # a copy: its folder has no record naming it
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_bytes(b"onnx")
    assert best_confidence(elsewhere) is None



def a_tested_run(tmp_path, metrics, tests=()):
    run_dir = tmp_path / "runs" / "001-yolo26m"
    onnx = run_dir / "weights" / "best.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"onnx")
    (run_dir / "joda_train.json").write_text(json.dumps({"onnx": str(onnx), "metrics": metrics, "tests": list(tests)}))
    return onnx


def row(label, own):
    return {"label": label, "precision": 0.5, "own": None if own is None else {"confidence": own, "f1": 0.5}}


def test_each_labels_own_threshold_comes_from_the_newest_test_that_chose_one(tmp_path):
    onnx = a_tested_run(
        tmp_path,
        metrics={"confidence": 0.3, "labels": [row("cat", 0.2), row("dog", 0.6), row("bird", None)]},
        tests=[{"confidence": 0.3, "labels": [row("cat", 0.41), row("dog", None)]}],
    )

    assert label_thresholds(onnx) == {"cat": 0.41, "dog": 0.6}
    assert label_thresholds(tmp_path / "elsewhere.onnx") == {}


def test_a_run_tested_before_labels_had_thresholds_of_their_own_has_none(tmp_path):
    onnx = a_tested_run(tmp_path, metrics={"confidence": 0.3, "labels": [{"label": "cat", "precision": 0.5}]})

    assert label_thresholds(onnx) == {}
    assert best_confidence(onnx) == 0.3

@pytest.mark.parametrize(("record", "draw"), [
    ({"reserve_draw": 3}, 3), ({"reserve_draw": None}, 1), ({}, 1), (None, 1),
    ({"reserve_draw": 0}, 1), ({"reserve_draw": True}, 1), ({"reserve_draw": "2"}, 1),
])
def test_a_run_that_does_not_say_which_reserve_draw_it_trained_under_was_trained_under_draw_1(record, draw):
    assert reserve_draw_of(record) == draw


# --- the running state (ADR 0013) ------------------------------------------------------------


def test_run_state_reads_every_ending_from_the_folder(tmp_path):
    from joda.lock import hold
    from joda.training_run import RunState, run_state

    def folder(name, record=None, lock=None):
        run_dir = tmp_path / name
        run_dir.mkdir()
        if record is not None:
            (run_dir / "joda_train.json").write_text(json.dumps(record))
        if lock is not None:
            (run_dir / "joda_train.lock").write_text(lock)
        return run_dir

    tested = {"metrics": {"overall": {"label": "all"}}}
    running = folder("running")
    with hold(running / "joda_train.lock", None, "busy"):
        assert run_state(running) is RunState.RUNNING
    assert run_state(folder("finished", tested)) is RunState.FINISHED
    assert run_state(folder("stopped", {"interrupted": True})) is RunState.STOPPED
    assert run_state(folder("stopped-test", {"stopped_during": "test"})) is RunState.STOPPED
    assert run_state(folder("stopped-export", {**tested, "stopped_during": "export"})) is RunState.FINISHED
    assert run_state(folder("untested", {"metrics": None})) is RunState.FAILED
    assert run_state(folder("odd-metrics", {"metrics": [1]})) is RunState.FAILED
    assert run_state(folder("nothing")) is RunState.FAILED
    assert run_state(folder("crashed", tested, lock="{}")) is RunState.CRASHED
