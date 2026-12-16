"""The Trainers: Ultralytics for YOLO and RT-DETR, rfdetr for RF-DETR (ADR 0031). Neither really runs here."""

import json
from pathlib import Path

import pytest
from helpers import DATA_YAML, a_run, training_set

from joda.errors import JodaError
from joda.evaluation import evaluate
from joda.trainers import trainer_for
from joda.trainers.rfdetr import RFDETR, RFDETR_VERSION, model_class, train_settings
from joda.trainers.ultralytics import SIDE, Ultralytics, train_args
from joda.training_run import FAMILIES, Family, run_settings
from joda.yolo_folder import check_yolo_folder

RF = FAMILIES["rf-detr"]


def test_each_family_has_its_own_trainer():
    assert isinstance(trainer_for(RF), RFDETR)
    assert isinstance(trainer_for(FAMILIES["yolo"]), Ultralytics)


# --- Ultralytics ------------------------------------------------------------------------------


def test_ultralytics_loads_each_familys_weights_with_its_own_class(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(Ultralytics, "_side",
                        lambda self, args, cwd, attach: asked.append(args) or {"version": "x", "predictions": {}})
    trainer = Ultralytics()

    for family in (f for f in FAMILIES.values() if f.trainer == "ultralytics"):
        trainer.predict(tmp_path / "best.pt", [tmp_path / "a.jpg"], ["cat"], family, 640, "0", tmp_path)
        trainer.export(tmp_path / "best.pt", family, 640)

    assert [a["model_class"] for a in asked] == ["YOLO", "YOLO", "RTDETR", "RTDETR"]


def test_ultralytics_runs_its_side_program_isolated_with_its_arguments_in_a_file(tmp_path, monkeypatch):
    commands = []

    def fake_run(command, cwd, attach):
        commands.append(command)
        arguments = json.loads(Path(command[-1]).read_text())
        Path(arguments["out"]).write_text(json.dumps({"version": "8.4.215", "onnx": "x.onnx", "args": arguments}))
        return 0

    monkeypatch.setattr("joda.trainers.sides.run_process", fake_run)

    result = Ultralytics().export(tmp_path / "best.pt", FAMILIES["yolo"], 640)

    assert commands[0][:5] == ["uvx", "--python", "3.12", "--from", "ultralytics@latest"]
    assert commands[0][-4:-1] == ["python", "-I", str(SIDE)] and SIDE.name == "ultralytics_side.py"
    assert result["args"]["action"] == "export" and result["args"]["imgsz"] == 640


def test_ultralytics_refuses_a_family_it_does_not_train(tmp_path):
    other = Family("rf-detr", "RF-DETR", "rf-detr-base")

    with pytest.raises(JodaError, match="Ultralytics does not train the RF-DETR family"):
        Ultralytics().export(tmp_path / "best.pt", other, 640)


def test_ultralytics_trains_in_its_side_program_with_the_settings_as_they_are(tmp_path):
    args = train_args("rtdetr-l.pt", tmp_path / "data.yaml", tmp_path / "runs" / "r1", "0",
                      FAMILIES["rt-detr"], FAMILIES["rt-detr"].settings)

    assert args["action"] == "train" and args["model_class"] == "RTDETR" and args["model"] == "rtdetr-l.pt"
    assert args["settings"]["batch"] == 0.85 and args["settings"]["cache"] == "ram"  # typed, not text
    assert args["settings"]["optimizer"] == "AdamW" and args["settings"]["warmup_bias_lr"] == 0.0
    assert args["project"] == str(tmp_path / "runs") and args["name"] == "r1" and args["device"] == "0"


# --- rfdetr -----------------------------------------------------------------------------------


def test_settings_become_rfdetrs_with_gradient_accumulation_for_16_images_per_step():
    settings = run_settings(RF, {"batch": 3}, model="rf-detr-medium.pth")

    assert train_settings(settings) == {
        "epochs": 100, "resolution": 576, "batch_size": 3, "grad_accum_steps": 6, "lr": 0.0001,
        "weight_decay": 0.0001, "warmup_epochs": 0.0, "early_stopping": True, "early_stopping_patience": 20,
        "checkpoint_interval": 101}
    assert "grad_accum_steps" not in train_settings({**settings, "batch": "auto"})  # rfdetr picks it


def test_model_class_follows_the_pretrained_name_or_the_run(tmp_path):
    assert model_class("rf-detr-nano.pth") == "RFDETRNano"
    assert model_class(str(a_run(tmp_path, "001-x", "rf-detr-large-2026.pth"))) == "RFDETRLarge"
    with pytest.raises(JodaError, match="cannot tell which RF-DETR size"):
        model_class(tmp_path / "unknown.pth")


def test_rfdetr_runs_pinned_and_isolated_through_uvx(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr("joda.trainers.sides.run_process", lambda command, cwd, attach: commands.append(command) or 0)
    folder = training_set(tmp_path / "set")

    RFDETR().train("rf-detr-medium.pth", folder / "data.yaml", tmp_path / "run", "0", RF,
                   run_settings(RF, model="rf-detr-medium.pth"))

    assert commands[0][:7] == ["uvx", "--python", "3.12", "--from", f"rfdetr[train,onnx]=={RFDETR_VERSION}",
                               "python", "-I"]
    assert commands[0][7].endswith("rfdetr_side.py")


@pytest.mark.parametrize("stopped", [False, True])
def test_the_files_to_resume_from_are_deleted_when_training_ends(tmp_path, monkeypatch, stopped):
    folder = training_set(tmp_path / "set")
    weights = tmp_path / "run" / "weights"

    def rfdetr_trains(command, cwd, attach):
        for name in ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "last.ckpt", "last_ema.pth",
                     "metrics.csv"):
            (weights / name).write_bytes(b"x")
        if stopped:
            raise KeyboardInterrupt
        return 0

    monkeypatch.setattr("joda.trainers.sides.run_process", rfdetr_trains)
    try:
        RFDETR().train("rf-detr-medium.pth", folder / "data.yaml", tmp_path / "run", "0", RF,
                       run_settings(RF, model="rf-detr-medium.pth"))
    except KeyboardInterrupt:
        assert stopped

    assert sorted(p.name for p in weights.iterdir()) == [
        "checkpoint_best_ema.pth", "checkpoint_best_total.pth", "metrics.csv"]


def test_rfdetr_training_needs_a_val_split(tmp_path):
    folder = training_set(tmp_path / "set", DATA_YAML.replace("val: images/val\n", ""), splits=("train", "test"))

    with pytest.raises(JodaError, match="needs a val Split"):
        RFDETR().train("rf-detr-medium.pth", folder / "data.yaml", tmp_path / "run", "0", RF,
                       run_settings(RF, model="rf-detr-medium.pth"))


def test_rfdetrs_predictions_are_scored_by_joda_without_its_background(tmp_path, monkeypatch):
    folder = training_set(tmp_path / "set")  # one test image with one dog Box at 0.5 0.5 0.2 0.2
    image = str(folder / "images" / "test" / "a.jpg")
    asked = []

    def side(self, args, cwd, attach):
        asked.append(args)
        return {"version": RFDETR_VERSION, "predictions": {image: [
            ["dog", 0.5, 0.5, 0.2, 0.2, 0.9], ["__background__", 0.1, 0.1, 0.1, 0.1, 0.95]]}}

    monkeypatch.setattr(RFDETR, "_side", side)
    weights = a_run(tmp_path / "runs", "001-rf-detr-medium", "rf-detr-medium.pth")

    result = evaluate(RFDETR(), weights, check_yolo_folder(folder), "test", RF, 576, "0", tmp_path,
                      run_dir=tmp_path, val_set=None)

    assert asked[0]["action"] == "predict" and asked[0]["images"] == [image]
    assert asked[0]["labels"] == ["cat", "dog"] and asked[0]["resolution"] == 576 and asked[0]["device"] == "cuda"
    assert result.version == RFDETR_VERSION
    assert [s.label for s in result.labels] == ["dog"]  # no cat Box in the Split
    assert result.overall.map50 == pytest.approx(1.0) and result.overall.precision == 1.0
