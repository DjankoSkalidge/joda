"""The RF-DETR family and its Trainer (ADR 0031). rfdetr itself never runs here."""

import json

import pytest
from test_train import FakeTrainer, run
from test_yolo_folder import DATA_YAML, training_set

from jdas.cli import main
from jdas.errors import JdasError
from jdas.train import evaluate
from jdas.trainers import trainer_for
from jdas.trainers.rfdetr import RFDETR, RFDETR_VERSION, model_class, train_settings
from jdas.trainers.ultralytics import Ultralytics
from jdas.training_run import FAMILIES, base_model, best_weights, resolve_model, run_settings
from jdas.yolo_folder import check_yolo_folder

RF = FAMILIES["rf-detr"]


class FakeRFDETR(FakeTrainer):
    """Writes the checkpoints rfdetr writes, the best total one only when training ends."""

    def train(self, model, data, run_dir, device, family, settings, attach):
        self.calls.append(("train", model, data, run_dir, device))
        self.settings = settings
        weights = run_dir / "weights"
        weights.mkdir(parents=True)
        (weights / "checkpoint_best_ema.pth").write_bytes(b"ema")
        if self.interrupt == "after":
            raise KeyboardInterrupt
        (weights / "checkpoint_best_total.pth").write_bytes(b"total")
        return self.exit_code


def a_run(runs, name, model, family="rf-detr", imgsz=576):
    """A finished run's folder with its record and weights, as an earlier run to continue from."""
    weights = runs / name / "weights"
    weights.mkdir(parents=True)
    (weights / "checkpoint_best_total.pth").write_bytes(b"total")
    (runs / name / "jdas_train.json").write_text(json.dumps(
        {"family": family, "model": model, "settings": {"imgsz": imgsz}}))
    return weights / "checkpoint_best_total.pth"


# --- the family -------------------------------------------------------------------------------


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


def test_model_names_get_pth():
    assert resolve_model("rf-detr-small", RF) == "rf-detr-small.pth"
    assert resolve_model("rf-detr-small.pth", RF) == "rf-detr-small.pth"


def test_a_runs_weights_lead_back_to_the_pretrained_model_through_a_chain_of_runs(tmp_path):
    first = a_run(tmp_path, "001-rf-detr-small", "rf-detr-small.pth")
    second = a_run(tmp_path, "002-checkpoint_best_total", str(first))

    assert base_model(str(second), RF) == "rf-detr-small"
    assert resolve_model(str(second), RF) == str(second)
    assert run_settings(RF, model=str(second))["imgsz"] == 512  # the base model's size


def test_weights_from_outside_a_run_are_refused(tmp_path):
    stray = tmp_path / "someones.pth"
    stray.write_bytes(b"?")
    other_family = a_run(tmp_path, "001-yolo26m", "yolo26m.pt", family="yolo")

    for weights in (stray, other_family):
        with pytest.raises(JdasError, match="size cannot be told"):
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


def test_each_family_has_its_own_trainer():
    assert isinstance(trainer_for(RF), RFDETR)
    assert isinstance(trainer_for(FAMILIES["yolo"]), Ultralytics)


# --- a run ------------------------------------------------------------------------------------


def test_an_rf_detr_run_trains_tests_and_exports_its_best_total_weights(tmp_path, weights_cache):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["rf-detr", str(folder), "-y"], trainer=FakeRFDETR())

    assert code == 0
    run_dir = tmp_path / "runs" / "001-rf-detr-medium"
    assert trainer.calls[0] == ("train", str(weights_cache / "rf-detr-medium.pth"), folder / "data.yaml", run_dir, "0")
    assert trainer.calls[1:] == [("predict", "checkpoint_best_total.pth", "test", "0", "rf-detr"),
                                 ("predict", "checkpoint_best_total.pth", "val", "0", "rf-detr"),
                                 ("export", "checkpoint_best_total.pth", "rf-detr")]
    assert trainer.sizes == [("predict", 576), ("predict", 576), ("export", 576)]
    record = json.loads((run_dir / "jdas_train.json").read_text())
    assert record["trainer"] == "rfdetr" and record["family"] == "rf-detr"
    assert record["trainer_version"] == "8.4.215"  # whatever the Trainer says
    assert record["settings"]["imgsz"] == 576 and record["settings"]["batch"] == "auto"


def test_a_stopped_rf_detr_run_tests_the_best_weights_so_far(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, questions = run(["rf-detr", str(folder)], FakeRFDETR(interrupt="after"), answers=[True, True])

    assert questions[0] == "Test the best model so far (checkpoint_best_ema.pth)? [Y/n] "
    assert trainer.calls[1][:2] == ("predict", "checkpoint_best_ema.pth")


def test_on_the_cpu_batch_auto_becomes_4(tmp_path, capsys):
    _, trainer, _ = run(["rf-detr", str(training_set(tmp_path / "set")), "-y"], trainer=FakeRFDETR(gpu=False))

    assert trainer.settings["batch"] == 4
    assert "batch auto needs a GPU" in capsys.readouterr().err


def test_rf_detr_has_flags_for_its_settings_only(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["rf-detr", str(folder), "--batch", "auto", "--epochs", "5", "-y"], trainer=FakeRFDETR())
    assert trainer.settings["batch"] == "auto" and trainer.settings["epochs"] == 5

    with pytest.raises(SystemExit):
        main(["train", "rf-detr", str(folder), "--optimizer", "AdamW", "-y"], trainer=FakeRFDETR())
    assert "unrecognized arguments: --optimizer" in capsys.readouterr().err


def test_continuing_from_an_earlier_run_trains_from_its_weights(tmp_path):
    earlier = a_run(tmp_path / "runs", "001-rf-detr-small", "rf-detr-small.pth")
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["rf-detr", str(folder), "--model", str(earlier), "-y"], trainer=FakeRFDETR())

    assert trainer.calls[0][1] == str(earlier)
    assert trainer.settings["imgsz"] == 512


# --- the Trainer ------------------------------------------------------------------------------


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
    with pytest.raises(JdasError, match="cannot tell which RF-DETR size"):
        model_class(tmp_path / "unknown.pth")


def test_rfdetr_runs_pinned_and_isolated_through_uvx(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr("jdas.trainers.sides.run_process", lambda command, cwd, attach: commands.append(command) or 0)
    folder = training_set(tmp_path / "set")

    RFDETR().train("rf-detr-medium.pth", folder / "data.yaml", tmp_path / "run", "0", RF,
                   run_settings(RF, model="rf-detr-medium.pth"))

    assert commands[0][:6] == ["uvx", "--from", f"rfdetr[train,onnx]=={RFDETR_VERSION}", "python", "-I",
                               str(commands[0][5])]
    assert commands[0][5].endswith("rfdetr_side.py")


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

    monkeypatch.setattr("jdas.trainers.sides.run_process", rfdetr_trains)
    try:
        RFDETR().train("rf-detr-medium.pth", folder / "data.yaml", tmp_path / "run", "0", RF,
                       run_settings(RF, model="rf-detr-medium.pth"))
    except KeyboardInterrupt:
        assert stopped

    assert sorted(p.name for p in weights.iterdir()) == [
        "checkpoint_best_ema.pth", "checkpoint_best_total.pth", "metrics.csv"]


def test_training_needs_a_val_split(tmp_path):
    folder = training_set(tmp_path / "set", DATA_YAML.replace("val: images/val\n", ""), splits=("train", "test"))

    with pytest.raises(JdasError, match="needs a val Split"):
        RFDETR().train("rf-detr-medium.pth", folder / "data.yaml", tmp_path / "run", "0", RF,
                       run_settings(RF, model="rf-detr-medium.pth"))


def test_rfdetrs_predictions_are_scored_by_jdas_without_its_background(tmp_path, monkeypatch):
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
