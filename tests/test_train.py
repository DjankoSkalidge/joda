"""joda train: a Training run from start to end, with Trainers that only stand in for the real ones."""

import json

import pytest
from helpers import DATA_YAML, FakeRFDETR, FakeTrainer, a_pool, a_run, actions, run, training_set

from joda.box import Box
from joda.cli import main
from joda.detector import Prediction
from joda.errors import JodaError
from joda.pool import Pool
from joda.trainers.base import Predicted, StopWithoutTesting, pretrained_weights, weights_cache
from joda.training_run import sha256_of
from joda.training_run import FAMILIES, SETTINGS


# --- a full Training run -----------------------------------------------------------------


def test_train_tests_on_the_test_split_and_exports_with_yes(tmp_path, capsys, weights_cache):
    folder = training_set(tmp_path / "training_set_1")

    code, trainer, questions = run(["yolo", str(folder), "-y"])

    assert code == 0
    assert questions == []
    run_dir = tmp_path / "runs" / "001-yolo26m"
    assert trainer.calls[0] == ("train", str(weights_cache / "yolo26m.pt"), folder / "data.yaml", run_dir, "0")
    assert trainer.calls[1] == ("predict", "best.pt", "test", "0", "yolo")
    assert trainer.calls[2] == ("predict", "best.pt", "val", "0", "yolo")  # for each Label's own threshold
    assert trainer.calls[3] == ("export", "best.pt", "yolo")
    err = capsys.readouterr().err
    assert "best.pt on the test Split:" in err
    assert "dog" in err and "1.000" in err


def test_the_record_traces_the_model_back_to_its_training_set(tmp_path):
    folder = training_set(tmp_path / "training_set_1")
    (folder / "joda_structure.json").write_text(json.dumps({"seed": 42, "test_fingerprint": "0123456789abcdef"}))

    run(["yolo", str(folder), "-y"])

    record = json.loads((tmp_path / "runs" / "001-yolo26m" / "joda_train.json").read_text())
    assert record["family"] == "yolo"
    assert record["trainer"] == "ultralytics"
    assert record["model"] == "yolo26m.pt"
    assert record["training_set"] == str(folder.resolve())
    assert record["structure_seed"] == 42
    assert record["labels"] == ["cat", "dog"]  # from data.yaml, by class ID
    assert record["test_fingerprint"] == "0123456789abcdef"
    assert record["settings"] == {**SETTINGS, "device": "0"}
    assert record["trainer_version"] == "8.4.215"
    assert record["metrics"]["split"] == "test" and record["metrics"]["scorer"] == "joda"
    assert record["metrics"]["overall"]["map50"] == 1.0
    assert record["metrics"]["overall"]["images"] == 1
    assert record["onnx"].endswith("best.onnx")
    assert record["command"].startswith("joda train yolo ")


def test_without_a_test_split_best_pt_is_scored_on_val_with_a_warning(tmp_path, capsys):
    folder = training_set(tmp_path / "set", DATA_YAML.replace("test: images/test\n", ""),
                          splits=("train", "val"))

    _, trainer, _ = run(["yolo", str(folder), "-y"])

    assert trainer.calls[1][2] == "val"
    assert "val picked the best epoch" in capsys.readouterr().err


def test_the_export_question_is_asked_and_no_means_no(tmp_path):
    folder = training_set(tmp_path / "set")

    code, trainer, questions = run(["yolo", str(folder)], answers=[False])

    assert code == 0
    assert questions == ["Export best.pt to ONNX? [Y/n] "]
    assert "export" not in actions(trainer)


def test_without_a_terminal_nothing_is_exported_and_it_says_how(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["yolo", str(folder)], answers=[None])

    assert "export" not in actions(trainer)
    assert "pass -y" in capsys.readouterr().err


# --- choices ------------------------------------------------------------------------------


def test_runs_name_and_model_can_be_chosen(tmp_path, weights_cache):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(
        ["yolo", str(folder), str(tmp_path / "elsewhere"), "--model", "yolo26s", "--name", "small"],
        answers=[False],
    )

    assert trainer.calls[0][1] == str(weights_cache / "yolo26s.pt")
    assert trainer.calls[0][3] == tmp_path / "elsewhere" / "small"
    assert (tmp_path / "elsewhere" / "small" / "joda_train.json").is_file()


def test_rt_detr_uses_its_own_default_model_and_loader(tmp_path, weights_cache):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["rt-detr", str(folder), "-y"])

    assert trainer.calls[0][1] == str(weights_cache / "rtdetr-l.pt")
    assert trainer.calls[0][3].name == "001-rtdetr-l"
    assert trainer.calls[1][4] == "rt-detr" and trainer.calls[3][2] == "rt-detr"


def test_the_test_records_f1_and_the_confidence_threshold_where_it_is_best(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    run(["yolo", str(folder), "-y"])

    metrics = json.loads((tmp_path / "runs" / "001-yolo26m" / "joda_train.json").read_text())["metrics"]
    assert metrics["confidence"] == 0.18
    assert metrics["overall"]["f1"] == 1.0 and metrics["labels"][0]["f1"] == 1.0
    err = capsys.readouterr().err
    assert "F1" in err and "1.000" in err
    assert "Confidence threshold 0.18, where F1 is best" in err


def test_the_scores_are_jodas_own_from_the_predictions_and_the_label_files(tmp_path):
    folder = training_set(tmp_path / "set")  # one dog Box per Split

    class HalfRight(FakeTrainer):
        def predict(self, weights, images, labels, family, imgsz, device, cwd, attach):
            image = str(images[0])  # the dog found at 0.6, and a wrong one above it at 0.8
            return Predicted("8.4.215", {image: [Prediction(Box("dog", 0.5, 0.5, 0.2, 0.2), 0.6),
                                                 Prediction(Box("dog", 0.1, 0.1, 0.1, 0.1), 0.8)]})

    run(["yolo", str(folder), "-y"], trainer=HalfRight())

    metrics = json.loads((tmp_path / "runs" / "001-yolo26m" / "joda_train.json").read_text())["metrics"]
    assert metrics["overall"]["map50"] == pytest.approx(0.5)
    assert metrics["confidence"] == 0.05  # both kept: P 0.5, R 1, the best F1 (0.667) there is
    assert metrics["overall"]["precision"] == 0.5 and metrics["overall"]["f1"] == pytest.approx(2 / 3)


def test_rt_detr_trains_with_adamw_at_a_low_learning_rate_and_records_it(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["rt-detr", str(folder), "-y"])

    assert trainer.settings == {**SETTINGS, "optimizer": "AdamW", "lr0": 0.0001, "warmup_bias_lr": 0.0}
    record = json.loads((tmp_path / "runs" / "001-rtdetr-l" / "joda_train.json").read_text())
    assert record["settings"] == {**SETTINGS, "optimizer": "AdamW", "lr0": 0.0001, "warmup_bias_lr": 0.0,
                                 "device": "0"}


def test_yolo_trains_with_only_the_shared_settings(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["yolo", str(folder), "-y"])

    assert trainer.settings == SETTINGS


def test_a_run_can_change_epochs_patience_imgsz_and_batch_and_is_tested_and_exported_at_its_size(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["rt-detr", str(folder), "--epochs", "200", "--patience", "50", "--imgsz", "960",
                         "--batch", "8", "-y"])

    changed = {"epochs": 200, "patience": 50, "imgsz": 960, "batch": 8}
    assert trainer.settings == {**FAMILIES["rt-detr"].settings, **changed}
    record = json.loads((tmp_path / "runs" / "001-rtdetr-l" / "joda_train.json").read_text())
    assert record["settings"] == {**FAMILIES["rt-detr"].settings, **changed, "device": "0"}
    assert trainer.sizes == [("predict", 960), ("predict", 960), ("export", 960)]


def test_without_options_a_run_is_tested_and_exported_at_the_default_size(tmp_path):
    _, trainer, _ = run(["yolo", str(training_set(tmp_path / "set")), "-y"])

    assert trainer.sizes == [("predict", SETTINGS["imgsz"])] * 2 + [("export", SETTINGS["imgsz"])]


@pytest.mark.parametrize("option", [
    ["--imgsz", "650"], ["--imgsz", "0"], ["--batch", "1.5"], ["--batch", "0"], ["--epochs", "0"],
    ["--patience", "2.5"], ["--epochs", "many"], ["--lr0", "0"], ["--lr0", "2"], ["--lrf", "0"],
    ["--weight-decay", "-0.1"], ["--weight-decay", "0.5"], ["--optimizer", "adamw"],
    ["--warmup-epochs", "-1"], ["--warmup-epochs", "51"],
])
def test_a_training_setting_it_cannot_train_with_is_refused_before_anything_starts(tmp_path, capsys, option):
    folder = training_set(tmp_path / "set")

    with pytest.raises(SystemExit):
        run(["yolo", str(folder), *option, "-y"])

    assert f"argument {option[0]}" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_a_run_can_change_the_optimizer_and_its_learning_rates(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["yolo", str(folder), "--optimizer", "SGD", "--lr0", "0.005", "--lrf", "0.05",
                         "--weight-decay", "0.001", "--warmup-epochs", "5", "-y"])

    changed = {"optimizer": "SGD", "lr0": 0.005, "lrf": 0.05, "weight_decay": 0.001, "warmup_epochs": 5.0}
    assert trainer.settings == {**SETTINGS, **changed}


def test_lr0_with_optimizer_auto_is_refused_before_anything_starts(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    code, _, _ = run(["yolo", str(folder), "--lr0", "0.001", "-y"])

    assert code == 1 and "lr0 needs an optimizer other than auto" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_an_existing_run_folder_is_refused_before_training(tmp_path, capsys):
    folder = training_set(tmp_path / "set")
    (tmp_path / "runs" / "first").mkdir(parents=True)

    code, trainer, _ = run(["yolo", str(folder), "--name", "first", "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "already exists" in capsys.readouterr().err


def test_a_folder_that_is_neither_a_pool_nor_a_training_set_is_refused_before_training(tmp_path, capsys):
    code, trainer, _ = run(["yolo", str(tmp_path), "-y"])

    assert code == 1
    assert trainer.calls == []
    err = capsys.readouterr().err
    assert "neither a Pool" in err and "joda annotate" in err and "no data.yaml" in err


def test_an_invalid_training_set_is_refused_before_training(tmp_path, capsys):
    (tmp_path / "data.yaml").write_text("names:\n  0: cat\n")

    code, trainer, _ = run(["yolo", str(tmp_path), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "train" in capsys.readouterr().err


def test_without_a_gpu_it_warns_and_trains_on_the_cpu(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["yolo", str(folder), "-y"], trainer=FakeTrainer(gpu=False))

    assert trainer.calls[0][4] == "cpu"
    assert "no NVIDIA GPU found" in capsys.readouterr().err


# --- stopping and failing ----------------------------------------------------------------------


def test_ctrl_c_after_an_epoch_offers_to_test_and_export_the_best_so_far(tmp_path):
    folder = training_set(tmp_path / "set")

    code, trainer, questions = run(["yolo", str(folder)], FakeTrainer(interrupt="after"), answers=[True, True])

    assert code == 130
    assert questions == ["Test the best model so far (best.pt)? [Y/n] ", "Export best.pt to ONNX? [Y/n] "]
    assert actions(trainer) == ["train", "predict", "predict", "export"]
    record = json.loads((tmp_path / "runs" / "001-yolo26m" / "joda_train.json").read_text())
    assert record["interrupted"] is True


def test_ctrl_c_and_no_test_leaves_the_weights_and_record(tmp_path):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder)], FakeTrainer(interrupt="after"), answers=[False])

    assert code == 130
    assert actions(trainer) == ["train"]
    assert (tmp_path / "runs" / "001-yolo26m" / "joda_train.json").is_file()


def test_ctrl_c_without_a_terminal_says_why_nothing_was_tested(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["yolo", str(folder)], FakeTrainer(interrupt="after"), answers=[None])

    assert actions(trainer) == ["train"]
    assert "Not tested: no terminal to ask" in capsys.readouterr().err


# --- training on a Pool -------------------------------------------------------------------


def test_a_pool_gets_its_own_hard_linked_training_set_inside_the_run(tmp_path):
    pool = a_pool(tmp_path)
    before = (pool / "joda_metadata.json").read_text()

    code, trainer, _ = run(["yolo", str(pool), "--seed", "1", "-y"])

    assert code == 0
    run_dir = tmp_path / "runs" / "001-yolo26m"
    training_set_dir = run_dir / "training_set"
    assert trainer.calls[0][2] == training_set_dir / "data.yaml"
    test_images = sorted(p.name for p in (training_set_dir / "images" / "test").iterdir())
    assert test_images == sorted(Pool.open(pool).reserved())
    linked = training_set_dir / "images" / "test" / "p009.jpg"
    assert linked.stat().st_ino == (pool / "p009.jpg").stat().st_ino
    assert (pool / "joda_metadata.json").read_text() == before  # train only reads the Pool
    record = json.loads((run_dir / "joda_train.json").read_text())
    assert record["pool"] == str(pool.resolve())
    assert record["training_set"] == str(training_set_dir)
    assert record["structure_seed"] == 1
    assert len(record["test_fingerprint"]) == 16


def test_a_run_records_the_reserve_draw_of_its_training_set(tmp_path):
    pool = a_pool(tmp_path)
    run(["yolo", str(pool), "-y"])
    opened = Pool.open(pool)
    opened.reshuffle(opened.plan_reshuffle(), "2026-11-27T10:00:00")
    run(["yolo", str(pool), "-y"])
    run(["yolo", str(training_set(tmp_path / "set")), "-y"])  # made elsewhere: it does not say

    draws = [record_of(tmp_path, r)["reserve_draw"] for r in ("001-yolo26m", "002-yolo26m", "003-yolo26m")]
    assert draws == [1, 2, None]


def test_the_pool_options_shape_train_and_val_and_are_recorded(tmp_path):
    pool = a_pool(tmp_path)

    run(["yolo", str(pool), "--val", "0.1", "--backgrounds", "0", "--count", "50", "-y"])

    structured = json.loads((tmp_path / "runs" / "001-yolo26m" / "training_set" / "joda_structure.json").read_text())
    assert structured["options"] == {
        "val": 0.1, "backgrounds": 0.0, "count": 50, "reserve_fraction": 0.1,
        "reserve_background_ratio": "proportional", "format": "yolo",
    }
    assert structured["counts"] == {"train": 45, "val": 5, "test": 10}


def test_the_split_summary_and_label_gaps_are_shown_before_training(tmp_path, capsys):
    run(["yolo", str(a_pool(tmp_path)), "--backgrounds", "0", "--seed", "1", "-y"])

    err = capsys.readouterr().err
    rows = {line.split()[0]: line.split() for line in err.splitlines() if line.split()}
    assert rows["Split"][:3] == ["Split", "Images", "Backgrounds"]
    assert rows["train"][1:4] == ["65", "0", "(0%)"]
    assert rows["val"][1:4] == ["16", "0", "(0%)"]
    assert rows["test"][1:4] == ["10", "1", "(10%)"]  # the reserve is never trimmed
    assert "val: no dog" in err
    assert err.index("Split") < err.index("Training yolo26m.pt")


def test_runs_are_numbered_on_from_the_highest_numbered_run(tmp_path):
    folder = training_set(tmp_path / "set")
    for name in ["001-yolo26m", "007-rtdetr-l", "notes", "12-old"]:
        (tmp_path / "runs" / name).mkdir(parents=True)

    _, trainer, _ = run(["yolo", str(folder), "-y"])

    assert trainer.calls[0][3].name == "013-yolo26m"


@pytest.mark.parametrize("option", [["--val", "0.3"], ["--backgrounds", "0.2"], ["--count", "5"], ["--seed", "3"],
                                    ["--only-labels", "cat"], ["--without-folders", "by-hand"]])
def test_pool_options_are_refused_for_a_training_set(tmp_path, capsys, option):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), *option, "-y"])

    assert code == 1
    assert trainer.calls == []
    assert f"{option[0]} only apply when FOLDER is a Pool" in capsys.readouterr().err


def test_a_folder_that_is_both_a_pool_and_a_training_set_is_refused(tmp_path, capsys):
    pool = a_pool(tmp_path)
    (pool / "data.yaml").write_text(DATA_YAML)

    code, trainer, _ = run(["yolo", str(pool), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "both joda_metadata.json and data.yaml" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, message",
    [(["--backgrounds", "0.5"], "Background images"), (["--val", "1.5"], "--val")],
)
def test_a_pool_that_cannot_be_divided_is_refused_before_a_run_folder_is_made(tmp_path, capsys, argv, message):
    code, trainer, _ = run(["yolo", str(a_pool(tmp_path)), *argv, "-y"])

    assert code == 1
    assert trainer.calls == []
    assert message in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_a_pool_with_undecided_images_is_refused_with_a_pointer_to_annotate(tmp_path, capsys):
    pool = a_pool(tmp_path)
    annotations = {n: Pool.open(pool).annotation(n) for n in Pool.open(pool).images()}
    Pool.create(pool, ["cat", "dog"], annotations)  # nothing decided yet

    code, trainer, _ = run(["yolo", str(pool), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "joda annotate" in capsys.readouterr().err


def test_a_project_folder_trains_on_its_pool_into_its_runs(tmp_path):
    project = tmp_path / "cats"
    project.mkdir()
    pool = a_pool(project)  # made in project/pool
    (project / "joda_project.json").write_text('{"version": 1, "created": "2026-11-21T10:00:00"}')
    (project / "runs").mkdir()

    code, trainer, _ = run(["yolo", str(project), "-y"])

    assert code == 0
    assert trainer.calls[0][3] == project / "runs" / "001-yolo26m"
    record = json.loads((project / "runs" / "001-yolo26m" / "joda_train.json").read_text())
    assert record["pool"] == str(pool.resolve())


def test_a_note_says_why_the_run_was_made(tmp_path):
    folder = training_set(tmp_path / "set")

    run(["yolo", str(folder), "--note", "fixed loose Boxes", "-y"])
    run(["yolo", str(folder), "-y"])

    first = json.loads((tmp_path / "runs" / "001-yolo26m" / "joda_train.json").read_text())
    second = json.loads((tmp_path / "runs" / "002-yolo26m" / "joda_train.json").read_text())
    assert first["note"] == "fixed loose Boxes"
    assert second["note"] is None


# --- the running state (ADR 0013) ------------------------------------------------------------


def test_a_run_holds_its_lock_while_it_trains_and_lets_go_after(tmp_path):
    from joda.lock import holder_of

    folder = training_set(tmp_path / "set")
    trainer = FakeTrainer()
    seen = []
    trainer.during = lambda run_dir: seen.append(holder_of(run_dir / "joda_train.lock"))

    code, _, _ = run(["yolo", str(folder), "-y"], trainer)

    assert code == 0
    assert seen[0].command == f"joda train yolo {folder} -y"
    run_dir = tmp_path / "runs" / "001-yolo26m"
    assert not (run_dir / "joda_train.lock").exists()
    # every step's processes keep the lock open, so it lasts until they have ended
    assert len(trainer.attached) == 4 and all(len(a.pass_fds) == 1 for a in trainer.attached)


def test_a_second_run_in_the_same_runs_folder_is_refused_while_one_is_running(tmp_path, capsys):
    from joda.lock import hold

    folder = training_set(tmp_path / "set")
    running = tmp_path / "runs" / "001-yolo26m"
    running.mkdir(parents=True)

    with hold(running / "joda_train.lock", "joda train yolo set", "busy"):
        code, trainer, _ = run(["yolo", str(folder), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "another Training run is training or being tested in" in capsys.readouterr().err
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["001-yolo26m"]


def test_two_runs_starting_at_once_leave_no_empty_folder_behind(tmp_path, monkeypatch, capsys):
    from joda import train
    from joda.lock import Holder

    folder = training_set(tmp_path / "set")
    answers = iter([None, Holder(1, "2026-11-21T14:00:00", "joda train yolo set")])
    monkeypatch.setattr(train, "running_in", lambda runs, but=None: next(answers))

    code, trainer, _ = run(["yolo", str(folder), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert list((tmp_path / "runs").iterdir()) == []


def test_a_lock_left_behind_by_a_crashed_run_blocks_nothing(tmp_path):
    folder = training_set(tmp_path / "set")
    crashed = tmp_path / "runs" / "001-yolo26m"
    crashed.mkdir(parents=True)
    (crashed / "joda_train.lock").write_text('{"pid": 1}\n')

    code, _, _ = run(["yolo", str(folder), "-y"])

    assert code == 0
    assert (tmp_path / "runs" / "002-yolo26m" / "joda_train.json").is_file()


def test_sigterm_stops_and_skips_testing_and_exporting_even_with_yes(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    code, trainer, questions = run(["yolo", str(folder), "-y"], FakeTrainer(interrupt="term"))

    assert code == 130
    assert questions == []
    assert actions(trainer) == ["train"]
    run_dir = tmp_path / "runs" / "001-yolo26m"
    record = json.loads((run_dir / "joda_train.json").read_text())
    assert record["interrupted"] is True and record["metrics"] is None
    assert (run_dir / "weights" / "best.pt").is_file()
    assert "not tested or exported, as asked" in capsys.readouterr().err


def test_without_a_terminal_the_run_logs_its_output_and_its_error(tmp_path):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), "-y"], FakeTrainer(exit_code=1))

    assert code == 1
    log = tmp_path / "runs" / "001-yolo26m" / "joda_train.log"
    text = log.read_text()
    assert text.startswith(f"$ joda train yolo {folder} -y\n")
    assert "Training yolo26m.pt on" in text
    assert text.splitlines()[-1].startswith("joda: error: training failed (exit code 1)")
    assert trainer.attached[0].output.name == str(log)


def test_in_a_terminal_there_is_no_log(tmp_path):
    from joda.run_request import RunRequest
    from joda.train import run_training

    folder = training_set(tmp_path / "set")

    outcome = run_training(RunRequest("yolo"), folder, None, None, True, lambda q: None,
                           lambda family: FakeTrainer(), "joda train yolo set -y", say=lambda m: None, log=False)

    assert not (outcome.run_dir / "joda_train.log").exists()


def test_sigterm_passes_ctrl_c_on_to_the_trainer_and_waits_for_it(tmp_path):
    import os
    import signal
    import sys
    import threading
    import time

    from joda.trainers.base import run_process

    ready, stopped = tmp_path / "ready", tmp_path / "stopped"
    child = (
        "import pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).touch()\n"
        "try:\n    time.sleep(30)\n"
        "except KeyboardInterrupt:\n    time.sleep(0.2); pathlib.Path(sys.argv[2]).touch(); sys.exit(130)\n"
    )

    def terminate_once_ready():
        while not ready.exists():
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=terminate_once_ready, daemon=True).start()
    with pytest.raises(StopWithoutTesting):
        run_process([sys.executable, "-c", child, str(ready), str(stopped)], cwd=tmp_path)

    assert stopped.exists()  # it got Ctrl+C, and was waited for until it had finished
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


# --- SIGTERM at every step (ADR 0013) --------------------------------------------------------


class SignalledTrainer(FakeTrainer):
    """Gets SIGTERM, or Ctrl+C, at a chosen step, from outside any trainer process."""

    def __init__(self, at, raise_=None):
        super().__init__()
        self.at, self.raise_ = at, raise_

    def _maybe(self, step):
        if step == self.at:
            if self.raise_:
                raise self.raise_
            import os
            import signal
            os.kill(os.getpid(), signal.SIGTERM)  # handled: only noted, as between steps

    def has_gpu(self):
        self._maybe("start")
        return True

    def predict(self, *args, **kwargs):
        self._maybe("predict")
        return super().predict(*args, **kwargs)


def record_of(tmp_path, run="001-yolo26m"):
    return json.loads((tmp_path / "runs" / run / "joda_train.json").read_text())


def test_sigterm_before_training_stops_cleanly_without_a_model(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), "-y"], SignalledTrainer("start"))

    assert code == 1
    assert actions(trainer) == []
    assert "stopped before training started" in capsys.readouterr().err
    assert not (tmp_path / "runs" / "001-yolo26m" / "joda_train.lock").exists()


@pytest.mark.parametrize("stop", [StopWithoutTesting, KeyboardInterrupt], ids=["sigterm", "ctrl-c"])
def test_a_stop_while_testing_is_recorded_as_stopped_during_the_test_without_a_traceback(tmp_path, capsys, stop):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), "-y"], SignalledTrainer("predict", stop()))

    assert code == 130
    assert actions(trainer) == ["train"]
    assert record_of(tmp_path)["stopped_during"] == "test"
    assert record_of(tmp_path)["metrics"] is None
    assert "Traceback" not in capsys.readouterr().err


def test_sigterm_between_test_and_export_keeps_the_scores_and_skips_the_export(tmp_path):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), "-y"], SignalledTrainer("predict"))

    assert code == 130
    assert "export" not in actions(trainer)
    record = record_of(tmp_path)
    assert record["stopped_during"] == "export"
    assert record["metrics"]["overall"]["map50"] == 1.0


# --- the record from the start (ADR 0013) -------------------------------------------------------


def test_the_record_is_written_before_training_and_ended_after(tmp_path):
    folder = training_set(tmp_path / "set")
    trainer = FakeTrainer()
    seen = []
    trainer.during = lambda run_dir: seen.append(json.loads((run_dir / "joda_train.json").read_text()))

    code, _, _ = run(["yolo", str(folder), "-y", "--note", "night photos"], trainer)

    assert code == 0
    while_training = seen[0]
    assert while_training["note"] == "night photos"
    assert while_training["model"] == "yolo26m.pt"
    assert while_training["settings"]["epochs"] == SETTINGS["epochs"]
    assert while_training["date"] and while_training["ended"] is None
    assert while_training["metrics"] is None and while_training["error"] is None
    record = record_of(tmp_path)
    assert record["ended"] >= record["date"]
    assert record["error"] is None and record["metrics"]


@pytest.mark.parametrize("fails, message", [
    ({"exit_code": 1}, "training failed (exit code 1)"),
    ({"interrupt": "before"}, "training was stopped before the first epoch finished"),
], ids=["failed", "stopped-before-an-epoch"])
def test_a_failed_run_is_an_error_and_records_why_and_when(tmp_path, capsys, fails, message):
    from joda.training_run import RunState, run_state

    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), "-y"], FakeTrainer(**fails))

    assert code == 1
    assert actions(trainer) == ["train"]  # neither tested nor exported
    assert message in capsys.readouterr().err
    record = record_of(tmp_path)
    assert record["error"].startswith(message)
    assert record["ended"]
    assert run_state(tmp_path / "runs" / "001-yolo26m") is RunState.FAILED


def test_only_labels_trains_on_those_labels_and_records_them(tmp_path, capsys):
    pool = a_pool(tmp_path)

    code, _, _ = run(["yolo", str(pool), "--only-labels", "cat", "-y"])

    assert code == 0
    run_dir = tmp_path / "runs" / "001-yolo26m"
    assert json.loads((run_dir / "joda_train.json").read_text())["labels"] == ["cat"]
    structured = json.loads((run_dir / "training_set" / "joda_structure.json").read_text())
    assert structured["options"]["only_labels"] == ["cat"]
    assert (run_dir / "training_set" / "data.yaml").read_text().endswith('names:\n  0: "cat"\n')

    run(["yolo", str(pool), "--only-labels", "dog,cat", "-y"])  # the whole Label set, in another order

    structured = json.loads((tmp_path / "runs" / "002-yolo26m" / "training_set" / "joda_structure.json").read_text())
    assert "only_labels" not in structured["options"]


def test_only_labels_refuses_a_label_outside_the_label_set(tmp_path, capsys):
    code, trainer, _ = run(["yolo", str(a_pool(tmp_path)), "--only-labels", "cat,wolf", "-y"])

    assert code == 1 and trainer.calls == []
    assert "wolf not in the Label set" in capsys.readouterr().err


def test_without_folders_leaves_out_a_source_folder_and_records_it(tmp_path):
    pool = a_pool(tmp_path)
    media = tmp_path / "media"
    (pool / "manifest.txt").write_text("# joda-pool-manifest run 2026-11-25\n" + "".join(
        f"p{i:03d}.jpg\t{media / ('a' if i < 50 else 'b')}/IMG_{i}.jpg\n" for i in range(90)))

    code, _, _ = run(["yolo", str(pool), "--without-folders", f"{media}/a/,by-hand", "-y"])

    assert code == 0
    run_dir = tmp_path / "runs" / "001-yolo26m"
    record = json.loads((run_dir / "joda_train.json").read_text())
    assert record["without_folders"] == [str(media / "a"), "by-hand"]
    trained = {p.name for split in ("train", "val") for p in (run_dir / "training_set" / "images" / split).iterdir()}
    assert trained and all(name >= "p050" for name in trained)
    assert len(list((run_dir / "training_set" / "images" / "test").iterdir())) == 10  # the whole Test reserve


# --- the Weights cache (ADR 0018) ---------------------------------------------------------------


def test_a_model_name_is_downloaded_into_the_weights_cache_once_for_every_project(tmp_path, weights_cache):
    first, second = training_set(tmp_path / "a" / "set"), training_set(tmp_path / "b" / "set")
    trainer = FakeTrainer()

    run(["yolo", str(first), "-y"], trainer)
    run(["yolo", str(second), "-y"], trainer)

    assert trainer.downloads == ["yolo26m.pt"]  # the second Project reuses it
    assert [c[1] for c in trainer.calls if c[0] == "train"] == [str(weights_cache / "yolo26m.pt")] * 2
    assert sorted(p.name for p in weights_cache.iterdir()) == ["yolo26m.pt"]  # no download folder left
    assert not any((tmp_path / d / "runs" / "yolo26m.pt").exists() for d in "ab")


def test_the_record_says_which_pretrained_weights_a_run_started_from(tmp_path, weights_cache):
    folder = training_set(tmp_path / "set")

    run(["yolo", str(folder), "-y"])

    record = record_of(tmp_path)
    assert record["model"] == "yolo26m.pt"
    assert record["pretrained"] == str(weights_cache / "yolo26m.pt")
    assert record["pretrained_sha256"] == sha256_of(weights_cache / "yolo26m.pt")


def test_a_model_file_is_used_where_it_is_and_never_downloaded(tmp_path, weights_cache):
    folder = training_set(tmp_path / "set")
    weights = tmp_path / "mine.pt"
    weights.write_bytes(b"my weights")

    _, trainer, _ = run(["yolo", str(folder), "--model", str(weights), "-y"])

    assert trainer.downloads == []
    assert trainer.calls[0][1] == str(weights)
    record = json.loads((tmp_path / "runs" / "001-mine" / "joda_train.json").read_text())
    assert record["pretrained"] == str(weights) and record["pretrained_sha256"] == sha256_of(weights)
    assert not weights_cache.exists()


class FailingDownload(FakeTrainer):
    def download(self, name, folder, attach):
        (folder / "partial").write_bytes(b"half")  # whatever it leaves behind must go
        raise JodaError("Ultralytics failed (exit code 1); see its output above")


def test_a_failed_download_fails_the_run_and_leaves_the_cache_clean(tmp_path, weights_cache, capsys):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), "--model", "yolo99x", "-y"], FailingDownload())

    assert code == 1
    assert "could not download yolo99x.pt" in capsys.readouterr().err
    assert not any(c[0] == "train" for c in trainer.calls)
    assert list(weights_cache.iterdir()) == []
    record = json.loads((tmp_path / "runs" / "001-yolo99x" / "joda_train.json").read_text())
    assert "could not download" in record["error"]


def test_weights_ultralytics_finds_elsewhere_are_copied_into_the_cache(tmp_path, weights_cache):
    elsewhere = tmp_path / "ultralytics_weights_dir" / "yolo26n.pt"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"theirs")

    class FoundElsewhere(FakeTrainer):
        def download(self, name, folder, attach):
            return elsewhere

    got = pretrained_weights("yolo26n.pt", FoundElsewhere(), say=lambda m: None)

    assert got == weights_cache / "yolo26n.pt" and got.read_bytes() == b"theirs"
    assert elsewhere.is_file()  # theirs is left alone


def test_the_weights_cache_follows_joda_cache_then_xdg_cache_home(tmp_path, monkeypatch):
    monkeypatch.setenv("JODA_CACHE", str(tmp_path / "j"))
    assert weights_cache() == tmp_path / "j" / "weights"
    monkeypatch.delenv("JODA_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "x"))
    assert weights_cache() == tmp_path / "x" / "joda" / "weights"
    monkeypatch.setenv("XDG_CACHE_HOME", "relative")  # not absolute: ignored, as the XDG spec says
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert weights_cache() == tmp_path / "home" / ".cache" / "joda" / "weights"


# --- val Predictions and a threshold per Label (ADR 0033) ---------------------------------


def val_predictions_of(tmp_path, run="001-yolo26m"):
    return json.loads((tmp_path / "runs" / run / "predictions" / "val.json").read_text())


def test_a_run_keeps_its_val_predictions_and_records_each_labels_own_threshold(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    run(["yolo", str(folder), "-y"], FakeTrainer(confidence=0.31))

    kept = val_predictions_of(tmp_path)
    assert kept["split"] == "val" and kept["imgsz"] == SETTINGS["imgsz"] and kept["min_confidence"] == 0.01
    assert kept["labels"] == ["cat", "dog"]
    assert kept["weights_sha256"] == sha256_of(tmp_path / "runs" / "001-yolo26m" / "weights" / "best.pt")
    val_images = sorted(f"images/val/{p.name}" for p in (folder / "images" / "val").iterdir())
    assert sorted(kept["images"]) == val_images  # every val image, also one without Predictions
    rows = [row for found in kept["images"].values() for row in found]
    assert rows and all(len(row) == 6 for row in rows)

    [dog] = record_of(tmp_path)["metrics"]["labels"]
    assert dog["own"] == {"confidence": 0.31, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert "own" not in record_of(tmp_path)["metrics"]["overall"]
    assert "Each Label at its own threshold, chosen on val: dog 0.31" in capsys.readouterr().err


def test_without_a_test_split_val_is_predicted_once_for_both(tmp_path):
    folder = training_set(tmp_path / "set", DATA_YAML.replace("test: images/test\n", ""),
                          splits=("train", "val"))

    _, trainer, _ = run(["yolo", str(folder), "-y"])

    assert actions(trainer) == ["train", "predict", "export"]
    assert val_predictions_of(tmp_path)["split"] == "val"
    assert record_of(tmp_path)["metrics"]["labels"][0]["own"]["confidence"] == 0.18


class StoppedOnVal(FakeTrainer):
    def predict(self, weights, images, labels, family, imgsz, device, cwd, attach):
        if images[0].parent.name == "val":
            raise KeyboardInterrupt
        return super().predict(weights, images, labels, family, imgsz, device, cwd, attach)


def test_a_stop_while_predicting_val_is_a_stop_while_testing_and_keeps_no_val_predictions(tmp_path):
    folder = training_set(tmp_path / "set")

    code, _, _ = run(["yolo", str(folder), "-y"], StoppedOnVal())

    assert code == 130
    assert record_of(tmp_path)["stopped_during"] == "test" and record_of(tmp_path)["metrics"] is None
    assert not (tmp_path / "runs" / "001-yolo26m" / "predictions" / "val.json").exists()


# --- an RF-DETR run (ADR 0031) --------------------------------------------------------------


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
    record = json.loads((run_dir / "joda_train.json").read_text())
    assert record["trainer"] == "rfdetr" and record["family"] == "rf-detr"
    assert record["trainer_version"] == "8.4.215"  # whatever the Trainer says
    assert record["settings"]["imgsz"] == 576 and record["settings"]["batch"] == "auto"


def test_a_stopped_rf_detr_run_tests_the_best_weights_so_far(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, questions = run(["rf-detr", str(folder)], FakeRFDETR(interrupt="after"), answers=[True, True])

    assert questions[0] == "Test the best model so far (checkpoint_best_ema.pth)? [Y/n] "
    assert trainer.calls[1][:2] == ("predict", "checkpoint_best_ema.pth")


def test_on_the_cpu_rf_detrs_batch_auto_becomes_4(tmp_path, capsys):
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


def test_continuing_from_an_earlier_rf_detr_run_trains_from_its_weights(tmp_path):
    earlier = a_run(tmp_path / "runs", "001-rf-detr-small", "rf-detr-small.pth")
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["rf-detr", str(folder), "--model", str(earlier), "-y"], trainer=FakeRFDETR())

    assert trainer.calls[0][1] == str(earlier)
    assert trainer.settings["imgsz"] == 512
