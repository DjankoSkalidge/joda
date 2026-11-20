import json

import pytest
from test_yolo_folder import DATA_YAML, training_set

from jdas.cli import main
from jdas.pool import JdasError
from jdas.train import FAMILIES, SETTINGS, resolve_model, train_command

SCORES = {"precision": 0.8, "recall": 0.7, "map50": 0.85, "map50_95": 0.5}


class FakeTrainer:
    """Stands in for Ultralytics: writes best.pt and records what it was asked."""

    def __init__(self, gpu=True, interrupt=None, exit_code=0):
        self.gpu = gpu
        self.interrupt = interrupt  # None, "before" or "after" the first best.pt
        self.exit_code = exit_code
        self.calls = []

    def has_gpu(self):
        return self.gpu

    def train(self, model, data, run_dir, device):
        self.calls.append(("train", model, data, run_dir, device))
        if self.interrupt == "before":
            raise KeyboardInterrupt
        (run_dir / "weights").mkdir(parents=True)
        (run_dir / "weights" / "best.pt").write_bytes(b"weights")
        if self.interrupt == "after":
            raise KeyboardInterrupt
        return self.exit_code

    def evaluate(self, weights, data, split, run_dir, device, rtdetr):
        self.calls.append(("evaluate", weights.name, split, device, rtdetr))
        return {
            "version": "8.4.215",
            "overall": {"label": "all", "images": None, "instances": 3, **SCORES},
            "labels": [{"label": "dog", "images": 1, "instances": 3, **SCORES}],
        }

    def export(self, weights, rtdetr):
        self.calls.append(("export", weights.name, rtdetr))
        onnx = weights.with_suffix(".onnx")
        onnx.write_bytes(b"onnx")
        return {"version": "8.4.215", "onnx": str(onnx)}


def run(argv, trainer=None, answers=()):
    trainer = trainer or FakeTrainer()
    questions = []
    answers = list(answers)

    def ask(question):
        questions.append(question)
        return answers.pop(0)

    code = main(["train", *argv], trainer=trainer, ask=ask)
    return code, trainer, questions


def actions(trainer):
    return [call[0] for call in trainer.calls]


# --- a full Training run -----------------------------------------------------------------


def test_train_tests_on_the_test_split_and_exports_with_yes(tmp_path, capsys):
    folder = training_set(tmp_path / "training_set_1")

    code, trainer, questions = run(["yolo", str(folder), "-y"])

    assert code == 0
    assert questions == []
    run_dir = tmp_path / "runs" / "yolo26m-training_set_1"
    assert trainer.calls[0] == ("train", "yolo26m.pt", folder / "data.yaml", run_dir, "0")
    assert trainer.calls[1] == ("evaluate", "best.pt", "test", "0", False)
    assert trainer.calls[2] == ("export", "best.pt", False)
    err = capsys.readouterr().err
    assert "best.pt on the test Split:" in err
    assert "dog" in err and "0.850" in err


def test_the_record_traces_the_model_back_to_its_training_set(tmp_path):
    folder = training_set(tmp_path / "training_set_1")
    (folder / "jdas_structure.json").write_text(json.dumps({"seed": 42, "test_fingerprint": "0123456789abcdef"}))

    run(["yolo", str(folder), "-y"])

    record = json.loads((tmp_path / "runs" / "yolo26m-training_set_1" / "jdas_train.json").read_text())
    assert record["family"] == "yolo"
    assert record["trainer"] == "ultralytics"
    assert record["model"] == "yolo26m.pt"
    assert record["training_set"] == str(folder.resolve())
    assert record["structure_seed"] == 42
    assert record["test_fingerprint"] == "0123456789abcdef"
    assert record["settings"] == {**SETTINGS, "device": "0"}
    assert record["ultralytics_version"] == "8.4.215"
    assert record["metrics"]["split"] == "test"
    assert record["metrics"]["overall"]["map50"] == 0.85
    assert record["metrics"]["overall"]["images"] == 1  # filled in from the Training set
    assert record["onnx"].endswith("best.onnx")
    assert record["command"].startswith("jdas train yolo ")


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


def test_runs_name_and_model_can_be_chosen(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(
        ["yolo", str(folder), str(tmp_path / "elsewhere"), "--model", "yolo26s", "--name", "small"],
        answers=[False],
    )

    assert trainer.calls[0][1] == "yolo26s.pt"
    assert trainer.calls[0][3] == tmp_path / "elsewhere" / "small"
    assert (tmp_path / "elsewhere" / "small" / "jdas_train.json").is_file()


def test_rt_detr_uses_its_own_default_model_and_loader(tmp_path):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["rt-detr", str(folder), "-y"])

    assert trainer.calls[0][1] == "rtdetr-l.pt"
    assert trainer.calls[0][3].name == "rtdetr-l-set"
    assert trainer.calls[1][4] is True and trainer.calls[2][2] is True


def test_an_existing_run_folder_is_refused_before_training(tmp_path, capsys):
    folder = training_set(tmp_path / "set")
    (tmp_path / "runs" / "yolo26m-set").mkdir(parents=True)

    code, trainer, _ = run(["yolo", str(folder), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "already exists" in capsys.readouterr().err


def test_an_invalid_training_set_is_refused_before_training(tmp_path, capsys):
    code, trainer, _ = run(["yolo", str(tmp_path), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "no data.yaml" in capsys.readouterr().err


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
    assert actions(trainer) == ["train", "evaluate", "export"]
    record = json.loads((tmp_path / "runs" / "yolo26m-set" / "jdas_train.json").read_text())
    assert record["interrupted"] is True


def test_ctrl_c_and_no_test_leaves_the_weights_and_record(tmp_path):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder)], FakeTrainer(interrupt="after"), answers=[False])

    assert code == 130
    assert actions(trainer) == ["train"]
    assert (tmp_path / "runs" / "yolo26m-set" / "jdas_train.json").is_file()


def test_ctrl_c_without_a_terminal_says_why_nothing_was_tested(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    _, trainer, _ = run(["yolo", str(folder)], FakeTrainer(interrupt="after"), answers=[None])

    assert actions(trainer) == ["train"]
    assert "Not tested: no terminal to ask" in capsys.readouterr().err


def test_ctrl_c_before_the_first_epoch_is_an_error(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    code, _, _ = run(["yolo", str(folder), "-y"], FakeTrainer(interrupt="before"))

    assert code == 1
    assert "before the first epoch finished" in capsys.readouterr().err


def test_a_failed_training_is_an_error(tmp_path, capsys):
    folder = training_set(tmp_path / "set")

    code, trainer, _ = run(["yolo", str(folder), "-y"], FakeTrainer(exit_code=1))

    assert code == 1
    assert actions(trainer) == ["train"]
    assert "training failed (exit code 1)" in capsys.readouterr().err


# --- building blocks ------------------------------------------------------------------------


def test_model_names_get_pt_and_files_become_absolute(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")

    assert resolve_model("yolo26s") == "yolo26s.pt"
    assert resolve_model("yolo26s.pt") == "yolo26s.pt"
    assert resolve_model(str(weights)) == str(weights)
    with pytest.raises(JdasError, match="no model file"):
        resolve_model(str(tmp_path / "missing.pt"))


def test_the_train_command_runs_ultralytics_through_uvx_with_the_settings(tmp_path):
    command = train_command("yolo26m.pt", tmp_path / "data.yaml", tmp_path / "runs" / "r1", "0")

    assert command[:3] == ["uvx", "--from", "ultralytics@latest"]
    assert command[command.index("yolo"):][:3] == ["yolo", "detect", "train"]
    assert "batch=0.85" in command and "cache=ram" in command and "patience=30" in command
    assert f"project={tmp_path / 'runs'}" in command and "name=r1" in command
    assert "device=0" in command


def test_every_family_has_a_default_model():
    assert {name: f.default_model for name, f in FAMILIES.items()} == {"yolo": "yolo26m", "rt-detr": "rtdetr-l"}
