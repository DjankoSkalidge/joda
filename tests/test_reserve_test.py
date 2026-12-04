import json

import pytest
from helpers import FakeTrainer, a_pool
from helpers import run as train

from jdas.box import Box
from jdas.cli import main
from jdas.lock import hold
from jdas.pool import Pool
from jdas.project_layout import PROJECT_FILENAME
from jdas.classes import Classes
from jdas.structure import current_test_fingerprint
from jdas.training_run import LOCK_FILENAME, TEST_LOCK_FILENAME


def a_project_with_a_run(tmp_path, *options):
    """A Project (its pool/ from a_pool) with one trained, tested run."""
    a_pool(tmp_path)
    (tmp_path / PROJECT_FILENAME).write_text("{}\n")
    train(["yolo", str(tmp_path / "pool"), "-y", *options])
    return tmp_path


def run_test(argv, trainer=None):
    trainer = trainer or FakeTrainer()
    return main(["test", *argv], trainer=trainer), trainer


def record(project, run="001-yolo26m"):
    return json.loads((project / "runs" / run / "jdas_train.json").read_text())


def change_a_reserved_box(project):
    pool = Pool.open(project / "pool")
    pool.save_annotation("p009.jpg", [Box("cat", 0.4, 0.4, 0.2, 0.2)])  # p009 is reserved


def test_a_run_is_tested_again_at_the_image_size_it_trained_at(tmp_path):
    project = a_project_with_a_run(tmp_path, "--imgsz", "960")
    change_a_reserved_box(project)

    _, trainer = run_test([str(project), "001-yolo26m"])

    assert trainer.sizes == [("predict", 960)]


def test_a_run_is_tested_on_the_current_test_reserve_and_the_test_is_added_to_its_record(tmp_path):
    project = a_project_with_a_run(tmp_path)
    change_a_reserved_box(project)
    own = record(project)["metrics"]

    code, trainer = run_test([str(project), "001-yolo26m"])

    assert code == 0
    assert trainer.calls[0][0] == "predict" and trainer.calls[0][2] == "test"
    after = record(project)
    assert after["metrics"] == own  # the run's own test is never changed
    [tested] = after["tests"]
    now = current_test_fingerprint(Pool.open(project / "pool"), Classes.plain(["cat", "dog"]))
    assert tested["test_fingerprint"] == now
    assert tested["test_fingerprint"] != after["test_fingerprint"]
    assert tested["images"] == 10 and tested["confidence"] == 0.18 and tested["overall"]["f1"] == 1.0
    assert tested["scorer"] == "jdas"
    assert tested["command"].startswith("jdas test")


def test_the_test_set_is_kept_in_the_run_with_its_labels_in_the_runs_class_order(tmp_path):
    project = a_project_with_a_run(tmp_path)

    run_test([str(project), "001-yolo26m"])

    folder = next((project / "runs" / "001-yolo26m" / "tests").iterdir())
    data = (folder / "training_set" / "data.yaml").read_text()
    assert data.startswith(
        "train: images/test\nval: images/test\ntest: images/test\nnc: 2\nnames:\n  0: \"cat\"\n  1: \"dog\"\n"
    )
    assert sorted(p.name for p in (folder / "training_set" / "images" / "test").iterdir()) == sorted(
        Pool.open(project / "pool").reserved())
    assert (folder / "training_set" / "labels" / "test" / "p009.txt").read_text().startswith("0 ")


def test_inspect_starts_at_the_threshold_of_the_newest_test(tmp_path):
    from jdas.training_run import best_confidence

    project = a_project_with_a_run(tmp_path)
    change_a_reserved_box(project)
    onnx = project / "runs" / "001-yolo26m" / "weights" / "best.onnx"

    run_test([str(project), "001-yolo26m"], trainer=FakeTrainer(confidence=0.31))

    assert best_confidence(onnx) == 0.31  # not the 0.18 of the run's own test


def test_a_run_already_tested_on_this_test_reserve_is_skipped(tmp_path, capsys):
    project = a_project_with_a_run(tmp_path)
    run_test([str(project), "001-yolo26m"])

    code, trainer = run_test([str(project), "001-yolo26m"])

    assert code == 0
    assert trainer.calls == []
    assert len(record(project)["tests"]) == 1
    assert "already tested on this Test reserve" in capsys.readouterr().err


def test_a_test_scored_by_ultralytics_is_done_again_by_jdas(tmp_path):
    project = a_project_with_a_run(tmp_path)
    run_test([str(project), "001-yolo26m"])
    path = project / "runs" / "001-yolo26m" / "jdas_train.json"
    old = json.loads(path.read_text())
    del old["tests"][0]["scorer"]  # as tested before jdas scored every run (ADR 0032)
    path.write_text(json.dumps(old))

    _, trainer = run_test([str(project), "001-yolo26m"])

    assert [c[0] for c in trainer.calls] == ["predict"]
    assert [t.get("scorer") for t in record(project)["tests"]] == [None, "jdas"]


def test_a_run_trained_on_some_labels_is_tested_on_those_only(tmp_path):
    project = a_project_with_a_run(tmp_path, "--only-labels", "cat")

    run_test([str(project), "001-yolo26m"])

    [tested] = record(project)["tests"]
    assert tested["test_fingerprint"] == current_test_fingerprint(Pool.open(project / "pool"), Classes.plain(["cat"]))
    folder = next((project / "runs" / "001-yolo26m" / "tests").iterdir())
    assert (folder / "training_set" / "data.yaml").read_text().endswith('names:\n  0: "cat"\n')


def test_all_tests_every_run_with_weights(tmp_path):
    project = a_project_with_a_run(tmp_path)
    train(["yolo", str(project / "pool"), "-y"])  # 002-yolo26m
    (project / "runs" / "003-empty").mkdir()  # no best.pt: left out

    code, trainer = run_test([str(project), "--all"])

    assert code == 0
    assert [c[0] for c in trainer.calls] == ["predict", "predict"]
    assert len(record(project, "002-yolo26m")["tests"]) == 1


@pytest.mark.parametrize("argv, message", [
    (["999-none"], "no Training run '999-none'"),
    ([], "name the runs to test, or pass --all"),
    (["001-yolo26m", "--all"], "not both"),
])
def test_runs_to_test_must_exist(tmp_path, capsys, argv, message):
    project = a_project_with_a_run(tmp_path)

    code, trainer = run_test([str(project), *argv])

    assert code == 1
    assert trainer.calls == []
    assert message in capsys.readouterr().err


def test_a_run_without_weights_is_refused(tmp_path, capsys):
    project = a_project_with_a_run(tmp_path)
    (project / "runs" / "001-yolo26m" / "weights" / "best.pt").unlink()

    code, _ = run_test([str(project), "001-yolo26m"])

    assert code == 1
    assert "has no weights/best.pt" in capsys.readouterr().err


def test_testing_is_refused_while_a_run_trains(tmp_path, capsys):
    project = a_project_with_a_run(tmp_path)
    (project / "runs" / "002-yolo26m").mkdir()

    with hold(project / "runs" / "002-yolo26m" / LOCK_FILENAME, "jdas train yolo pool", "{holder}"):
        code, trainer = run_test([str(project), "001-yolo26m"])

    assert code == 1
    assert trainer.calls == []
    assert "jdas train yolo pool" in capsys.readouterr().err


def test_training_is_refused_while_a_run_is_tested(tmp_path, capsys):
    project = a_project_with_a_run(tmp_path)

    with hold(project / "runs" / "001-yolo26m" / TEST_LOCK_FILENAME, "jdas test cats 001-yolo26m", "{holder}"):
        code, trainer, _ = train(["yolo", str(project / "pool"), "-y"])

    assert code == 1
    assert trainer.calls == []
    assert "being tested" in capsys.readouterr().err


def test_a_folder_that_is_not_a_project_is_refused(tmp_path, capsys):
    code, _ = run_test([str(tmp_path), "--all"])

    assert code == 1
    assert "is not a Project" in capsys.readouterr().err


# --- val Predictions and a threshold per Label (ADR 0033) ---------------------------------


def test_a_test_reuses_the_runs_val_predictions(tmp_path):
    project = a_project_with_a_run(tmp_path)
    change_a_reserved_box(project)

    _, trainer = run_test([str(project), "001-yolo26m"])

    assert [call[2] for call in trainer.calls] == ["test"]  # val.json fits: val is not predicted again
    [cat] = record(project)["tests"][0]["labels"]
    assert cat["own"] == {"confidence": 0.18, "precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_val_is_predicted_again_when_the_weights_changed(tmp_path):
    project = a_project_with_a_run(tmp_path)
    (project / "runs" / "001-yolo26m" / "weights" / "best.pt").write_bytes(b"other weights")

    _, trainer = run_test([str(project), "001-yolo26m"], trainer=FakeTrainer(confidence=0.31))

    assert [call[2] for call in trainer.calls] == ["test", "val"]
    assert record(project)["tests"][0]["labels"][0]["own"]["confidence"] == 0.31


def test_a_run_without_val_predictions_is_tested_again_with_them(tmp_path):
    project = a_project_with_a_run(tmp_path)
    run_test([str(project), "001-yolo26m"])
    path = project / "runs" / "001-yolo26m" / "jdas_train.json"
    old = json.loads(path.read_text())
    for row in old["tests"][0]["labels"]:
        del row["own"]  # as tested before each Label had a threshold of its own
    path.write_text(json.dumps(old))
    (project / "runs" / "001-yolo26m" / "predictions" / "val.json").unlink()

    _, trainer = run_test([str(project), "001-yolo26m"])

    assert [call[2] for call in trainer.calls] == ["test", "val"]
    tests = record(project)["tests"]
    assert len(tests) == 2 and "own" in tests[1]["labels"][0]
    assert (project / "runs" / "001-yolo26m" / "predictions" / "val.json").is_file()


def test_a_run_whose_training_set_is_gone_is_tested_without_thresholds_of_its_own_once(tmp_path, capsys):
    import shutil

    project = a_project_with_a_run(tmp_path)
    shutil.rmtree(project / "runs" / "001-yolo26m" / "training_set")
    (project / "runs" / "001-yolo26m" / "predictions" / "val.json").unlink()

    run_test([str(project), "001-yolo26m"])
    _, trainer = run_test([str(project), "001-yolo26m"])

    [tested] = record(project)["tests"]
    assert tested["labels"][0]["own"] is None
    assert "No Confidence thresholds per Label: the run's val Split is gone" in capsys.readouterr().err
    assert trainer.calls == []  # counted as done: not tried again


# --- after a Reshuffle (ADR 0035) ---------------------------------------------------------


def reshuffle(project):
    pool = Pool.open(project / "pool")
    pool.reshuffle(pool.plan_reshuffle(), "2026-11-27T10:00:00")


def test_a_run_from_an_earlier_reserve_draw_is_refused(tmp_path, capsys):
    project = a_project_with_a_run(tmp_path)
    reshuffle(project)

    code, trainer = run_test([str(project), "001-yolo26m"])

    assert code == 1 and trainer.calls == []
    assert ("Training run 001-yolo26m was trained under Reserve draw 1, before the Test reserve was reshuffled: "
            "it learned from some of the images reserved now") in capsys.readouterr().err
    assert "tests" not in record(project)


def test_all_skips_the_runs_from_an_earlier_reserve_draw_and_lists_them(tmp_path, capsys):
    project = a_project_with_a_run(tmp_path)
    reshuffle(project)
    train(["yolo", str(project / "pool"), "-y"])  # 002-yolo26m, under draw 2
    capsys.readouterr()

    code, trainer = run_test([str(project), "--all"])

    assert code == 0
    assert [c[2] for c in trainer.calls] == ["test"]  # 002 only
    assert "tests" not in record(project) and len(record(project, "002-yolo26m")["tests"]) == 1
    assert "Tested 1 run; 1 trained under an earlier Reserve draw (001-yolo26m)" in capsys.readouterr().err
