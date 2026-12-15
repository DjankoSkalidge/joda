"""A Training run's folder exists before it trains: its request, and starting it (ADR 0055)."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from helpers import FakeTrainer, a_pool, actions, run, training_set

from joda.errors import JodaError
from joda.lock import hold
from joda.pool import Pool
from joda.project import init_project
from joda.reshuffle import scored_runs
from joda.reserve_test import test_runs as score_runs
from joda.run_request import EXIT_BUSY, RunRequest, check_request, create_run, set_refused
from joda.training_run import RunState, run_state, waiting_runs


@pytest.fixture
def project(tmp_path):
    """A Project with 100 images, cat Boxes and a decided Test reserve."""
    folder = tmp_path / "cats"
    folder.mkdir()
    a_pool(folder)
    init_project(folder, None)
    return folder


def waiting(project, name="a", **asked):
    return create_run(project / "runs", name, RunRequest("yolo", **asked), "why")


def record(run_dir):
    return json.loads((run_dir / "joda_train.json").read_text())


def test_a_request_survives_being_written_and_read():
    request = RunRequest("yolo", model="yolo26s.pt", val=0.1, only_labels=["b", "a"], options={"epochs": 3},
                         class_map={"z": {"label": "cat"}, "a": {"label": "dog"}})

    read = RunRequest.from_json(json.loads(json.dumps(request.to_json())))

    assert read == request
    assert list(read.class_map) == ["z", "a"]  # the class IDs' order


@pytest.mark.parametrize("raw", [None, [], {}, {"family": 3}, {"family": "yolo", "sparkle": 1}])
def test_a_request_this_joda_cannot_read_is_refused(raw):
    with pytest.raises(JodaError):
        RunRequest.from_json(raw)


def test_flags_and_the_dashboard_ask_for_the_same_run_alike(project):
    from joda.dashboard.commands import run_request
    from joda.dashboard.models import TrainRequest

    class_map = {"small": {"label": "dog"}, "tabby": {"label": "cat"}}
    (project / "map.json").write_text(json.dumps(class_map))
    code, _, _ = run(["yolo", str(project), "--model", "yolo26s", "--val", "0.3", "--count", "50", "--seed", "4",
                      "--epochs", "7", "--classes-file", str(project / "map.json"), "-y"])

    asked = run_request(project, TrainRequest(family="yolo", model="yolo26s", val=0.3, count=50, seed=4,
                                              options={"epochs": 7}, class_map=class_map))

    assert code == 0
    assert record(project / "runs" / "001-yolo26s")["request"] == asked.to_json()


def test_a_terminal_run_records_the_folder_it_trained_on_when_it_is_not_the_projects_pool(tmp_path):
    folder = training_set(tmp_path / "set")

    run(["yolo", str(folder), "-y"])

    assert record(tmp_path / "runs" / "001-yolo26m")["request"]["folder"] == str(folder)


def test_a_created_run_waits_and_takes_its_name(project):
    run_dir = waiting(project, None)

    assert run_dir.name == "001-yolo26m"
    assert run_state(run_dir) is RunState.WAITING
    assert [r.name for r, _ in waiting_runs(project / "runs")] == ["001-yolo26m"]
    assert waiting(project, None).name == "002-yolo26m"
    with pytest.raises(JodaError, match="already exists"):
        waiting(project, "001-yolo26m")


@pytest.mark.parametrize(("old", "state"), [
    (None, RunState.FAILED), ({"date": None}, RunState.FAILED), ({"date": "2026-01-01T00:00:00"}, RunState.FAILED),
    ({"date": "2026-01-01T00:00:00", "metrics": {"overall": {}}}, RunState.FINISHED),
])
def test_a_run_from_before_requests_is_never_waiting(tmp_path, old, state):
    if old is not None:
        (tmp_path / "joda_train.json").write_text(json.dumps(old))

    assert run_state(tmp_path) is state


def test_starting_a_waiting_run_trains_it_as_asked(project):
    run_dir = waiting(project, seed=5, options={"epochs": 3})
    asked = record(run_dir)["request"]

    code, trainer, questions = run(["--run", str(run_dir), "-y"])

    assert (code, questions) == (0, [])
    assert actions(trainer) == ["train", "predict", "predict", "export"]
    started = record(run_dir)
    assert started["request"] == asked
    assert (started["note"], started["structure_seed"], started["settings"]["epochs"]) == ("why", 5, 3)
    assert started["command"] == f"joda train --run {run_dir} -y"
    assert started["date"] and started["ended"] and started["pool"] == str(project / "pool")
    assert run_state(run_dir) is RunState.FINISHED
    events = [json.loads(line) for line in (project / "joda_log.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events if e.get("run") == "a"] == ["train-started", "train"]


def test_a_run_that_has_started_cannot_be_started_again(project, capsys):
    run_dir = waiting(project)
    run(["--run", str(run_dir), "-y"])
    before = record(run_dir)

    code, trainer, _ = run(["--run", str(run_dir), "-y"])

    assert (code, trainer.calls) == (1, [])
    assert "has started already" in capsys.readouterr().err
    assert record(run_dir) == before


def test_while_another_run_trains_it_still_waits(project):
    run_dir = waiting(project)
    other = project / "runs" / "other"
    other.mkdir()

    with hold(other / "joda_train.lock", "joda train yolo cats", "busy"):
        code, trainer, _ = run(["--run", str(run_dir), "-y"])

    assert (code, trainer.calls) == (EXIT_BUSY, [])
    assert record(run_dir)["refused"] is None
    assert run_state(run_dir) is RunState.WAITING


def test_a_run_being_started_by_somebody_else_is_left_alone(project):
    run_dir = waiting(project)
    before = record(run_dir)

    with hold(run_dir / "joda_train.lock", "joda train --run a", "busy"):
        assert run(["--run", str(run_dir), "-y"])[0] == EXIT_BUSY
        with pytest.raises(JodaError, match="being started"):
            set_refused(run_dir, "no")

    assert record(run_dir) == before


def test_a_run_refused_when_it_starts_says_why_and_can_be_started_later(project, capsys):
    run_dir = waiting(project, only_labels=["bird"])

    code, trainer, _ = run(["--run", str(run_dir), "-y"])

    assert (code, trainer.calls) == (1, [])
    assert "bird" in record(run_dir)["refused"]
    assert run_state(run_dir) is RunState.WAITING
    assert not (project / "joda_log.jsonl").exists() or "train" not in (project / "joda_log.jsonl").read_text()

    changed = record(run_dir)
    changed["request"]["only_labels"] = ["cat"]
    (run_dir / "joda_train.json").write_text(json.dumps(changed))
    assert run(["--run", str(run_dir), "-y"])[0] == 0
    assert record(run_dir)["refused"] is None


def test_an_error_while_the_training_set_is_written_is_a_failed_run(project, monkeypatch):
    def full(plan, folder):
        raise OSError("No space left on device")

    monkeypatch.setattr("joda.train.write_yolo", full)
    run_dir = waiting(project)

    with pytest.raises(OSError, match="No space"):
        run(["--run", str(run_dir), "-y"])

    failed = record(run_dir)
    assert failed["date"] and failed["ended"] and "No space" in failed["error"]
    assert run_state(run_dir) is RunState.FAILED
    events = [json.loads(line)["event"] for line in (project / "joda_log.jsonl").read_text().splitlines()]
    assert events[-2:] == ["train-started", "train"]


KILLED = """
import sys
from pathlib import Path
from helpers import FakeTrainer
import joda.train as train
from joda.cli import main
def stuck(*args):
    Path(sys.argv[2]).touch()
    import time; time.sleep(60)
setattr(train, sys.argv[3], stuck)
main(["train", "--run", sys.argv[1], "-y"], trainer=FakeTrainer())
"""


@pytest.mark.parametrize("at", ["plan_of", "write_yolo"], ids=["before-its-date", "after-its-date"])
def test_a_run_killed_while_it_starts_has_crashed(project, tmp_path, at):
    run_dir = waiting(project)
    ready = tmp_path / "ready"
    process = subprocess.Popen([sys.executable, "-c", KILLED, str(run_dir), str(ready), at],
                               env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)})
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.02)
        assert run_state(run_dir) is RunState.RUNNING
    finally:
        process.send_signal(signal.SIGKILL)
        process.wait()

    assert bool(record(run_dir)["date"]) is (at == "write_yolo")
    assert run_state(run_dir) is RunState.CRASHED
    assert waiting_runs(project / "runs") == []


def test_two_processes_starting_one_run_train_it_once(project):
    run_dir = waiting(project)
    trainers, codes = [FakeTrainer(), FakeTrainer()], []

    def start(trainer):
        codes.append(run(["--run", str(run_dir), "-y"], trainer)[0])

    threads = [threading.Thread(target=start, args=(trainer,)) for trainer in trainers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(codes)[0] == 0 and sorted(codes)[1] in (1, EXIT_BUSY)
    assert sorted(len(trainer.calls) for trainer in trainers) == [0, 4]
    assert run_state(run_dir) is RunState.FINISHED


def test_a_terminal_run_is_never_seen_waiting_and_leaves_nothing_when_it_loses(project, monkeypatch):
    from joda import train
    from joda.lock import Holder

    seen = []

    def running_in(runs, but=None):
        if but is None:
            return None
        seen.append((run_state(but), waiting_runs(runs)))
        return Holder(1, "2026-12-15T14:00:00", "joda train yolo cats")

    monkeypatch.setattr(train, "running_in", running_in)

    code, trainer, _ = run(["yolo", str(project), "-y"])

    assert (code, trainer.calls) == (1, [])
    assert seen == [(RunState.RUNNING, [])]
    assert list((project / "runs").iterdir()) == []


@pytest.mark.parametrize("argv", [[], ["-y"], ["--run", "x", "yolo", "cats"], ["-y", "yolo", "cats"]])
def test_train_takes_a_family_or_a_waiting_run(argv, capsys):
    with pytest.raises(SystemExit):
        run(argv)

    assert "--run" in capsys.readouterr().err


def test_a_folder_that_is_no_run_cannot_be_started(tmp_path, capsys):
    assert run(["--run", str(tmp_path / "nothing"), "-y"])[0] == 1
    assert "is not a Training run that waits" in capsys.readouterr().err


def test_a_waiting_run_is_left_out_where_runs_are_counted(project):
    from joda.dashboard.reading import run_folders

    run(["yolo", str(project), "--name", "done", "-y"])
    waiting(project)

    assert [r.name for r in run_folders(project)] == ["done"]
    assert scored_runs(project / "runs", 1) == ["done"]
    tested = score_runs(project, [], True, lambda family: FakeTrainer(), "joda test")
    assert [t.run for t in tested] == ["done"]


def test_checking_a_request_makes_its_paths_absolute(project, tmp_path, monkeypatch):
    (tmp_path / "own.pt").write_bytes(b"weights")
    monkeypatch.chdir(tmp_path)

    checked = check_request(RunRequest("yolo", model="own.pt", without_folders=["photos/"], options={"lr0": None}),
                            project / "pool")

    assert checked.model == str(tmp_path / "own.pt")
    assert checked.without_folders == [str(tmp_path / "photos")]
    assert checked.options == {}
    assert Pool.open(project / "pool").labels == ["cat", "dog"]
