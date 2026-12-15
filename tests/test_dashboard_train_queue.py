"""The Train queue (ADR 0052): runs that joda serve starts one after the other.

The runs are started for real, as processes, of a fake `joda train --run` that holds its run's lock
and writes its `date`, until the test lets it finish.
"""

import json
import sys
import time

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from joda.dashboard.app import create_app  # noqa: E402
from joda.dashboard.commands import Commands  # noqa: E402
from joda.dashboard.train_queue import Queue  # noqa: E402
from joda.lock import hold  # noqa: E402
from joda.project import init_project  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
ORIGIN = f"http://127.0.0.1:{PORT}"
CHANGE = {"Origin": ORIGIN, "X-Joda": "1"}

# `joda train --run=FOLDER -y`: starts the run and holds its lock until PROJECT/release-NAME appears.
# By the run's note: "fail" ends with an error before it starts; "refuse" records why it is refused;
# "busy" loses to another run while PROJECT/busy is there.
FAKE_JODA = """
import json, pathlib, sys, time
from joda.lock import hold
from joda.run_request import EXIT_BUSY, set_refused
run = pathlib.Path(sys.argv[2].removeprefix("--run="))
project = run.parent.parent
file = run / "joda_train.json"
record = json.loads(file.read_text())
with open(project / "starts", "a") as starts:
    starts.write(run.name + "\\n")
if record["note"] == "refuse":
    set_refused(run, "no such Label")
if record["note"] in ("fail", "refuse"):
    print("joda: error: it failed", file=sys.stderr)
    sys.exit(1)
if record["note"] == "busy" and (project / "busy").exists():
    sys.exit(EXIT_BUSY)
with hold(run / "joda_train.lock", "joda train", "busy"):
    file.write_text(json.dumps({**record, "date": "2026-12-15T23:00:00"}))
    for _ in range(400):
        if (project / f"release-{run.name}").exists():
            break
        time.sleep(0.05)
"""


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "cats"
    init_project(folder, ["cat", "dog"])
    make_image(folder / "pool", "001.jpg")
    yield folder
    for run in (folder / "runs").iterdir():  # no fake train outlives its test
        (folder / f"release-{run.name}").touch()


@pytest.fixture
def commands(tmp_path):
    fake = tmp_path / "fake_joda.py"  # not joda.py, which would be imported as joda
    fake.write_text(FAKE_JODA)
    made = Commands(program=[sys.executable, str(fake)], windows=None)
    yield made
    made.close()


@pytest.fixture
def queues(project, commands):
    made = []

    def make():
        made.append(Queue(project, commands, interval=0.05))
        return made[-1]

    yield make
    for queue in made:
        queue.close()


def client(project, commands, queue):
    c = TestClient(create_app(project, TOKEN, PORT, page=project / "no-page", commands=commands, queue=queue),
                   base_url=ORIGIN)
    c.cookies.set(f"joda_token_{PORT}", TOKEN)
    return c


def post(c, path, body=None):
    return c.post(path, json={} if body is None else body, headers=CHANGE)


def until(check, timeout=20.0):
    """Wait for `check()` to be true, and return it."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(0.02)
    raise AssertionError("waited too long")


def release(project, name):
    (project / f"release-{name}").touch()


def starts(project):
    """The runs the fake train was started for, in order."""
    file = project / "starts"
    return file.read_text().split() if file.exists() else []


def record(project, name):
    return json.loads((project / "runs" / name / "joda_train.json").read_text())


def listed(c):
    return [run["name"] for run in c.get("/api/runs").json()]


def names(c):
    return [entry["name"] for entry in c.get("/api/queue").json()["entries"]]


def test_queued_runs_start_one_after_the_other(project, commands, queues):
    c = client(project, commands, queues())
    (project / "runs" / "001-yolo26m").mkdir(parents=True)

    first = post(c, "/api/queue", {"family": "yolo"})
    second = post(c, "/api/queue", {"family": "yolo", "note": "second"})

    assert first.status_code == second.status_code == 201
    assert (first.json()["name"], second.json()["name"]) == ("002-yolo26m", "003-yolo26m")
    until(lambda: c.get("/api/queue").json()["running"] == "002-yolo26m")
    assert names(c) == ["003-yolo26m"]
    time.sleep(0.3)
    assert starts(project) == ["002-yolo26m"]  # the other waits for the first
    assert listed(c) == ["001-yolo26m", "002-yolo26m"]  # and is not among the runs
    assert c.get("/api/runs/003-yolo26m").status_code == 404

    release(project, "002-yolo26m")
    until(lambda: c.get("/api/queue").json()["running"] == "003-yolo26m")
    assert names(c) == []
    started = [command for command in c.get("/api/commands").json() if command["command"] == "train"]
    assert [command["run"] for command in started] == ["002-yolo26m", "003-yolo26m"]
    assert started[1]["args"] == [f"--run={project / 'runs' / '003-yolo26m'}", "-y"]

    release(project, "003-yolo26m")
    until(lambda: c.get("/api/queue").json()["running"] is None)


def test_a_run_waits_for_one_started_elsewhere(project, commands, queues):
    c = client(project, commands, queues())
    busy = project / "runs" / "001-yolo26m"
    busy.mkdir(parents=True)

    with hold(busy / "joda_train.lock", "joda train yolo cats -y", "busy"):
        assert post(c, "/api/queue", {"family": "yolo"}).status_code == 201
        time.sleep(0.3)
        assert c.get("/api/queue").json()["running"] is None
    until(lambda: c.get("/api/queue").json()["running"] == "002-yolo26m")


def test_a_paused_queue_waits_until_it_is_resumed(project, commands, queues):
    c = client(project, commands, queues())
    assert post(c, "/api/queue/pause").status_code == 204
    post(c, "/api/queue", {"family": "yolo", "name": "a"})
    time.sleep(0.3)
    assert starts(project) == []

    assert post(c, "/api/queue/resume").status_code == 204
    until(lambda: starts(project) == ["a"])


def test_waiting_runs_are_back_paused_when_joda_serve_starts_again(project, commands, queues):
    first = queues()
    c = client(project, commands, first)
    post(c, "/api/queue/pause")
    class_map = {"tabby": {"label": "cat"}, "hound": {"label": "dog"}}
    body = {"family": "yolo", "name": "b", "note": "first", "class_map": class_map, "options": {"epochs": 3}}
    queued = post(c, "/api/queue", body).json()
    post(c, "/api/queue", {"family": "yolo", "name": "a"})
    for name, when in (("b", "2026-12-15T22:00:00"), ("a", "2026-12-15T23:00:00")):
        (project / "runs" / name / "joda_train.json").write_text(json.dumps({**record(project, name), "queued": when}))
    first.close()

    again = client(project, commands, queues())

    state = again.get("/api/queue").json()
    assert (state["paused"], state["running"]) == (True, None)
    assert [entry["name"] for entry in state["entries"]] == ["b", "a"]  # by when they were queued
    assert state["entries"][0]["request"] == queued["request"]
    assert list(state["entries"][0]["request"]["class_map"]) == ["tabby", "hound"]
    time.sleep(0.3)
    assert starts(project) == []
    post(again, "/api/queue/resume")
    until(lambda: starts(project) == ["b"])


def test_a_run_refused_when_its_turn_comes_is_passed_over(project, commands, queues):
    c = client(project, commands, queues())
    post(c, "/api/queue/pause")
    post(c, "/api/queue", {"family": "yolo", "name": "a", "note": "refuse"})
    post(c, "/api/queue", {"family": "yolo", "name": "b"})
    post(c, "/api/queue/resume")

    until(lambda: c.get("/api/queue").json()["running"] == "b")
    [refused] = c.get("/api/queue").json()["entries"]
    assert (refused["name"], refused["refused"]) == ("a", "no such Label")

    (project / "runs" / "a" / "joda_train.json").write_text(json.dumps({**record(project, "a"), "note": None}))
    release(project, "b")
    assert post(c, f"/api/queue/{refused['id']}/retry").status_code == 204
    until(lambda: c.get("/api/queue").json()["running"] == "a")
    assert record(project, "a")["refused"] is None


def test_a_run_whose_train_fails_before_it_starts_is_refused_once_with_its_error(project, commands, queues):
    c = client(project, commands, queues())

    post(c, "/api/queue", {"family": "yolo", "name": "a", "note": "fail"})

    until(lambda: any(e["refused"] for e in c.get("/api/queue").json()["entries"]))
    state = c.get("/api/queue").json()
    assert state["running"] is None
    assert state["entries"][0]["refused"] == "joda: error: it failed"
    assert record(project, "a")["refused"] == "joda: error: it failed"
    time.sleep(0.3)
    assert starts(project) == ["a"]  # not started again and again


def test_a_refusal_that_cannot_be_written_still_passes_the_run_over(project, commands, queues, monkeypatch):
    def full(run_dir, reason):
        raise OSError("No space left on device")

    monkeypatch.setattr("joda.dashboard.train_queue.set_refused", full)
    c = client(project, commands, queues())

    post(c, "/api/queue", {"family": "yolo", "name": "a", "note": "fail"})

    until(lambda: any(e["refused"] for e in c.get("/api/queue").json()["entries"]))
    time.sleep(0.3)
    assert starts(project) == ["a"]


def test_a_run_that_loses_to_another_waits_again_first(project, commands, queues):
    (project / "busy").touch()
    c = client(project, commands, queues())
    post(c, "/api/queue/pause")
    post(c, "/api/queue", {"family": "yolo", "name": "a", "note": "busy"})
    post(c, "/api/queue", {"family": "yolo", "name": "b"})
    post(c, "/api/queue/resume")

    until(lambda: len(starts(project)) >= 2)
    assert set(starts(project)) == {"a"}
    assert record(project, "a")["refused"] is None
    (project / "busy").unlink()
    until(lambda: record(project, "a")["date"])
    assert names(c) == ["b"]


def test_a_run_started_from_the_dialog_goes_before_those_that_wait(project, commands, queues):
    c = client(project, commands, queues())
    post(c, "/api/queue/pause")
    post(c, "/api/queue", {"family": "yolo", "name": "a"})

    response = post(c, "/api/commands/train", {"family": "yolo", "name": "now"})

    assert response.status_code == 202
    assert response.json()["run"] == "now"
    post(c, "/api/queue/resume")
    until(lambda: record(project, "now")["date"])
    assert post(c, "/api/commands/train", {"family": "yolo", "name": "more"}).status_code == 409
    assert not (project / "runs" / "more").exists()
    time.sleep(0.3)
    assert starts(project) == ["now"]  # once, and not the one that waits
    release(project, "now")
    until(lambda: starts(project) == ["now", "a"])


def test_a_run_whose_request_cannot_be_read_is_shown_and_can_be_removed(project, commands, queues):
    c = client(project, commands, queues())
    post(c, "/api/queue/pause")
    post(c, "/api/queue", {"family": "yolo", "name": "a"})
    changed = {**record(project, "a"), "request": {"family": "yolo", "sparkle": 1}}
    (project / "runs" / "a" / "joda_train.json").write_text(json.dumps(changed))

    [entry] = c.get("/api/queue").json()["entries"]

    assert "sparkle" in entry["refused"]
    assert c.delete("/api/queue/a", headers=CHANGE).status_code == 204
    assert not (project / "runs" / "a").exists()


def test_a_run_being_started_is_neither_removed_nor_retried(project, commands, queues):
    c = client(project, commands, queues())
    post(c, "/api/queue/pause")
    post(c, "/api/queue", {"family": "yolo", "name": "a"})
    before = record(project, "a")

    with hold(project / "runs" / "a" / "joda_train.lock", "joda train --run a", "busy"):
        assert c.delete("/api/queue/a", headers=CHANGE).status_code == 409
        assert post(c, "/api/queue/a/retry").status_code == 409

    assert record(project, "a") == before


def test_queuing_checks_the_run_as_starting_it_does(project, commands, queues):
    c = client(project, commands, queues())
    (project / "runs" / "taken").mkdir(parents=True)

    assert post(c, "/api/queue", {"family": "detr"}).status_code == 400
    assert post(c, "/api/queue", {"family": "yolo", "name": "taken"}).status_code == 400
    assert c.get("/api/queue").json()["entries"] == []


def test_a_queued_runs_name_is_taken(project, commands, queues):
    busy = project / "runs" / "busy"
    busy.mkdir(parents=True)
    c = client(project, commands, queues())
    with hold(busy / "joda_train.lock", "joda train yolo cats -y", "busy"):
        post(c, "/api/queue", {"family": "yolo", "name": "a"})
        post(c, "/api/queue", {"family": "yolo"})

        assert post(c, "/api/queue", {"family": "yolo", "name": "a"}).status_code == 400
        assert names(c) == ["a", "001-yolo26m"]
        assert post(c, "/api/queue/pause").status_code == 204
    # Started from the dialog: not the queued run's name, nor its number.
    response = post(c, "/api/commands/train", {"family": "yolo", "name": "a"})
    assert response.status_code == 400
    response = post(c, "/api/commands/train", {"family": "yolo"})
    assert response.json()["run"] == "002-yolo26m"
    release(project, "002-yolo26m")


def test_the_queue_is_ordered_and_runs_removed(project, commands, queues):
    busy = project / "runs" / "busy"
    busy.mkdir(parents=True)
    c = client(project, commands, queues())
    with hold(busy / "joda_train.lock", "joda train yolo cats -y", "busy"):
        ids = [post(c, "/api/queue", {"family": "yolo", "name": name}).json()["id"] for name in "abc"]

        assert c.put("/api/queue/order", json={"ids": ids[::-1]}, headers=CHANGE).status_code == 204
        assert names(c) == ["c", "b", "a"]
        assert c.put("/api/queue/order", json={"ids": ids[:2]}, headers=CHANGE).status_code == 400
        assert c.delete(f"/api/queue/{ids[1]}", headers=CHANGE).status_code == 204
        assert names(c) == ["c", "a"]
        assert not (project / "runs" / "b").exists()  # it never trained, so nothing is kept
        assert not (project / "joda_log.jsonl").exists() or "delete-run" not in (project / "joda_log.jsonl").read_text()
        assert c.delete(f"/api/queue/{ids[1]}", headers=CHANGE).status_code == 409
        post(c, "/api/queue/pause")


def test_stopping_a_run_pauses_the_runs_that_wait(project, commands, queues):
    queue = queues()
    c = client(project, commands, queue)
    busy = project / "runs" / "busy"
    busy.mkdir(parents=True)
    with hold(busy / "joda_train.lock", "joda train yolo cats -y", "busy"):
        post(c, "/api/queue", {"family": "yolo", "name": "a"})
        assert c.get("/api/queue").json()["paused"] is False

        queue.run_stopped()

        assert c.get("/api/queue").json()["paused"] is True
