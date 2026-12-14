"""The Train queue (ADR 0052): runs that jdas serve starts one after the other.

The runs are started for real, as processes, of a fake `jdas train` that makes its run's
folder and holds its lock until the test lets it finish.
"""

import json
import sys
import time

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from jdas.dashboard.app import create_app  # noqa: E402
from jdas.dashboard.commands import Commands  # noqa: E402
from jdas.dashboard.train_queue import QUEUE_FILENAME, Queue  # noqa: E402
from jdas.lock import hold  # noqa: E402
from jdas.project import init_project  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
ORIGIN = f"http://127.0.0.1:{PORT}"
CHANGE = {"Origin": ORIGIN, "X-Jdas": "1"}

# `jdas train FAMILY --name=NAME ... -- PROJECT`: holds the run's lock until PROJECT/release-NAME
# appears. With --note=fail it refuses before it makes the run's folder, as train does when busy.
FAKE_JDAS = """
import pathlib, sys, time
from jdas.lock import hold
args = sys.argv[1:]
print(" ".join(args), file=sys.stderr)
if "--note=fail" in args:
    print("jdas: error: it failed", file=sys.stderr)
    sys.exit(1)
name = next(a for a in args if a.startswith("--name="))[len("--name="):]
project = pathlib.Path(args[-1])
run = project / "runs" / name
run.mkdir(parents=True)
with hold(run / "jdas_train.lock", "jdas train", "busy"):
    for _ in range(400):
        if (project / f"release-{name}").exists():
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
    fake = tmp_path / "fake_jdas.py"  # not jdas.py, which would be imported as jdas
    fake.write_text(FAKE_JDAS)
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
    c.cookies.set(f"jdas_token_{PORT}", TOKEN)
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
    assert not (project / "runs" / "003-yolo26m").exists()  # it waits for the first

    release(project, "002-yolo26m")
    until(lambda: c.get("/api/queue").json()["running"] == "003-yolo26m")
    assert names(c) == []
    assert not (project / QUEUE_FILENAME).exists()
    started = [command for command in c.get("/api/commands").json() if command["command"] == "train"]
    assert [command["run"] for command in started] == ["002-yolo26m", "003-yolo26m"]
    assert "--note=second" in started[1]["args"]

    release(project, "003-yolo26m")
    until(lambda: c.get("/api/queue").json()["running"] is None)


def test_a_run_waits_for_one_started_elsewhere(project, commands, queues):
    c = client(project, commands, queues())
    busy = project / "runs" / "001-yolo26m"
    busy.mkdir(parents=True)

    with hold(busy / "jdas_train.lock", "jdas train yolo cats -y", "busy"):
        assert post(c, "/api/queue", {"family": "yolo"}).status_code == 201
        time.sleep(0.3)
        assert c.get("/api/queue").json()["running"] is None
    until(lambda: c.get("/api/queue").json()["running"] == "002-yolo26m")


def test_the_queue_is_kept_and_comes_back_paused(project, commands, queues):
    busy = project / "runs" / "busy"
    busy.mkdir(parents=True)
    with hold(busy / "jdas_train.lock", "jdas train yolo cats -y", "busy"):
        first = queues()
        c = client(project, commands, first)
        post(c, "/api/queue", {"family": "yolo", "name": "a"})
        post(c, "/api/queue", {"family": "yolo", "name": "b"})
        saved = json.loads((project / QUEUE_FILENAME).read_text())
        assert [entry["name"] for entry in saved["entries"]] == ["a", "b"]
        first.close()  # as jdas serve does when it ends

        again = client(project, commands, queues())  # as jdas serve started again
        state = again.get("/api/queue").json()
    assert state["paused"] is True
    assert [entry["name"] for entry in state["entries"]] == ["a", "b"]
    time.sleep(0.3)
    assert not (project / "runs" / "a").exists()  # paused: the lock was let go, yet nothing starts

    assert post(again, "/api/queue/resume").status_code == 204
    until(lambda: (project / "runs" / "a").exists())


def test_a_run_refused_when_its_turn_comes_is_passed_over(project, commands, queues):
    busy = project / "runs" / "busy"
    busy.mkdir(parents=True)
    c = client(project, commands, queues())
    with hold(busy / "jdas_train.lock", "jdas train yolo cats -y", "busy"):
        post(c, "/api/queue", {"family": "yolo", "name": "a"})
        post(c, "/api/queue", {"family": "yolo", "name": "b"})
        (project / "runs" / "a").mkdir()  # made since it was queued

    until(lambda: c.get("/api/queue").json()["running"] == "b")
    [refused] = c.get("/api/queue").json()["entries"]
    assert refused["name"] == "a"
    assert "already" in refused["refused"]

    (project / "runs" / "a").rmdir()
    release(project, "b")
    assert post(c, f"/api/queue/{refused['id']}/retry").status_code == 204
    until(lambda: c.get("/api/queue").json()["running"] == "a")


def test_a_run_whose_train_fails_before_it_starts_is_refused_with_its_error(project, commands, queues):
    c = client(project, commands, queues())

    post(c, "/api/queue", {"family": "yolo", "name": "a", "note": "fail"})

    until(lambda: any(e["refused"] for e in c.get("/api/queue").json()["entries"]))
    state = c.get("/api/queue").json()
    assert state["running"] is None
    assert state["entries"][0]["refused"] == "jdas: error: it failed"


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
    with hold(busy / "jdas_train.lock", "jdas train yolo cats -y", "busy"):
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
    with hold(busy / "jdas_train.lock", "jdas train yolo cats -y", "busy"):
        ids = [post(c, "/api/queue", {"family": "yolo", "name": name}).json()["id"] for name in "abc"]

        assert c.put("/api/queue/order", json={"ids": ids[::-1]}, headers=CHANGE).status_code == 204
        assert names(c) == ["c", "b", "a"]
        assert c.put("/api/queue/order", json={"ids": ids[:2]}, headers=CHANGE).status_code == 400
        assert c.delete(f"/api/queue/{ids[1]}", headers=CHANGE).status_code == 204
        assert names(c) == ["c", "a"]
        assert c.delete(f"/api/queue/{ids[1]}", headers=CHANGE).status_code == 409
        post(c, "/api/queue/pause")


def test_stopping_a_run_pauses_the_runs_that_wait(project, commands, queues):
    queue = queues()
    c = client(project, commands, queue)
    busy = project / "runs" / "busy"
    busy.mkdir(parents=True)
    with hold(busy / "jdas_train.lock", "jdas train yolo cats -y", "busy"):
        post(c, "/api/queue", {"family": "yolo", "name": "a"})
        assert c.get("/api/queue").json()["paused"] is False

        queue.run_stopped()

        assert c.get("/api/queue").json()["paused"] is True
