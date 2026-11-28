"""The Project log (ADR 0016): annotate and add-to-pool append an event to jdas_log.jsonl when they end."""

import json
import zlib

import numpy as np
import pytest
from conftest import make_image
from PIL import Image

from jdas.add_to_pool import tool
from jdas.box import Box
from jdas.cli import main
from jdas.pool import Pool
from jdas.project import init_project
from jdas.project_log import LOG_FILENAME, append_event, read_events


def noise(path, seed):
    """A detailed picture, so add-to-pool keeps it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (400, 400, 3), dtype=np.uint8)).save(path)


def photos(folder, number):
    for index in range(number):
        noise(folder / f"p{index}.png", zlib.crc32(f"{folder}/{index}".encode()))
    return folder


def project(tmp_path, images=()):
    folder = tmp_path / "cats"
    init_project(folder, ["cat", "dog"])
    for name in images:
        make_image(folder / "pool", name)
    return folder


def events(folder):
    return read_events(folder)


# --- add-to-pool ------------------------------------------------------------------------------


def test_add_to_pool_logs_what_it_added(tmp_path):
    folder = project(tmp_path)
    source = photos(tmp_path / "photos", 3)

    tool.add_to_pool(source, folder / "pool", count=5, seed=7, command="jdas add-to-pool photos cats --count 5")

    [event] = events(folder)
    assert event["event"] == "add-to-pool"
    assert event | {"started": None, "ended": None} == {
        "event": "add-to-pool", "started": None, "ended": None, "command": "jdas add-to-pool photos cats --count 5",
        "source": str(source.resolve()), "wanted": 5, "written": 3, "seed": 7,
    }
    assert event["started"] <= event["ended"]


def test_add_to_pool_that_stops_logs_what_it_wrote_by_then_and_why(tmp_path, monkeypatch):
    folder = project(tmp_path)
    source = photos(tmp_path / "photos", 4)
    real_take = tool._Picker._take
    taken = []

    def take_then_stop(self, item):
        if len(taken) == 2:
            raise KeyboardInterrupt
        taken.append(item)
        return real_take(self, item)

    monkeypatch.setattr(tool._Picker, "_take", take_then_stop)
    with pytest.raises(KeyboardInterrupt):
        tool.add_to_pool(source, folder / "pool", count=4, seed=1)

    [event] = events(folder)
    assert event["written"] == 2 and event["wanted"] == 4
    assert event["error"] == "KeyboardInterrupt"


def test_a_pool_outside_a_project_has_no_log(tmp_path):
    pool = tmp_path / "old-pool"
    pool.mkdir()
    Pool.create(pool, ["cat"], {})

    tool.add_to_pool(photos(tmp_path / "photos", 2), pool, count=2)

    assert not (tmp_path / LOG_FILENAME).exists()
    assert not (pool / LOG_FILENAME).exists()


# --- annotate -----------------------------------------------------------------------------


def annotate(argv, work):
    """Run annotate with a stand-in window that does `work` to the session."""
    return main(["annotate", *argv], ui=work)


def test_annotate_logs_what_the_session_did(tmp_path):
    folder = project(tmp_path, ["a.jpg", "b.jpg", "c.jpg", "d.jpg"])

    def work(session):
        session.boxes = [Box("cat", .5, .5, .2, .2)]
        session.save_next()
        session.save_next()  # no Boxes: a Background image
        session.skip()
        session.discard()

    annotate([str(folder)], work)

    [event] = events(folder)
    assert event["event"] == "annotate"
    assert (event["annotated"], event["background"], event["skipped"], event["discarded"]) == (1, 1, 1, 1)
    assert event["added_labels"] == []
    assert event["command"].startswith("jdas annotate")


def test_annotate_logs_even_when_the_window_ends_in_an_error(tmp_path):
    folder = project(tmp_path, ["a.jpg", "b.jpg"])

    def work(session):
        session.save_next()
        raise RuntimeError("the window broke")

    with pytest.raises(RuntimeError):
        annotate([str(folder)], work)

    assert events(folder)[0]["background"] == 1


def test_a_session_that_changed_nothing_is_not_logged(tmp_path):
    folder = project(tmp_path, ["a.jpg"])

    annotate([str(folder)], lambda session: session.skip())
    annotate([str(folder)], lambda session: None)

    assert events(folder) == []


def test_adding_a_label_is_logged_with_the_label(tmp_path):
    folder = project(tmp_path, ["a.jpg"])
    annotate([str(folder)], lambda session: session.save_next())

    annotate([str(folder), "--labels", "cat,dog,bird"], lambda session: None)

    assert [e["added_labels"] for e in events(folder)] == [[], ["bird"]]


# --- reading ------------------------------------------------------------------------------


def test_reading_skips_lines_it_cannot_read(tmp_path):
    folder = project(tmp_path)
    append_event(folder / "pool", {"event": "annotate", "annotated": 3})
    with open(folder / LOG_FILENAME, "a") as log:
        log.write("not json\n[1, 2]\n")
    append_event(folder / "pool", {"event": "add-to-pool", "written": 5})
    with open(folder / LOG_FILENAME, "a") as log:
        log.write('{"event": "annotate", "annot')  # still being written

    assert events(folder) == [{"event": "annotate", "annotated": 3}, {"event": "add-to-pool", "written": 5}]


def test_a_log_that_cannot_be_written_is_only_a_warning(tmp_path, caplog):
    folder = project(tmp_path)
    (folder / LOG_FILENAME).mkdir()  # in the way

    append_event(folder / "pool", {"event": "annotate"})

    assert "could not write to the Project log" in caplog.text


def test_the_dashboard_serves_the_log_with_wrong_fields_left_empty(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jdas.dashboard.app import create_app

    folder = project(tmp_path)
    append_event(folder / "pool", {"event": "add-to-pool", "started": "2026-11-21T10:00:00", "written": 5,
                                   "wanted": "lots", "seed": True})
    append_event(folder / "pool", {"event": "rename-label"})  # not one the log knows
    append_event(folder / "pool", {"event": "annotate", "annotated": 2, "added_labels": ["bird", 3]})
    c = TestClient(create_app(folder, "t", 8359), base_url="http://127.0.0.1:8359")
    c.cookies.set("jdas_token_8359", "t")

    log = c.get("/api/log").json()

    assert [e["event"] for e in log] == ["add-to-pool", "annotate"]
    assert (log[0]["written"], log[0]["wanted"], log[0]["seed"]) == (5, None, None)
    assert log[1]["added_labels"] == ["bird"]
    assert json.dumps(log)  # plain JSON all the way


def test_the_dashboard_reads_lines_written_before_lost_was_renamed_discarded(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jdas.dashboard.app import create_app

    folder = project(tmp_path)
    append_event(folder / "pool", {"event": "annotate", "annotated": 2, "lost": 3, "added_labels": []})
    append_event(folder / "pool", {"event": "annotate", "annotated": 1, "discarded": 4, "added_labels": []})
    c = TestClient(create_app(folder, "t", 8359), base_url="http://127.0.0.1:8359")
    c.cookies.set("jdas_token_8359", "t")

    assert [e["discarded"] for e in c.get("/api/log").json()] == [3, 4]


def test_the_dashboard_reads_lines_written_before_negative_was_renamed_background(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jdas.dashboard.app import create_app

    folder = project(tmp_path)
    append_event(folder / "pool", {"event": "annotate", "annotated": 2, "negative": 3, "added_labels": []})
    append_event(folder / "pool", {"event": "annotate", "annotated": 1, "background": 4, "added_labels": []})
    c = TestClient(create_app(folder, "t", 8359), base_url="http://127.0.0.1:8359")
    c.cookies.set("jdas_token_8359", "t")

    assert [e["background"] for e in c.get("/api/log").json()] == [3, 4]


def test_annotate_logs_the_labels_a_session_checked(tmp_path):
    folder = project(tmp_path, ["a.jpg", "b.jpg"])
    annotate([str(folder)], lambda session: session.save_next())

    annotate([str(folder), "--labels", "cat,dog,bird", "--only-labels", "bird"], lambda session: session.save_next())

    assert [e["checked_labels"] for e in events(folder)] == [None, ["bird"]]  # None: every Label


# --- reshuffle, Training runs and deleting them (ADR 0038) -------------------------------------


def a_project_to_train(tmp_path):
    from helpers import a_pool

    pool = a_pool(tmp_path)
    (tmp_path / "jdas_project.json").write_text("{}\n")
    return pool


def dashboard_log(folder):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jdas.dashboard.app import create_app

    c = TestClient(create_app(folder, "t", 8359), base_url="http://127.0.0.1:8359")
    c.cookies.set("jdas_token_8359", "t")
    return c.get("/api/log").json()


def test_train_logs_a_line_when_it_starts_and_one_when_it_ends(tmp_path):
    from helpers import run

    pool = a_project_to_train(tmp_path)

    code, _, _ = run(["yolo", str(pool), "--seed", "1", "--note", "first try", "-y"])

    assert code == 0
    started, ended = events(tmp_path)
    assert (started["event"], ended["event"]) == ("train-started", "train")
    assert started["run"] == ended["run"] == "001-yolo26m"
    assert started["started"] == ended["started"] and ended["ended"]
    assert (ended["state"], ended["note"], ended["family"]) == ("finished", "first try", "yolo")
    assert ended["split"] == "test" and ended["map50_95"] == pytest.approx(1.0)
    assert ended["command"].startswith("jdas train")


def test_the_dashboard_serves_a_run_as_one_event(tmp_path):
    from helpers import run

    pool = a_project_to_train(tmp_path)
    run(["yolo", str(pool), "--seed", "1", "-y"])

    [event] = dashboard_log(tmp_path)

    assert (event["event"], event["run"], event["state"]) == ("train", "001-yolo26m", "finished")
    assert event["map50_95"] == pytest.approx(1.0)


def test_a_failed_run_logs_why(tmp_path):
    from helpers import FakeTrainer, run

    pool = a_project_to_train(tmp_path)

    run(["yolo", str(pool), "--seed", "1", "-y"], trainer=FakeTrainer(exit_code=1))

    ended = events(tmp_path)[-1]
    assert (ended["event"], ended["state"]) == ("train", "failed")
    assert "training failed" in ended["error"]


def test_a_run_in_another_runs_folder_is_not_logged(tmp_path):
    from helpers import run

    pool = a_project_to_train(tmp_path)

    run(["yolo", str(pool), str(tmp_path / "elsewhere"), "--seed", "1", "-y"])

    assert events(tmp_path) == []


def test_a_run_that_started_and_never_ended_is_running_while_its_lock_is_held_and_crashed_after(tmp_path):
    from jdas.lock import hold

    folder = project(tmp_path)
    run_dir = folder / "runs" / "001-yolo26m"
    run_dir.mkdir(parents=True)
    append_event(folder / "pool", {"event": "train-started", "run": "001-yolo26m", "started": "2026-11-28T10:00:00"})

    with hold(run_dir / "jdas_train.lock", "jdas train", "{holder}"):
        [running] = dashboard_log(folder)
    [crashed] = dashboard_log(folder)

    assert (running["event"], running["state"], running["ended"]) == ("train", "running", None)
    assert crashed["state"] == "crashed"


def test_the_dashboard_serves_a_reshuffle_and_reads_one_written_before_it_had_started(tmp_path):
    folder = project(tmp_path)
    append_event(folder / "pool", {"event": "reshuffle", "date": "2026-11-20T10:00:00", "draw": 2, "into": 10,
                                   "out_of": 9})

    [event] = dashboard_log(folder)

    assert (event["event"], event["started"], event["draw"], event["into"], event["out_of"]) == (
        "reshuffle", "2026-11-20T10:00:00", 2, 10, 9)
