"""Sort Boxes held by jdas serve itself, shown over the Dashboard (ADR 0046, as ADR 0041)."""

import json

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from jdas.box import Box  # noqa: E402
from jdas.dashboard.app import create_app  # noqa: E402
from jdas.dashboard.label_splitting import HOLDER, LabelSplitting  # noqa: E402
from jdas.lock import POOL_LOCK_FILENAME, hold_pool, holder_of  # noqa: E402
from jdas.pool import Pool  # noqa: E402
from jdas.project import init_project  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
ORIGIN = f"http://127.0.0.1:{PORT}"
CHANGE = {"Origin": ORIGIN, "X-Jdas": "1"}
START = {"action": "start", "label": "dog", "into": ["big", "small"]}


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "pets"
    init_project(folder, ["cat", "dog", "bird"])
    for name in ["001.jpg", "002.jpg", "003.jpg"]:
        make_image(folder / "pool", name)
    pool = Pool.open(folder / "pool")
    pool.save_annotation("001.jpg", [Box("dog", 0.5, 0.5, 0.2, 0.2), Box("cat", 0.2, 0.2, 0.1, 0.1)])
    pool.save_annotation("002.jpg", [Box("dog", 0.4, 0.4, 0.2, 0.2)])
    pool.save_annotation("003.jpg", [])
    return folder


@pytest.fixture
def label_splitting():
    made = LabelSplitting()
    yield made
    made.close_all()


def client(project, label_splitting):
    app = create_app(project, TOKEN, PORT, page=project / "no-page", label_splitting=label_splitting)
    c = TestClient(app, base_url=ORIGIN)
    c.cookies.set(f"jdas_token_{PORT}", TOKEN)
    return c


def post(c, path, body=None):
    return c.post(path, json={} if body is None else body, headers=CHANGE)


def close(c):
    return c.delete("/api/label-split", headers={"X-Jdas": "1", "Origin": ORIGIN})


def log_lines(project):
    path = project / "jdas_log.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [line for line in lines if line["event"] == "split-label"]


def lock_holder(project):
    return holder_of(project / "pool" / POOL_LOCK_FILENAME)


def test_starting_shows_the_first_box_and_holds_the_pool_until_it_is_closed(project, label_splitting):
    c = client(project, label_splitting)

    response = post(c, "/api/label-split", START)

    assert response.status_code == 201, response.text
    state = response.json()
    assert (state["old"], state["position"], state["total"], state["image"]) == ("dog", 1, 2, "001.jpg")
    assert [o["label"] for o in state["options"]] == ["big", "small"]
    assert [b["label"] for b in state["others"]] == ["cat"]
    assert lock_holder(project).command == HOLDER
    assert c.get("/api/project").json()["pool"]["open_in"]["command"] == HOLDER
    assert c.get("/api/label-split").json() == state

    counts = close(c).json()

    assert counts == {"sorted": 0, "deleted": 0, "skipped": 0}
    assert lock_holder(project) is None
    assert c.get("/api/label-split").status_code == 404


def test_each_decision_is_saved_at_once_and_closing_writes_the_log_line(project, label_splitting):
    c = client(project, label_splitting)
    post(c, "/api/label-split", START)

    state = post(c, "/api/label-split/sort", {"position": 1, "option": 2}).json()

    assert state["position"] == 2 and state["summary"]["sorted"] == 1
    assert [b.label for b in Pool.open(project / "pool").annotation("001.jpg")] == ["small", "cat"]
    state = post(c, "/api/label-split/delete", {"position": 2}).json()
    assert state["finished"] and state["done"] and not state["can_go_back"]
    assert "dog" not in Pool.open(project / "pool").labels

    assert close(c).json() == {"sorted": 1, "deleted": 1, "skipped": 0}
    [line] = log_lines(project)
    assert {k: line[k] for k in ("action", "dashboard", "old", "new", "sorted", "deleted", "finished")} == {
        "action": "start", "dashboard": True, "old": "dog", "new": ["big", "small"], "sorted": 1, "deleted": 1,
        "finished": True}
    # The command that does the same from a terminal (ADR 0047), not who held the Pool.
    assert line["command"] == f"jdas split-label --label=dog --into=big,small -- {project / 'pool'}"


def test_skip_and_back(project, label_splitting):
    c = client(project, label_splitting)
    post(c, "/api/label-split", START)

    assert post(c, "/api/label-split/skip", {"position": 1}).json()["position"] == 2
    state = post(c, "/api/label-split/back", {"position": 2}).json()

    assert state["position"] == 1 and state["summary"]["skipped"] == 0 and not state["can_go_back"]


@pytest.mark.parametrize("path, body, status", [
    ("/api/label-split/sort", {"position": 2, "option": 1}, 409),  # a second tap: the session is at 1
    ("/api/label-split/sort", {"position": 1, "option": 3}, 400),  # there are 2 options
    ("/api/label-split/back", {"position": 1}, 409),  # nothing to go back to
])
def test_a_change_the_session_cannot_take_is_refused(project, label_splitting, path, body, status):
    c = client(project, label_splitting)
    post(c, "/api/label-split", START)

    response = post(c, path, body)

    assert response.status_code == status, response.text
    assert c.get("/api/label-split").json()["position"] == 1


def test_images_are_asked_for_by_position(project, label_splitting):
    c = client(project, label_splitting)
    post(c, "/api/label-split", START)

    image = c.get("/api/label-split/images/2")

    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    assert c.get("/api/label-split/images/3").status_code == 404


def test_only_one_is_open_at_a_time(project, label_splitting):
    c = client(project, label_splitting)
    post(c, "/api/label-split", START)

    response = post(c, "/api/label-split", {"action": "continue"})

    assert response.status_code == 409
    assert "open already" in response.json()["detail"]


@pytest.mark.parametrize("body, status", [
    ({"action": "start", "label": "dog", "into": ["big"]}, 400),
    ({"action": "start", "label": "dog", "into": ["cat", "small"]}, 400),
    ({"action": "start", "label": "bird", "into": ["a", "b"]}, 409),  # no bird Box
    ({"action": "continue"}, 409),  # no split in progress
])
def test_a_split_that_cannot_start_is_refused_and_lets_go_of_the_pool(project, label_splitting, body, status):
    c = client(project, label_splitting)

    response = post(c, "/api/label-split", body)

    assert response.status_code == status, response.text
    assert lock_holder(project) is None
    assert c.get("/api/label-split").status_code == 404


def test_it_is_refused_while_a_command_has_the_pool(project, label_splitting):
    with hold_pool(project / "pool", "jdas annotate"):
        response = post(client(project, label_splitting), "/api/label-split", START)

    assert response.status_code == 409
    assert "jdas annotate" in response.json()["detail"]


def test_continuing_without_a_change_writes_no_log_line(project, label_splitting):
    Pool.open(project / "pool").start_label_split("dog", ["big", "small"])
    c = client(project, label_splitting)

    assert post(c, "/api/label-split", {"action": "continue"}).status_code == 201
    close(c)

    assert log_lines(project) == []


def test_when_jdas_serve_stops_it_is_closed_and_logged(project, label_splitting):
    c = client(project, label_splitting)
    post(c, "/api/label-split", START)
    post(c, "/api/label-split/sort", {"position": 1, "option": 1})

    label_splitting.close_all()

    assert lock_holder(project) is None
    assert [line["sorted"] for line in log_lines(project)] == [1]
    assert close(c).status_code == 404
