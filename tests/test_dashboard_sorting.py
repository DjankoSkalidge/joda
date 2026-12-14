"""Sort Boxes and Attribute changes held by joda serve itself, over the Dashboard (ADR 0050, as ADR 0041)."""

import json

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from joda.box import Box  # noqa: E402
from joda.dashboard.app import create_app  # noqa: E402
from joda.dashboard.sorting import HOLDER, Sorting  # noqa: E402
from joda.lock import POOL_LOCK_FILENAME, hold_pool, holder_of  # noqa: E402
from joda.pool import Pool  # noqa: E402
from joda.project import init_project  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
ORIGIN = f"http://127.0.0.1:{PORT}"
CHANGE = {"Origin": ORIGIN, "X-Joda": "1"}
START = {"label": "dog", "attribute": "size"}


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
    pool.add_attribute("dog", "size", ["big", "small"])
    return folder


@pytest.fixture
def sorting():
    made = Sorting()
    yield made
    made.close_all()


def client(project, sorting):
    app = create_app(project, TOKEN, PORT, page=project / "no-page", sorting=sorting)
    c = TestClient(app, base_url=ORIGIN)
    c.cookies.set(f"joda_token_{PORT}", TOKEN)
    return c


def post(c, path, body=None):
    return c.post(path, json={} if body is None else body, headers=CHANGE)


def close(c):
    return c.delete("/api/sort-boxes", headers={"X-Joda": "1", "Origin": ORIGIN})


def log_lines(project, event="sort-boxes"):
    path = project / "joda_log.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [line for line in lines if line["event"] == event]


def lock_holder(project):
    return holder_of(project / "pool" / POOL_LOCK_FILENAME)


def test_starting_shows_the_first_box_and_holds_the_pool_until_it_is_closed(project, sorting):
    c = client(project, sorting)

    response = post(c, "/api/sort-boxes", START)

    assert response.status_code == 201, response.text
    state = response.json()
    assert (state["label"], state["attribute"], state["position"], state["total"], state["image"]) == (
        "dog", "size", 1, 2, "001.jpg")
    assert [o["choice"] for o in state["options"]] == ["big", "small"]
    assert [b["label"] for b in state["others"]] == ["cat"]
    assert lock_holder(project).command == HOLDER
    assert c.get("/api/project").json()["pool"]["open_in"]["command"] == HOLDER
    assert c.get("/api/sort-boxes").json() == state

    counts = close(c).json()

    assert counts == {"sorted": 0, "deleted": 0, "skipped": 0}
    assert lock_holder(project) is None
    assert c.get("/api/sort-boxes").status_code == 404


def test_each_decision_is_saved_at_once_and_closing_writes_the_log_line(project, sorting):
    c = client(project, sorting)
    post(c, "/api/sort-boxes", START)

    state = post(c, "/api/sort-boxes/sort", {"position": 1, "option": 2}).json()

    assert state["position"] == 2 and state["summary"]["sorted"] == 1
    assert [b.values for b in Pool.open(project / "pool").annotation("001.jpg")] == [{"size": "small"}, {}]
    state = post(c, "/api/sort-boxes/delete", {"position": 2}).json()
    assert state["done"] and state["boxes_left"] == 0

    assert close(c).json() == {"sorted": 1, "deleted": 1, "skipped": 0}
    [line] = log_lines(project)
    assert {k: line[k] for k in ("dashboard", "label", "attribute", "sorted", "deleted", "left")} == {
        "dashboard": True, "label": "dog", "attribute": "size", "sorted": 1, "deleted": 1, "left": 0}
    # The command that does the same from a terminal (ADR 0047), not who held the Pool.
    assert line["command"] == f"joda sort-boxes --label=dog --attribute=size -- {project / 'pool'}"


def test_skip_and_back(project, sorting):
    c = client(project, sorting)
    post(c, "/api/sort-boxes", START)

    assert post(c, "/api/sort-boxes/skip", {"position": 1}).json()["position"] == 2
    state = post(c, "/api/sort-boxes/back", {"position": 2}).json()

    assert state["position"] == 1 and state["summary"]["skipped"] == 0 and not state["can_go_back"]


@pytest.mark.parametrize("path, body, status", [
    ("/api/sort-boxes/sort", {"position": 2, "option": 1}, 409),  # a second tap: the session is at 1
    ("/api/sort-boxes/sort", {"position": 1, "option": 3}, 400),  # there are 2 options
    ("/api/sort-boxes/back", {"position": 1}, 409),  # nothing to go back to
])
def test_a_change_the_session_cannot_take_is_refused(project, sorting, path, body, status):
    c = client(project, sorting)
    post(c, "/api/sort-boxes", START)

    response = post(c, path, body)

    assert response.status_code == status, response.text
    assert c.get("/api/sort-boxes").json()["position"] == 1


def test_images_are_asked_for_by_position(project, sorting):
    c = client(project, sorting)
    post(c, "/api/sort-boxes", START)

    image = c.get("/api/sort-boxes/images/2")

    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    assert c.get("/api/sort-boxes/images/3").status_code == 404


def test_only_one_is_open_at_a_time(project, sorting):
    c = client(project, sorting)
    post(c, "/api/sort-boxes", START)

    response = post(c, "/api/sort-boxes", START)

    assert response.status_code == 409
    assert "open already" in response.json()["detail"]


@pytest.mark.parametrize("body", [
    {"label": "dog", "attribute": "colour"},  # no such Attribute
    {"label": "cat", "attribute": "size"},  # cat has none
])
def test_sorting_that_cannot_start_is_refused_and_lets_go_of_the_pool(project, sorting, body):
    c = client(project, sorting)

    response = post(c, "/api/sort-boxes", body)

    assert response.status_code == 409, response.text
    assert lock_holder(project) is None
    assert c.get("/api/sort-boxes").status_code == 404


def test_it_is_refused_while_a_command_has_the_pool(project, sorting):
    with hold_pool(project / "pool", "joda annotate"):
        response = post(client(project, sorting), "/api/sort-boxes", START)

    assert response.status_code == 409
    assert "joda annotate" in response.json()["detail"]


def test_closing_without_a_change_writes_no_log_line(project, sorting):
    c = client(project, sorting)

    assert post(c, "/api/sort-boxes", START).status_code == 201
    close(c)

    assert log_lines(project) == []


def test_when_joda_serve_stops_it_is_closed_and_logged(project, sorting):
    c = client(project, sorting)
    post(c, "/api/sort-boxes", START)
    post(c, "/api/sort-boxes/sort", {"position": 1, "option": 1})

    sorting.close_all()

    assert lock_holder(project) is None
    assert [line["sorted"] for line in log_lines(project)] == [1]
    assert close(c).status_code == 404


# --- changing Attributes (ADR 0050) ----------------------------------------------------------------

def test_an_attribute_is_changed_and_logged(project, sorting):
    c = client(project, sorting)
    Pool.open(project / "pool").add_attribute("cat", "pose", ["sitting", "lying"])
    assert post(c, "/api/attributes", {"action": "add-choice", "label": "dog", "attribute": "size",
                                       "choice": "medium"}).json() == {"boxes": 0}
    pool = Pool.open(project / "pool")
    pool.replace_box("002.jpg", Box("dog", 0.4, 0.4, 0.2, 0.2), Box("dog", 0.4, 0.4, 0.2, 0.2, (("size", "big"),)))

    response = post(c, "/api/attributes", {"action": "remove-choice", "label": "dog", "attribute": "size",
                                           "choice": "big"})

    assert response.json() == {"boxes": 1}
    assert Pool.open(project / "pool").attribute("dog", "size").choices == ("small", "medium")
    line = log_lines(project, "attribute")[-1]
    assert {k: line[k] for k in ("action", "dashboard", "label", "attribute", "choice", "boxes")} == {
        "action": "remove-choice", "dashboard": True, "label": "dog", "attribute": "size", "choice": "big", "boxes": 1}
    assert line["command"] == (f"joda attribute remove-choice --label=dog --name=size --choice=big -y -- "
                               f"{project / 'pool'}")
    summary = c.get("/api/project").json()["pool"]
    dog = next(count for count in summary["label_counts"] if count["label"] == "dog")
    assert dog["attributes"] == [{"name": "size", "unset": 2, "choices": [{"choice": "small", "boxes": 0},
                                                                          {"choice": "medium", "boxes": 0}]}]


@pytest.mark.parametrize("body", [
    {"action": "add", "label": "dog", "attribute": "size", "choices": ["a", "b"]},  # it has one
    {"action": "add", "label": "dog", "attribute": "age", "choices": ["old"]},  # too few
    {"action": "rename", "label": "dog", "attribute": "size"},  # no new name
])
def test_a_change_that_cannot_be_made_is_refused(project, sorting, body):
    response = post(client(project, sorting), "/api/attributes", body)
    assert response.status_code == 400, response.text
    assert lock_holder(project) is None


def test_a_change_is_refused_while_a_command_has_the_pool(project, sorting):
    with hold_pool(project / "pool", "joda annotate"):
        response = post(client(project, sorting), "/api/attributes",
                        {"action": "delete", "label": "dog", "attribute": "size"})
    assert response.status_code == 409


def test_the_sort_nudge_counts_every_unset_value(project, sorting):
    nudges = client(project, sorting).get("/api/nudge").json()
    assert nudges["sort"] == {"boxes_left": 2}
