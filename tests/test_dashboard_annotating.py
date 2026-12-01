"""Annotate held by jdas serve itself, shown over the Dashboard (ADR 0047), as Sort Boxes is."""

import json

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from jdas.box import Box  # noqa: E402
from jdas.dashboard.annotating import HOLDER, Annotating  # noqa: E402
from jdas.dashboard.app import create_app  # noqa: E402
from jdas.dashboard.label_splitting import LabelSplitting  # noqa: E402
from jdas.lock import POOL_LOCK_FILENAME, hold_pool, holder_of  # noqa: E402
from jdas.pool import Pool  # noqa: E402
from jdas.project import init_project  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
ORIGIN = f"http://127.0.0.1:{PORT}"
CHANGE = {"Origin": ORIGIN, "X-Jdas": "1"}
DOG = {"label": "dog", "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2}


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "pets"
    init_project(folder, ["cat", "dog"])
    for name in ["001.jpg", "002.jpg", "003.jpg"]:
        make_image(folder / "pool", name)
    Pool.open(folder / "pool").save_annotation("001.jpg", [Box("cat", 0.2, 0.2, 0.1, 0.1)])
    return folder


@pytest.fixture
def annotating():
    made = Annotating(load_model=lambda model, score: pytest.fail("no model is loaded without Suggestions"))
    yield made
    made.close_all()


def client(project, annotating, label_splitting=None):
    app = create_app(project, TOKEN, PORT, page=project / "no-page", annotating=annotating,
                     label_splitting=label_splitting)
    c = TestClient(app, base_url=ORIGIN)
    c.cookies.set(f"jdas_token_{PORT}", TOKEN)
    return c


def post(c, path, body=None):
    return c.post(path, json={} if body is None else body, headers=CHANGE)


def close(c):
    return c.delete("/api/annotate", headers={"X-Jdas": "1", "Origin": ORIGIN})


def log_lines(project):
    path = project / "jdas_log.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [line for line in lines if line["event"] == "annotate"]


def lock_holder(project):
    return holder_of(project / "pool" / POOL_LOCK_FILENAME)


def test_opening_shows_the_first_image_and_holds_the_pool_until_it_is_closed(project, annotating):
    c = client(project, annotating)

    response = post(c, "/api/annotate")

    assert response.status_code == 201, response.text
    state = response.json()
    assert (state["position"], state["total"], state["image"]["name"]) == (1, 2, "002.jpg")
    assert [label["name"] for label in state["labels"]] == ["cat", "dog"]
    assert lock_holder(project).command == HOLDER
    assert c.get("/api/project").json()["pool"]["open_in"]["command"] == HOLDER
    assert c.get("/api/annotate").json() == state

    counts = close(c).json()

    assert counts == {"annotated": 0, "background": 0, "skipped": 0, "discarded": 0, "suggested": 0, "kept": 0}
    assert lock_holder(project) is None
    assert c.get("/api/annotate").status_code == 404
    assert log_lines(project) == []  # it changed nothing


def test_save_skip_discard_and_previous(project, annotating):
    c = client(project, annotating)
    post(c, "/api/annotate")

    state = post(c, "/api/annotate/save", {"position": 1, "boxes": [DOG]}).json()

    assert state["position"] == 2 and state["summary"]["annotated"] == 1
    assert Pool.open(project / "pool").annotation("002.jpg") == [Box("dog", 0.5, 0.5, 0.2, 0.2)]
    state = post(c, "/api/annotate/previous", {"position": 2}).json()
    assert state["position"] == 1 and state["boxes"] == [{**DOG, "suggested": False}]
    assert post(c, "/api/annotate/skip", {"position": 1}).json()["position"] == 2
    state = post(c, "/api/annotate/discard", {"position": 2}).json()
    assert state["done"] and state["summary"]["discarded"] == 1
    assert Pool.open(project / "pool").is_discarded("003.jpg")


def test_closing_writes_the_log_line_as_annotate_does(project, annotating):
    c = client(project, annotating)
    post(c, "/api/annotate", {"add_labels": ["bird"], "only_labels": ["bird"]})
    post(c, "/api/annotate/save", {"position": 1, "boxes": []})

    assert close(c).json()["background"] == 1
    [line] = log_lines(project)
    assert {k: line[k] for k in ("dashboard", "background", "added_labels", "checked_labels")} == {
        "dashboard": True, "background": 1, "added_labels": ["bird"], "checked_labels": ["bird"]}
    # The command that does the same from a terminal (ADR 0047), not who held the Pool.
    assert line["command"] == f"jdas annotate --labels=cat,dog,bird --only-labels=bird -- {project / 'pool'}"
    assert c.get("/api/log").json()[-1]["dashboard"] is True
    assert Pool.open(project / "pool").labels == ["cat", "dog", "bird"]


@pytest.mark.parametrize("path, body, status", [
    ("/api/annotate/save", {"position": 2, "boxes": []}, 409),  # a second tap: the session is at 1
    ("/api/annotate/save", {"position": 1, "boxes": [{**DOG, "label": "fox"}]}, 400),  # not a Label it checks
    ("/api/annotate/save", {"position": 1, "boxes": [{**DOG, "cx": 0.95}]}, 400),  # past the image's edge
    ("/api/annotate/previous", {"position": 1}, 409),  # the first image
])
def test_a_change_the_session_cannot_take_is_refused(project, annotating, path, body, status):
    c = client(project, annotating)
    post(c, "/api/annotate")

    response = post(c, path, body)

    assert response.status_code == status, response.text
    assert c.get("/api/annotate").json()["position"] == 1


def test_images_are_asked_for_by_position(project, annotating):
    c = client(project, annotating)
    post(c, "/api/annotate")

    image = c.get("/api/annotate/images/2")

    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    assert c.get("/api/annotate/images/3").status_code == 404


@pytest.mark.parametrize("body, status, says", [
    ({"only_labels": ["fox"]}, 400, "not in the Label set"),
    ({"add_labels": ["cat"]}, 400, "in the Label set already"),
    ({"redo": ["-x"]}, 400, "not an image name"),
    ({"suggest_from": "001-yolo26m"}, 409, "no ONNX model"),
])
def test_what_annotate_refuses_is_refused_and_lets_go_of_the_pool(project, annotating, body, status, says):
    run = project / "runs" / "001-yolo26m"
    run.mkdir(parents=True)
    (run / "jdas_train.json").write_text("{}")

    response = post(client(project, annotating), "/api/annotate", body)

    assert response.status_code == status, response.text
    assert says in response.json()["detail"]
    assert lock_holder(project) is None


def test_nothing_to_annotate_is_refused(project, annotating):
    pool = Pool.open(project / "pool")
    for name in ["002.jpg", "003.jpg"]:
        pool.save_annotation(name, [])

    response = post(client(project, annotating), "/api/annotate")

    assert response.status_code == 409 and "Nothing to annotate" in response.json()["detail"]
    assert lock_holder(project) is None


def test_the_old_label_of_a_split_is_refused(project, annotating):
    Pool.open(project / "pool").start_label_split("cat", ["kitten", "tomcat"])

    response = post(client(project, annotating), "/api/annotate", {"only_labels": ["cat"]})

    assert response.status_code == 409 and "being split" in response.json()["detail"]
    assert lock_holder(project) is None


def test_only_one_is_open_at_a_time_and_sort_boxes_waits_for_it(project, annotating):
    label_splitting = LabelSplitting()
    c = client(project, annotating, label_splitting)
    post(c, "/api/annotate")

    again = post(c, "/api/annotate")
    sort = post(c, "/api/label-split", {"action": "start", "label": "cat", "into": ["kitten", "tomcat"]})

    assert again.status_code == 409 and "open already" in again.json()["detail"]
    assert sort.status_code == 409 and HOLDER in sort.json()["detail"]
    label_splitting.close_all()


def test_it_is_refused_while_a_command_has_the_pool(project, annotating):
    with hold_pool(project / "pool", "jdas split-label"):
        response = post(client(project, annotating), "/api/annotate")

    assert response.status_code == 409
    assert "jdas split-label" in response.json()["detail"]


def test_when_jdas_serve_stops_it_is_closed_and_logged(project, annotating):
    c = client(project, annotating)
    post(c, "/api/annotate")
    post(c, "/api/annotate/save", {"position": 1, "boxes": [DOG]})

    annotating.close_all()

    assert lock_holder(project) is None
    assert [line["annotated"] for line in log_lines(project)] == [1]
    assert close(c).status_code == 404
