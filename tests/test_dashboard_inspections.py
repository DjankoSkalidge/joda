"""Inspections in the Dashboard's own page (ADR 0041): the InspectionSession, held by jdas serve."""

import io
import json
import threading

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from jdas.box import Box  # noqa: E402
from jdas.dashboard.app import create_app  # noqa: E402
from jdas.dashboard.commands import Commands  # noqa: E402
from jdas.dashboard.inspections import Inspections  # noqa: E402
from jdas.detector import ModelUnavailable, Prediction  # noqa: E402
from jdas.palette import label_color  # noqa: E402
from jdas.pool import Pool  # noqa: E402
from jdas.project import init_project  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
ORIGIN = f"http://127.0.0.1:{PORT}"
CHANGE = {"Origin": ORIGIN, "X-Jdas": "1"}
CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)


class Detector:
    """Finds the cat on images 40 pixels wide, nothing on others; `gate`, when given, holds every run."""

    labels = ["cat", "dog"]
    device = "CPU"
    input_size = (640, 640)

    def __init__(self, gate=None):
        self.gate = gate
        self.runs = 0

    def predict(self, image):
        if self.gate is not None:
            assert self.gate.wait(10), "the test never opened the gate"
        self.runs += 1
        return [Prediction(CAT, 0.8)] if image.size[0] == 40 else []


@pytest.fixture
def project(tmp_path):
    """a.jpg: the cat found (no Mistake); b.jpg: the cat missed (a Mistake); c.jpg: Unannotated."""
    folder = tmp_path / "cats"
    init_project(folder, ["cat", "dog"])
    make_image(folder / "pool", "a.jpg")
    make_image(folder / "pool", "b.jpg", size=(50, 30))
    make_image(folder / "pool", "c.jpg")
    pool = Pool.open(folder / "pool")
    pool.save_annotation("a.jpg", [CAT])
    pool.save_annotation("b.jpg", [CAT])
    run = folder / "runs" / "001-yolo26m"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.onnx").write_bytes(b"onnx")
    (run / "jdas_train.json").write_text(json.dumps({"onnx": str(run / "weights" / "best.onnx")}))
    return folder


def client(project, detector=None, **options):
    detector = detector or Detector()
    inspections = Inspections(load_model=lambda model, min_score: detector, **options)
    app = create_app(project, TOKEN, PORT, page=project / "no-page", commands=Commands(windows="no display"),
                     inspections=inspections)
    c = TestClient(app, base_url=ORIGIN)
    c.cookies.set(f"jdas_token_{PORT}", TOKEN)
    return c


def open_on_pool(c, **request):
    answer = c.post("/api/inspections", json={"run": "001-yolo26m", "on": "pool", **request}, headers=CHANGE)
    assert answer.status_code == 201, answer.text
    return answer.json()


def settled(c, state):
    """The state once the Inspection is no longer busy."""
    for _ in range(50):
        if state["busy"] is None:
            return state
        state = c.get(f"/api/inspections/{state['id']}", params={"wait": 1}).json()
    raise AssertionError("the Inspection stayed busy")


def act(c, state, verb, path, body=None):
    answer = c.request(verb, f"/api/inspections/{state['id']}/{path}", headers=CHANGE,
                       **({"json": body} if body is not None else {}))
    assert answer.status_code == 200, answer.text
    return settled(c, answer.json())


# --- opening ----------------------------------------------------------------------------------


def test_an_inspection_opens_in_the_server_without_a_display(project):
    c = client(project)

    state = settled(c, open_on_pool(c))

    assert (state["position"], state["total"], state["image"]) == (1, 3, "a.jpg")
    assert state["run"] == "001-yolo26m"
    assert state["labels"] == [{"name": "cat", "color": label_color(0)}, {"name": "dog", "color": label_color(1)}]
    assert state["has_ground_truth"] and state["can_tile"]
    assert "Model best.onnx on the CPU, Labels: cat, dog" in state["messages"]
    view = state["view"]
    assert view["predictions"] == [{"label": "cat", "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2,
                                    "confidence": 0.8, "from_tiles": False}]
    assert view["ground_truth_boxes"] == [{"label": "cat", "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2}]
    assert view["ground_truth_status"] == "annotated"
    assert view["mistakes"] == {"missed": 0, "extra": 0}


def test_an_inspection_can_start_from_an_image(project):
    c = client(project)

    state = settled(c, open_on_pool(c, start_from="b.jpg"))

    assert (state["position"], state["image"]) == (2, "b.jpg")


def test_starting_from_an_image_not_there_is_refused(project):
    c = client(project)

    answer = c.post("/api/inspections", json={"run": "001-yolo26m", "on": "pool", "start_from": "nope.jpg"},
                    headers=CHANGE)

    assert answer.status_code == 409
    assert "nope.jpg is not an image in" in answer.json()["detail"]


def test_it_is_refused_as_inspect_would_refuse_it(project):
    c = client(project)

    folder = project.parent / "empty"
    folder.mkdir()
    answer = c.post("/api/inspections", json={"run": "001-yolo26m", "on": "folder", "folder": str(folder)},
                    headers=CHANGE)

    assert answer.status_code == 409
    assert "no images in" in answer.json()["detail"]
    assert c.post("/api/inspections", json={"run": "no-such-run"}, headers=CHANGE).status_code == 404


def test_a_model_that_cannot_load_is_refused_with_why(project):
    def refuse(model, min_score):
        raise ModelUnavailable("ONNX Runtime is not installed: ./install.sh --extra inspect")

    app = create_app(project, TOKEN, PORT, page=project / "no-page", inspections=Inspections(load_model=refuse))
    c = TestClient(app, base_url=ORIGIN)
    c.cookies.set(f"jdas_token_{PORT}", TOKEN)

    answer = c.post("/api/inspections", json={"run": "001-yolo26m", "on": "pool"}, headers=CHANGE)

    assert answer.status_code == 409
    assert "--extra inspect" in answer.json()["detail"]
    assert c.get("/api/inspections").json() == []


def test_only_so_many_can_be_open_at_once(project):
    c = client(project, max_open=1)
    open_on_pool(c)

    answer = c.post("/api/inspections", json={"run": "001-yolo26m", "on": "pool"}, headers=CHANGE)

    assert answer.status_code == 409
    assert "close one first" in answer.json()["detail"]


def test_changes_need_the_dashboards_own_page(project):
    c = client(project)
    state = settled(c, open_on_pool(c))

    assert c.post(f"/api/inspections/{state['id']}/next").status_code == 403
    assert c.delete(f"/api/inspections/{state['id']}").status_code == 403


# --- browsing ---------------------------------------------------------------------------------


def test_next_and_previous_move_and_the_model_runs_once_per_image(project):
    detector = Detector()
    c = client(project, detector)
    state = settled(c, open_on_pool(c))

    state = act(c, state, "POST", "next")
    assert (state["position"], state["image"]) == (2, "b.jpg")
    assert state["view"]["mistakes"] == {"missed": 1, "extra": 0}
    state = act(c, state, "POST", "previous")
    assert state["image"] == "a.jpg"

    assert detector.runs == 2


def test_the_images_are_sent_by_position_upright_as_jpegs(project):
    c = client(project)
    state = settled(c, open_on_pool(c))

    answer = c.get(f"/api/inspections/{state['id']}/images/2")

    assert answer.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(answer.content)).size == (50, 30)
    assert c.get(f"/api/inspections/{state['id']}/images/4").status_code == 404
    assert c.get(f"/api/inspections/{state['id']}/images/0").status_code == 404


def test_the_threshold_filters_the_predictions_and_stays_within_its_limits(project):
    c = client(project)
    state = settled(c, open_on_pool(c))

    state = act(c, state, "PUT", "threshold", {"value": 0.9})
    assert state["threshold"] == 0.9
    assert state["view"]["predictions"] == []
    assert state["view"]["mistakes"] == {"missed": 1, "extra": 0}

    assert act(c, state, "PUT", "threshold", {"value": 2})["threshold"] == 0.95


# --- Marked images ----------------------------------------------------------------------------


def test_closing_answers_with_the_marked_images_and_where_it_stopped(project):
    c = client(project)
    state = settled(c, open_on_pool(c))
    state = act(c, state, "PUT", "mark", {"position": 1, "marked": True})
    assert state["is_marked"] and state["marked"] == 1
    state = act(c, state, "POST", "next")
    state = act(c, state, "PUT", "mark", {"position": 2, "marked": True})
    state = act(c, state, "PUT", "mark", {"position": 2, "marked": True})  # marking twice keeps it marked

    closed = c.delete(f"/api/inspections/{state['id']}", headers={"X-Jdas": "1", "Origin": ORIGIN})

    assert closed.json() == {"marked": ["a.jpg", "b.jpg"], "stopped_at": "b.jpg", "position": 2, "total": 3}
    assert c.get(f"/api/inspections/{state['id']}").status_code == 404
    assert c.get("/api/inspections").json() == []


def test_marking_an_image_the_inspection_has_moved_away_from_is_refused(project):
    c = client(project)
    state = settled(c, open_on_pool(c))

    answer = c.put(f"/api/inspections/{state['id']}/mark", json={"position": 2, "marked": True}, headers=CHANGE)

    assert answer.status_code == 409
    assert settled(c, c.get(f"/api/inspections/{state['id']}").json())["marked"] == 0


def test_the_open_inspections_are_listed(project):
    c = client(project)
    state = settled(c, open_on_pool(c))

    assert c.get("/api/inspections").json() == [
        {"id": state["id"], "run": "001-yolo26m", "folder": str(project / "pool"), "position": 1, "total": 3,
         "marked": 0}]


# --- Mistakes and tiles -----------------------------------------------------------------------


def test_opened_with_only_mistakes_it_scans_to_the_first_mistake(project):
    c = client(project)

    state = open_on_pool(c, mistakes=True)
    assert state["busy"]["kind"] == "scan"
    state = settled(c, state)

    assert state["image"] == "b.jpg"
    assert state["only_mistakes"]
    assert "2 of 3 images can be judged for Mistakes (annotated or background)" in state["messages"]


def test_switching_only_mistakes_on_away_from_one_scans_and_finding_none_says_so(project):
    c = client(project)
    state = settled(c, open_on_pool(c))

    state = act(c, state, "PUT", "only-mistakes", {"on": True})
    assert state["image"] == "b.jpg"
    state = act(c, state, "POST", "next")

    assert state["image"] == "b.jpg"
    assert state["view"]["notice"] == "no more Mistakes after this at threshold 0.25"


def test_while_busy_changes_are_refused_and_a_scan_can_be_stopped(project):
    gate = threading.Event()
    c = client(project, Detector(gate))
    try:
        state = open_on_pool(c, mistakes=True)
        assert state["busy"] == {"kind": "scan", "checking": 1}
        assert state["view"] is None

        refused = c.post(f"/api/inspections/{state['id']}/next", headers=CHANGE)
        assert refused.status_code == 409
        assert "stop the scan" in refused.json()["detail"]

        stopping = threading.Thread(target=lambda: c.post(f"/api/inspections/{state['id']}/stop-scan",
                                                          headers=CHANGE))
        stopping.start()
        gate.set()
        stopping.join(10)
    finally:
        gate.set()
    state = settled(c, c.get(f"/api/inspections/{state['id']}").json())

    assert state["busy"] is None
    assert state["image"] in ("a.jpg", "b.jpg")  # wherever it was when it stopped


def test_tiles_run_in_the_background_and_their_predictions_are_tagged(project):
    make_image(project / "pool", "big.jpg", size=(40, 1400))  # 40 wide, so the cat is found on every tile

    class Small(Detector):
        input_size = (40, 640)

        def predict(self, image):
            self.runs += 1
            if image.size == (40, 1400):
                return []
            return [Prediction(CAT, 0.8)]

    c = client(project, Small())
    state = settled(c, open_on_pool(c))
    state = act(c, state, "POST", "next")  # big.jpg comes after b.jpg
    state = act(c, state, "POST", "next")
    assert state["image"] == "big.jpg"

    answer = c.put(f"/api/inspections/{state['id']}/tiles", json={"on": True}, headers=CHANGE)
    assert answer.json()["busy"]["kind"] == "tiles"
    state = settled(c, answer.json())

    assert state["tiled"]
    assert state["view"]["predictions"]
    assert all(p["from_tiles"] for p in state["view"]["predictions"])
