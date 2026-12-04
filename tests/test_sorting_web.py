"""The sort-boxes server (ADR 0050): one SortSession, shown to one device."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from jdas.sorting import SortSession  # noqa: E402
from jdas.sorting_web.app import create_sort_app  # noqa: E402
from test_sorting import with_orientation  # noqa: E402


def a_session(tmp_path):
    return SortSession(with_orientation(tmp_path), "hand", "orientation")



HOST, PORT, TOKEN = "127.0.0.1", 8360, "t0ken"
CHANGE = {"origin": f"http://{HOST}:{PORT}", "x-jdas": "1"}


def a_device(session):
    client = TestClient(create_sort_app(session, TOKEN, HOST, PORT, project="hands"), base_url=f"http://{HOST}:{PORT}")
    assert client.get(f"/signin?token={TOKEN}", follow_redirects=False).status_code == 303
    return client


def test_the_state_shows_the_box_and_its_options(tmp_path):
    state = a_device(a_session(tmp_path)).get("/api/state").json()

    assert (state["label"], state["attribute"], state["position"], state["total"], state["image"]) == (
        "hand", "orientation", 1, 3, "a.jpg")
    assert [(o["choice"], o["number"]) for o in state["options"]] == [("left", 1), ("right", 2)]
    assert state["box"] == {"label": "hand", "cx": 0.3, "cy": 0.3, "w": 0.1, "h": 0.1, "values": {}}
    assert [b["label"] for b in state["others"]] == ["cat", "hand"]
    assert state["boxes_left"] == 3


def test_sort_delete_skip_and_back_over_the_api(tmp_path):
    client = a_device(a_session(tmp_path))
    state = client.post("/api/sort", json={"position": 1, "option": 2}, headers=CHANGE).json()
    assert state["position"] == 2 and state["options"][1]["sorted"] == 1
    assert client.post("/api/sort", json={"position": 1, "option": 1}, headers=CHANGE).status_code == 409
    state = client.post("/api/delete", json={"position": 2}, headers=CHANGE).json()
    state = client.post("/api/skip", json={"position": 3}, headers=CHANGE).json()
    assert state["done"] and state["summary"] == {"sorted": 1, "deleted": 1, "skipped": 1}
    state = client.post("/api/back", json={"position": 4}, headers=CHANGE).json()
    assert state["position"] == 3


def test_the_image_is_served_by_queue_position_only(tmp_path):
    client = a_device(a_session(tmp_path))
    response = client.get("/api/image/3")
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    assert client.get("/api/image/9").status_code == 404


def test_a_request_without_the_token_is_refused(tmp_path):
    client = TestClient(create_sort_app(a_session(tmp_path), TOKEN, HOST, PORT), base_url=f"http://{HOST}:{PORT}")
    assert client.get("/api/state").status_code == 401


def test_the_sort_boxes_schema_is_the_one_the_page_was_built_from():
    from pathlib import Path

    from jdas.sorting_web.schema import schema_json

    assert schema_json() == (Path(__file__).parent.parent / "frontend" / "openapi-sort_boxes.json").read_text()
