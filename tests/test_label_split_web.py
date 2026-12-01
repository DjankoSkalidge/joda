"""The split-label server (ADR 0046): one SplitSession, shown to one device."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from jdas.label_split_web.app import create_split_app  # noqa: E402
from jdas.label_split import SplitSession  # noqa: E402
from test_label_split import a_pool  # noqa: E402


def a_session(tmp_path):
    pool = a_pool(tmp_path)
    pool.start_label_split("hand", ["left", "right"])
    return SplitSession(pool)



HOST, PORT, TOKEN = "127.0.0.1", 8360, "t0ken"
CHANGE = {"origin": f"http://{HOST}:{PORT}", "x-jdas": "1"}


def a_device(session):
    client = TestClient(create_split_app(session, TOKEN, HOST, PORT, project="hands"), base_url=f"http://{HOST}:{PORT}")
    assert client.get(f"/signin?token={TOKEN}", follow_redirects=False).status_code == 303
    return client


def test_the_state_shows_the_box_and_its_options(tmp_path):
    state = a_device(a_session(tmp_path)).get("/api/state").json()

    assert (state["old"], state["position"], state["total"], state["image"]) == ("hand", 1, 3, "a.jpg")
    assert [(o["label"], o["number"]) for o in state["options"]] == [("left", 1), ("right", 2)]
    assert state["box"] == {"label": "hand", "cx": 0.3, "cy": 0.3, "w": 0.1, "h": 0.1}
    assert [b["label"] for b in state["others"]] == ["cat", "hand"]
    assert state["boxes_left"] == 3


def test_sort_delete_skip_and_back_over_the_api(tmp_path):
    client = a_device(a_session(tmp_path))
    state = client.post("/api/sort", json={"position": 1, "option": 2}, headers=CHANGE).json()
    assert state["position"] == 2 and state["options"][1]["sorted"] == 1
    assert client.post("/api/sort", json={"position": 1, "option": 1}, headers=CHANGE).status_code == 409
    state = client.post("/api/delete", json={"position": 2}, headers=CHANGE).json()
    state = client.post("/api/skip", json={"position": 3}, headers=CHANGE).json()
    assert state["done"] and not state["finished"] and state["summary"] == {"sorted": 1, "deleted": 1, "skipped": 1}
    state = client.post("/api/back", json={"position": 4}, headers=CHANGE).json()
    assert state["position"] == 3


def test_the_image_is_served_by_queue_position_only(tmp_path):
    client = a_device(a_session(tmp_path))
    response = client.get("/api/image/3")
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    assert client.get("/api/image/9").status_code == 404


def test_a_request_without_the_token_is_refused(tmp_path):
    client = TestClient(create_split_app(a_session(tmp_path), TOKEN, HOST, PORT), base_url=f"http://{HOST}:{PORT}")
    assert client.get("/api/state").status_code == 401


def test_the_split_schema_is_the_one_the_page_was_built_from():
    from pathlib import Path

    from jdas.label_split_web.schema import schema_json

    assert schema_json() == (Path(__file__).parent.parent / "frontend" / "openapi-label_split.json").read_text()
