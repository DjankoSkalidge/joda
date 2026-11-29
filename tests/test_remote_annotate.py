"""annotate --remote (ADR 0036): one AnnotationSession behind a small web app, for one device on the home network."""

import io
import json

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from jdas.annotation import AnnotationSession  # noqa: E402
from jdas.box import Box  # noqa: E402
from jdas.cli import main  # noqa: E402
from jdas.pool import Pool  # noqa: E402
from jdas.project import init_project  # noqa: E402
from jdas.remote_annotate import LINK_PREFIX  # noqa: E402
from jdas.remote_annotate.app import create_remote_app  # noqa: E402
from jdas.web_images import MAX_SIDE  # noqa: E402
from jdas.remote_annotate.serve import AddressRefused, choose_host, print_link  # noqa: E402

HOST, PORT, TOKEN = "192.168.1.20", 8360, "t0ken"
ORIGIN = f"http://{HOST}:{PORT}"
CHANGE = {"origin": ORIGIN, "x-jdas": "1"}


def a_session(tmp_path, names=("a.jpg", "b.jpg", "c.jpg"), labels=("cat", "dog"), only=None):
    for name in names:
        make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=list(labels))
    return AnnotationSession(pool, pool.queue(), only=only)


def device(session, page=None, finish=lambda: None, signed_in=True):
    app = create_remote_app(session, TOKEN, HOST, PORT, project="cats", finish=finish, page=page)
    client = TestClient(app, base_url=ORIGIN)
    if signed_in:
        assert client.get(f"/signin?token={TOKEN}", follow_redirects=False).status_code == 303
    return client


def post(client, path, body):
    return client.post(path, json=body, headers=CHANGE)


def test_the_state_shows_the_current_image_and_the_label_set(tmp_path):
    state = device(a_session(tmp_path)).get("/api/state").json()

    assert state["project"] == "cats"
    assert [(label["name"], label["number"], label["checking"]) for label in state["labels"]] == [
        ("cat", 1, True), ("dog", 2, True)]
    assert state["labels"][0]["color"].startswith("#")
    assert (state["position"], state["total"], state["done"]) == (1, 3, False)
    assert state["image"] == {"name": "a.jpg", "error": None}
    assert state["boxes"] == [] and state["locked"] == []
    assert state["can_go_back"] is False


def test_save_records_the_boxes_and_moves_on(tmp_path):
    client = device(a_session(tmp_path))

    box = {"label": "dog", "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.4}
    state = post(client, "/api/save", {"position": 1, "boxes": [box]}).json()

    assert (state["position"], state["image"]["name"], state["can_go_back"]) == (2, "b.jpg", True)
    assert state["summary"]["annotated"] == 1
    assert Pool.open(tmp_path).annotation("a.jpg") == [Box("dog", 0.5, 0.5, 0.2, 0.4)]


def test_suggestions_come_with_the_boxes_and_are_saved_as_the_page_sends_them(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat", "dog"])
    suggestion = Box("cat", 0.5, 0.5, 0.2, 0.2)
    session = AnnotationSession(pool, pool.queue(), suggest=lambda image: [suggestion], suggesting_from="001-yolo26m")
    client = device(session)

    state = client.get("/api/state").json()
    assert state["suggesting_from"] == "001-yolo26m"
    assert state["boxes"] == [{"label": "cat", "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.2, "suggested": True}]
    state = post(client, "/api/save", {"position": 1, "boxes": state["boxes"]}).json()

    assert (state["summary"]["suggested"], state["summary"]["kept"]) == (1, 1)
    assert Pool.open(tmp_path).annotation("a.jpg") == [suggestion]


def test_skip_discard_and_previous_do_what_the_window_does(tmp_path):
    client = device(a_session(tmp_path))

    assert post(client, "/api/skip", {"position": 1}).json()["position"] == 2
    assert post(client, "/api/discard", {"position": 2}).json()["position"] == 3
    state = post(client, "/api/previous", {"position": 3}).json()

    assert state["image"]["name"] == "b.jpg"
    pool = Pool.open(tmp_path)
    assert pool.is_discarded("b.jpg") and pool.annotation("a.jpg") is None


def test_a_request_for_another_position_is_refused(tmp_path):
    client = device(a_session(tmp_path))
    post(client, "/api/save", {"position": 1, "boxes": []})

    # a second tap on Save, sent before the first one's answer came
    again = post(client, "/api/save", {"position": 1, "boxes": []})

    assert again.status_code == 409
    assert Pool.open(tmp_path).annotation("b.jpg") is None


def test_save_refuses_boxes_it_cannot_take(tmp_path):
    client = device(a_session(tmp_path))

    bird = post(client, "/api/save",
                {"position": 1, "boxes": [{"label": "bird", "cx": .5, "cy": .5, "w": .1, "h": .1}]})
    past = post(client, "/api/save",
                {"position": 1, "boxes": [{"label": "cat", "cx": .99, "cy": .5, "w": .1, "h": .1}]})

    assert (bird.status_code, past.status_code) == (400, 400)
    assert client.get("/api/state").json()["position"] == 1


def test_locked_boxes_stay_when_saving_for_some_labels_only(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat", "dog"])
    pool.save_annotation("a.jpg", [Box("cat", .5, .5, .2, .2)], checked=["cat"])
    client = device(AnnotationSession(pool, pool.queue(only=["dog"]), only=["dog"]))

    state = client.get("/api/state").json()
    assert state["only"] is True and state["label"] == "dog"
    assert [label["checking"] for label in state["labels"]] == [False, True]
    assert state["locked"] == [{"label": "cat", "cx": .5, "cy": .5, "w": .2, "h": .2}]
    assert post(client, "/api/save", {"position": 1, "boxes": [{"label": "cat", "cx": .2, "cy": .2, "w": .1, "h": .1}]}
                ).status_code == 400
    post(client, "/api/save", {"position": 1, "boxes": [{"label": "dog", "cx": .2, "cy": .2, "w": .1, "h": .1}]})

    assert Pool.open(tmp_path).annotation("a.jpg") == [Box("cat", .5, .5, .2, .2), Box("dog", .2, .2, .1, .1)]


def test_the_image_comes_upright_and_no_bigger_than_max_side(tmp_path):
    path = tmp_path / "big.jpg"
    image = Image.new("RGB", (4000, 1000), "white")
    exif = image.getexif()
    exif[0x0112] = 6  # stored on its side: shown 1000 wide and 4000 high
    image.save(path, "JPEG", exif=exif)
    pool = Pool.open(tmp_path, labels=["cat"])
    client = device(AnnotationSession(pool, pool.queue()))

    answer = client.get("/api/image/1")

    assert answer.headers["content-type"] == "image/jpeg"
    assert answer.headers["cache-control"] == "no-store"
    assert Image.open(io.BytesIO(answer.content)).size == (MAX_SIDE // 4, MAX_SIDE)
    assert client.get("/api/image/2").status_code == 404
    assert client.get("/api/image/0").status_code == 404


def test_an_unreadable_image_can_be_skipped_but_not_saved(tmp_path):
    (tmp_path / "broken.jpg").write_bytes(b"not a picture")
    pool = Pool.open(tmp_path, labels=["cat"])
    client = device(AnnotationSession(pool, pool.queue()))

    assert client.get("/api/state").json()["image"]["error"]
    assert client.get("/api/image/1").status_code == 404
    assert post(client, "/api/save", {"position": 1, "boxes": []}).status_code == 400
    assert post(client, "/api/skip", {"position": 1}).json()["done"] is True


def test_once_done_the_state_says_so_and_back_still_works(tmp_path):
    client = device(a_session(tmp_path, names=["a.jpg"]))
    state = post(client, "/api/save", {"position": 1, "boxes": []}).json()

    assert state["done"] is True and state["image"] is None and state["summary"]["background"] == 1
    assert post(client, "/api/skip", {"position": 2}).status_code == 409
    assert post(client, "/api/previous", {"position": 2}).json()["image"]["name"] == "a.jpg"


def test_finish_ends_the_session(tmp_path):
    ended = []
    client = device(a_session(tmp_path), finish=lambda: ended.append(True))

    assert post(client, "/api/finish", {}).status_code == 202
    assert ended == [True]


# --- who it answers ---------------------------------------------------------------------------


def test_without_the_token_nothing_is_answered(tmp_path):
    client = device(a_session(tmp_path), signed_in=False)

    assert client.get("/api/state").status_code == 401
    assert client.get("/api/image/1").status_code == 401
    assert client.get("/signin?token=wrong", follow_redirects=False).status_code == 401
    assert post(client, "/api/save", {"position": 1, "boxes": []}).status_code == 401


def test_only_its_own_page_may_change_things(tmp_path):
    client = device(a_session(tmp_path))

    other_site = client.post("/api/skip", json={"position": 1},
                             headers={"origin": "http://evil.example", "x-jdas": "1"})
    no_header = client.post("/api/skip", json={"position": 1}, headers={"origin": ORIGIN})
    a_form = client.post("/api/skip", data={"position": "1"}, headers=CHANGE)

    assert (other_site.status_code, no_header.status_code, a_form.status_code) == (403, 403, 403)
    assert client.get("/api/state").json()["position"] == 1


def test_another_host_name_is_refused(tmp_path):
    # DNS rebinding: a site whose name now points at this address
    client = device(a_session(tmp_path))

    assert client.get("/api/state", headers={"host": "evil.example:8360"}).status_code == 400


def test_one_device_at_a_time(tmp_path):
    session = a_session(tmp_path)
    app = create_remote_app(session, TOKEN, HOST, PORT)
    ipad, phone = TestClient(app, base_url=ORIGIN), TestClient(app, base_url=ORIGIN)
    ipad.get(f"/signin?token={TOKEN}")

    phone.get(f"/signin?token={TOKEN}")  # the phone scans the code too: the session moves there

    assert ipad.get("/api/state").status_code == 423
    assert post(ipad, "/api/skip", {"position": 1}).status_code == 423
    assert phone.get("/api/state").status_code == 200
    assert post(ipad, "/api/claim", {}).json()["position"] == 1  # "Use it here"
    assert phone.get("/api/state").status_code == 423


def test_the_page_is_served_from_the_built_front_end(tmp_path):
    page = tmp_path / "static"
    (page / "assets").mkdir(parents=True)
    (page / "annotate.html").write_text("<html>annotate</html>")
    (page / "assets" / "annotate-abc.js").write_text("// js")
    client = device(a_session(tmp_path / "pool"), page=page)

    assert client.get("/").text == "<html>annotate</html>"
    assert client.get("/assets/annotate-abc.js").text == "// js"
    assert client.get("/assets/../annotate.html").status_code == 404
    assert client.get("/api/nothing").status_code == 404
    assert "not built" in device(a_session(tmp_path / "other"), page=tmp_path / "none").get("/").text


def test_the_committed_schema_is_up_to_date():
    from pathlib import Path

    from jdas.remote_annotate.schema import schema_json

    committed = Path(__file__).parent.parent / "frontend" / "openapi-annotate.json"
    assert committed.read_text() == schema_json(), (
        "the annotate page's API changed: regenerate its schema with "
        "'uv run python -m jdas.remote_annotate.schema > frontend/openapi-annotate.json'"
    )


# --- the address, the link, the command -------------------------------------------------------


@pytest.mark.parametrize("host", ["192.168.1.20", "10.0.0.5", "172.16.3.4", "127.0.0.1", "100.101.102.103"])
def test_a_home_network_address_is_taken(host):
    assert choose_host(host) == host


@pytest.mark.parametrize("host", ["0.0.0.0", "8.8.8.8", "::1", "my-desktop.local", "999.1.1.1"])
def test_other_addresses_are_refused(host):
    with pytest.raises(AddressRefused):
        choose_host(host)


def test_without_host_the_address_of_the_network_is_found():
    assert choose_host(None, find=lambda: "192.168.1.7") == "192.168.1.7"
    with pytest.raises(AddressRefused, match="no network"):
        choose_host(None, find=lambda: None)


def test_the_link_is_printed_with_a_qr_code():
    out = io.StringIO()

    print_link("http://192.168.1.20:8360/signin?token=x", out)

    lines = out.getvalue().splitlines()
    assert lines[0] == f"{LINK_PREFIX}http://192.168.1.20:8360/signin?token=x"
    assert any("█" in line for line in lines)  # the code, drawn with blocks


def test_annotate_remote_runs_the_session_in_the_remote_ui(tmp_path, capsys):
    folder = tmp_path / "cats"
    init_project(folder, ["cat"])
    make_image(folder / "pool", "a.jpg")
    seen = {}

    def remote_ui(session, host, port, project):
        seen.update(host=host, port=port, project=project, image=session.image_name)
        session.save_next()

    code = main(["annotate", str(folder), "--remote", "--host", "192.168.1.20", "--port", "9000"],
                ui=lambda session: pytest.fail("the window opened"), remote_ui=remote_ui)

    assert code == 0
    assert seen == {"host": "192.168.1.20", "port": 9000, "project": "cats", "image": "a.jpg"}
    log = [json.loads(line) for line in (folder / "jdas_log.jsonl").read_text().splitlines()]
    assert log[-1]["event"] == "annotate" and log[-1]["background"] == 1


def test_annotate_remote_refuses_a_public_address_before_opening_the_pool(tmp_path, capsys):
    folder = tmp_path / "cats"
    init_project(folder, ["cat"])

    code = main(["annotate", str(folder), "--remote", "--host", "8.8.8.8"], remote_ui=lambda *a: pytest.fail())

    assert code == 1
    assert "public address" in capsys.readouterr().err


def test_host_and_port_need_remote(tmp_path, capsys):
    folder = tmp_path / "cats"
    init_project(folder, ["cat"])

    assert main(["annotate", str(folder), "--port", "9000"], ui=lambda s: pytest.fail()) == 1
    assert "--remote" in capsys.readouterr().err
