"""The Dashboard's buttons (ADR 0015): starting commands, stopping runs, the folder dialog and the defaults.

The commands are started for real, as processes, but of a fake `joda` that only
reports what it was asked to do.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from joda.add_to_pool.checks import DEFAULT_BLUR_THRESHOLD  # noqa: E402
from joda.box import Box  # noqa: E402
from joda.add_to_pool.tool import DEFAULT_MIN_SIZE  # noqa: E402
from joda.dashboard.app import create_app  # noqa: E402
from joda.dashboard.commands import Commands, is_joda_train  # noqa: E402
from joda.inspection import DEFAULT_THRESHOLD, STATUSES  # noqa: E402
from joda.lock import hold, hold_pool  # noqa: E402
from joda.pool import DEFAULT_RESERVE_FRACTION, Pool  # noqa: E402
from joda.project import init_project  # noqa: E402
from joda.structure import DEFAULT_BACKGROUND_RATIO, DEFAULT_VAL  # noqa: E402
from joda.training_run import FAMILIES, SETTINGS, family_options  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
ORIGIN = f"http://127.0.0.1:{PORT}"
CHANGE = {"Origin": ORIGIN, "X-Joda": "1"}

# Reports its arguments on stderr; as inspect, prints Marked images on stdout; "fail" makes it fail.
FAKE_JODA = """
import json, sys
args = sys.argv[1:]
print(json.dumps(args), file=sys.stderr)
if any("fail" in a for a in args):
    print("joda: error: it failed", file=sys.stderr)
    sys.exit(1)
if args[0] == "inspect":
    print("007.jpg")
    print("012.jpg")
if any(a.startswith("--recorded-source=") for a in args):  # an upload: what arrived
    print(open(args[-2], "rb").read().decode(), file=sys.stderr)
"""

FAKE_PICKER = """
import sys
args = sys.argv[1:]
if "--title=broken" in args:
    print("no display", file=sys.stderr)
    sys.exit(1)
if "--title=cancel" not in args:
    print("/home/someone/photos")
"""

# A `joda train` that holds its run's lock until a signal comes, and writes which one it was.
FAKE_TRAIN = """
import pathlib, signal, sys, time
from joda.lock import hold
run = pathlib.Path(sys.argv[2])
def stop(signum, frame):
    (run / "signal").write_text(signal.Signals(signum).name)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
with hold(run / "joda_train.lock", "joda train yolo cats -y", "busy"):
    (run / "ready").touch()
    time.sleep(30)
"""


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "cats"
    init_project(folder, ["cat", "dog"])
    for name in ["001.jpg", "002.jpg"]:
        make_image(folder / "pool", name)
    return folder


@pytest.fixture
def commands(tmp_path):
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    (fakes / "joda.py").write_text(FAKE_JODA)
    (fakes / "picker.py").write_text(FAKE_PICKER)
    made = Commands(program=[sys.executable, str(fakes / "joda.py")],
                    picker=[sys.executable, str(fakes / "picker.py")], windows=None)
    yield made
    made.close()


def client(project, commands, **options):
    c = TestClient(create_app(project, TOKEN, PORT, page=project / "no-page", commands=commands, **options),
                   base_url=ORIGIN)
    c.cookies.set(f"joda_token_{PORT}", TOKEN)
    return c


def post(c, path, body=None, **headers):
    return c.post(path, json={} if body is None else body, headers={**CHANGE, **headers})


def finished(c, commands, response):
    """The command a 202 answer started, once it has ended, with its output."""
    assert response.status_code == 202, response.text
    commands.wait(response.json()["id"], timeout=30)
    return c.get(f"/api/commands/{response.json()['id']}").json()


def args_of(detail):
    return json.loads(detail["stderr"].splitlines()[0])


# --- the defaults the forms show --------------------------------------------------------------


def test_the_config_holds_the_defaults_the_commands_use(project, commands):
    config = client(project, commands).get("/api/config").json()

    assert config["add_to_pool"]["min_size"] == DEFAULT_MIN_SIZE
    assert config["add_to_pool"]["blur_threshold"] == DEFAULT_BLUR_THRESHOLD
    assert (config["add_to_pool"]["frame_gap"], config["add_to_pool"]["max_frames_per_video"]) == (60, 10)
    assert config["add_to_pool"]["running_low"] == 100
    assert config["add_to_pool"]["types"] == ["images", "videos", "both"]
    assert config["add_to_pool"]["default_types"] == "both"
    assert config["add_to_pool"]["share_types"] == ["equal", "square", "random"]
    assert config["train"]["families"] == [
        {"name": f.name, "title": f.title, "default_model": f.default_model, "models": list(f.models),
         "settings": f.settings, "options": [o.key for o in family_options(f)], "sizes": dict(f.sizes),
         "batch_share": f.batch_share, "suffix": f.suffix}
        for f in FAMILIES.values()]
    yolo, rtdetr, rfdetr = config["train"]["families"]
    assert rtdetr["settings"] == {**SETTINGS, "optimizer": "AdamW", "lr0": 0.0001, "warmup_bias_lr": 0.0}
    assert rfdetr["settings"]["batch"] == "auto" and "cache" not in rfdetr["settings"]  # its own only
    assert "optimizer" not in rfdetr["options"] and rfdetr["sizes"]["rf-detr-nano"] == 384
    assert (rfdetr["batch_share"], rfdetr["suffix"]) == (False, ".pth")
    assert (yolo["batch_share"], yolo["suffix"]) == (True, ".pt")
    assert config["train"]["val"] == DEFAULT_VAL
    assert config["train"]["backgrounds"] == DEFAULT_BACKGROUND_RATIO
    assert config["train"]["settings"] == SETTINGS
    assert config["inspect"]["min_confidence"] == DEFAULT_THRESHOLD
    assert config["inspect"]["statuses"] == list(STATUSES)
    assert config["test_reserve"]["fraction"] == DEFAULT_RESERVE_FRACTION
    assert config["windows"] == {"available": True, "reason": None}


def test_the_status_names_the_api_takes_are_inspects():
    from typing import get_args

    from joda.dashboard.models import StatusName

    assert list(get_args(StatusName)) == list(STATUSES)


# --- who may change things --------------------------------------------------------------------


@pytest.mark.parametrize("headers, content", [
    ({"X-Joda": "1"}, "json"),  # no Origin: not a browser's own fetch
    ({"Origin": "http://127.0.0.1:3000", "X-Joda": "1"}, "json"),  # another local page: it gets the cookie too
    ({"Origin": "https://evil.example", "X-Joda": "1"}, "json"),
    ({"Origin": ORIGIN}, "json"),  # no X-Joda
    ({"Origin": ORIGIN, "X-Joda": "1"}, "form"),  # what a plain HTML form can send
])
def test_only_the_dashboards_own_page_can_start_a_command(project, commands, headers, content):
    c = client(project, commands)
    body = {"source": str(project), "count": 3}
    if content == "json":
        response = c.post("/api/commands/add-to-pool", json=body, headers=headers)
    else:
        response = c.post("/api/commands/add-to-pool", data={"source": "x"}, headers=headers)

    assert response.status_code == 403
    assert commands.list() == []


def test_a_command_needs_the_sign_in_too(project, commands):
    c = client(project, commands)
    c.cookies.clear()

    assert post(c, "/api/commands/annotate").status_code == 401
    assert commands.list() == []


def test_a_vite_dev_server_may_change_things_when_serve_was_told_of_it(project, commands):
    c = client(project, commands, dev_page="http://127.0.0.1:5173")

    response = post(c, "/api/commands/annotate", {"remote": True}, Origin="http://127.0.0.1:5173")

    assert response.status_code == 202


# --- add-to-pool --------------------------------------------------------------------------


def test_add_to_pool_passes_every_option_so_no_value_is_read_as_another(project, commands, tmp_path):
    c = client(project, commands)
    source = tmp_path / "photos"
    source.mkdir()

    detail = finished(c, commands, post(c, "/api/commands/add-to-pool", {
        "source": str(source), "count": 40, "types": "images", "share_type": "square", "seed": 7,
        "min_size": 200, "filter_blur": 60, "frame_gap": 30, "max_frames_per_video": 4,
        "ignore": ["IMG_*", "--evil"], "ignore_folder": ["screens*"],
    }))

    assert args_of(detail) == [
        "add-to-pool", "--count=40", "--types=images", "--share-type=square", "--seed=7", "--min-size=200",
        "--filter-blur=60.0", "--frame-gap=30.0", "--max-frames-per-video=4", "--ignore=IMG_*", "--ignore=--evil",
        "--ignore-folder=screens*",
        "--", str(source), str(project / "pool"),
    ]
    assert detail["exit_code"] == 0 and detail["ended"]


def test_add_to_pool_leaves_unset_options_to_the_command(project, commands, tmp_path):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/add-to-pool", {"source": str(tmp_path), "count": 5}))

    assert args_of(detail) == ["add-to-pool", "--count=5", "--", str(tmp_path), str(project / "pool")]


@pytest.mark.parametrize("source", ["photos", "/no/such/folder"])
def test_add_to_pool_needs_an_absolute_folder(project, commands, source):
    response = post(client(project, commands), "/api/commands/add-to-pool", {"source": source, "count": 5})

    assert response.status_code == 400
    assert commands.list() == []


def test_a_failed_command_keeps_its_exit_code_and_error(project, commands, tmp_path):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/add-to-pool", {
        "source": str(tmp_path), "count": 5, "ignore": ["fail"]}))

    assert detail["exit_code"] == 1
    assert "joda: error: it failed" in detail["stderr"]
    assert [cmd["id"] for cmd in c.get("/api/commands").json()] == [detail["id"]]


def test_an_unknown_command_is_not_found(project, commands):
    assert client(project, commands).get("/api/commands/99").status_code == 404


# --- the Pool lock (ADR 0014) ---------------------------------------------------------------


def test_a_pool_open_in_another_command_refuses_at_once_and_says_who(project, commands, tmp_path):
    c = client(project, commands)

    with hold_pool(project / "pool", "joda annotate cats"):
        annotate = post(c, "/api/commands/annotate")
        adding = post(c, "/api/commands/add-to-pool", {"source": str(tmp_path), "count": 5})
        summary = c.get("/api/project").json()["pool"]

    assert annotate.status_code == adding.status_code == 409
    assert "joda annotate cats" in annotate.json()["detail"]
    assert summary["open_in"]["command"] == "joda annotate cats"
    assert summary["open_in"]["pid"] == os.getpid()
    assert c.get("/api/project").json()["pool"]["open_in"] is None  # not kept from the cache
    assert commands.list() == []


# --- uploading one file (ADR 0019) -------------------------------------------------------------

UPLOAD = {**CHANGE, "Content-Type": "application/octet-stream"}


def upload(c, filename, content=b"picture bytes", **headers):
    return c.post("/api/upload-to-pool", params={"filename": filename}, content=content,
                  headers={**UPLOAD, **headers})


def uploads_left(commands):
    return sorted(p.name for p in Path(commands._folder.name).glob("upload-*"))


def test_an_upload_is_added_to_the_pool_as_upload_name_and_then_removed(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, upload(c, "IMG 2041.JPG"))

    args = args_of(detail)
    file = Path(args[-2])
    assert args == ["add-to-pool", "--count=1", "--recorded-source=upload:IMG 2041.JPG", "--",
                    str(file), str(project / "pool")]
    assert file.name == "IMG 2041.JPG"
    assert detail["stderr"].splitlines()[1] == "picture bytes"  # all of it arrived
    assert not file.exists() and uploads_left(commands) == []  # removed once the command ended


@pytest.mark.parametrize("filename", ["", "../x.jpg", "a/b.jpg", "a\\b.jpg", ".hidden.jpg", "x\n.jpg", "notes.txt"])
def test_an_upload_with_a_bad_name_is_refused_before_anything_is_saved(project, commands, filename):
    response = upload(client(project, commands), filename)

    assert response.status_code in (400, 422), response.text
    assert commands.list() == [] and uploads_left(commands) == []


def test_an_empty_upload_is_refused_and_leaves_nothing(project, commands):
    response = upload(client(project, commands), "a.jpg", content=b"")

    assert response.status_code == 400 and "empty" in response.json()["detail"]
    assert commands.list() == [] and uploads_left(commands) == []


@pytest.mark.parametrize("headers", [
    {"Content-Type": "application/json"},
    {"Content-Type": "text/plain"},
    {"X-Joda": "0"},
    {"Origin": "http://127.0.0.1:9999"},
])
def test_an_upload_needs_the_pages_own_headers(project, commands, headers):
    response = upload(client(project, commands), "a.jpg", **headers)

    assert response.status_code == 403
    assert commands.list() == [] and uploads_left(commands) == []


def test_the_upload_rules_do_not_open_other_endpoints_to_files(project, commands, tmp_path):
    c = client(project, commands)
    response = c.post("/api/commands/add-to-pool", content=b"x", headers=UPLOAD)
    assert response.status_code == 403


def test_an_upload_to_a_pool_open_elsewhere_is_refused_at_once(project, commands):
    c = client(project, commands)

    with hold_pool(project / "pool", "joda annotate cats"):
        response = upload(c, "a.jpg")

    assert response.status_code == 409 and "joda annotate cats" in response.json()["detail"]
    assert commands.list() == [] and uploads_left(commands) == []


# --- annotate and Add Label ---------------------------------------------------------------


def test_annotate_opens_on_the_pool_on_another_device(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/annotate", {"redo": ["001.jpg"], "remote": True}))

    assert args_of(detail) == ["annotate", "--redo", "001.jpg", "--remote", "--", str(project / "pool")]


def test_annotate_opens_its_window_for_those_who_prefer_windows(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/annotate", {"redo": ["001.jpg"]}))

    assert args_of(detail) == ["annotate", "--redo", "001.jpg", "--", str(project / "pool")]


@pytest.mark.parametrize("path, body", [
    ("/api/commands/annotate", {}),
    ("/api/commands/sort-boxes", {"label": "dog", "attribute": "size"}),
])
def test_without_a_display_no_window_command_starts(project, path, body):
    no_display = Commands(program=[sys.executable, "-c", "pass"], windows="no display: started over SSH")
    try:
        response = post(client(project, no_display), path, body)
        assert response.status_code == 409 and "started over SSH" in response.json()["detail"]
        assert no_display.list() == []
    finally:
        no_display.close()


def test_add_label_passes_the_whole_label_set_with_the_new_ones_at_the_end(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/annotate", {"add_labels": ["bird", " fox "], "remote": True}))

    assert args_of(detail) == ["annotate", "--labels=cat,dog,bird,fox", "--remote", "--", str(project / "pool")]


def test_annotate_can_check_some_labels_only(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/annotate", {"only_labels": ["dog"], "remote": True}))

    assert args_of(detail) == ["annotate", "--only-labels=dog", "--remote", "--", str(project / "pool")]


def test_annotate_can_suggest_boxes_with_a_runs_model(project, commands):
    run = exported_run(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/annotate", {"suggest_from": run.name, "remote": True}))

    assert args_of(detail) == ["annotate", f"--suggest-from={run / 'weights' / 'best.onnx'}", "--remote", "--",
                               str(project / "pool")]


def test_annotate_refuses_to_suggest_with_a_run_without_an_onnx_model(project, commands):
    (project / "runs" / "001-yolo26m").mkdir(parents=True)
    (project / "runs" / "001-yolo26m" / "joda_train.json").write_text("{}")

    response = post(client(project, commands), "/api/commands/annotate", {"suggest_from": "001-yolo26m",
                                                                         "remote": True})

    assert response.status_code == 409 and "no ONNX model to suggest Boxes with" in response.json()["detail"]
    assert commands.list() == []


@pytest.mark.parametrize("body", [
    {"add_labels": ["dog"]}, {"add_labels": ["a,b"]}, {"add_labels": [""]}, {"add_labels": ["fox", "fox"]},
    {"redo": ["--labels=x"]}, {"only_labels": ["fox"]},
])
def test_annotate_refuses_what_would_not_be_read_as_meant(project, commands, body):
    response = post(client(project, commands), "/api/commands/annotate", body)

    assert response.status_code == 400
    assert commands.list() == []


def test_without_a_display_no_window_opens_and_the_config_says_why(project, tmp_path):
    no_display = Commands(program=[sys.executable, "-c", "pass"], windows="no display: started over SSH")
    try:
        c = client(project, no_display)
        picked = post(c, "/api/pick-folder")
        windows = c.get("/api/config").json()["windows"]
    finally:
        no_display.close()

    assert picked.status_code == 409
    assert "started over SSH" in picked.json()["detail"]
    assert windows == {"available": False, "reason": "no display: started over SSH"}


# --- annotate on another device (ADR 0036) ------------------------------------------------------

# A `joda annotate --remote` that prints its link and serves until Ctrl+C (SIGINT), which it writes down.
FAKE_REMOTE = """
import json, pathlib, signal, sys, time
args = sys.argv[1:]
print(json.dumps(args), file=sys.stderr)
pool = pathlib.Path(args[-1])
def stop(signum, frame):
    (pool / "signal").write_text(signal.Signals(signum).name)
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
print("Open on your device: http://192.168.1.20:8360/signin?token=abc", flush=True)
(pool / "ready").touch()
time.sleep(30)
"""


@pytest.fixture
def remote(tmp_path):
    fake = tmp_path / "remote.py"
    fake.write_text(FAKE_REMOTE)
    made = Commands(program=[sys.executable, str(fake)], windows="no display: started over SSH")
    yield made
    made.close()


def wait_for(path):
    deadline = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.05)


def test_annotate_on_another_device_needs_no_display_and_shows_its_link(project, remote):
    c = client(project, remote)

    response = post(c, "/api/commands/annotate", {"only_labels": ["dog"], "remote": True})
    assert response.status_code == 202, response.text
    wait_for(project / "pool" / "ready")
    detail = c.get(f"/api/commands/{response.json()['id']}").json()

    assert args_of(detail) == ["annotate", "--only-labels=dog", "--remote", "--", str(project / "pool")]
    assert detail["link"] == "http://192.168.1.20:8360/signin?token=abc"
    assert detail["link_qr"].startswith("data:image/svg+xml")
    post(c, f"/api/commands/{response.json()['id']}/stop", None)


def test_stop_ends_annotate_on_another_device_as_ctrl_c_does(project, remote):
    c = client(project, remote)
    id = post(c, "/api/commands/annotate", {"remote": True}).json()["id"]
    wait_for(project / "pool" / "ready")

    stopped = c.post(f"/api/commands/{id}/stop", headers=CHANGE)  # sends nothing: X-Joda is enough
    remote.wait(id, timeout=30)

    assert stopped.status_code == 202, stopped.text
    assert (project / "pool" / "signal").read_text() == "SIGINT"
    detail = c.get(f"/api/commands/{id}").json()
    assert detail["exit_code"] == 0 and detail["link"] is None  # the link is dead once it has ended
    assert c.post(f"/api/commands/{id}/stop", headers=CHANGE).status_code == 409


def test_stop_refuses_what_is_not_annotate_on_another_device(project, commands):
    c = client(project, commands)
    id = finished(c, commands, post(c, "/api/commands/reshuffle", {}))["id"]

    assert c.post(f"/api/commands/{id}/stop", headers=CHANGE).status_code == 409
    assert c.post("/api/commands/99/stop", headers=CHANGE).status_code == 409
    assert c.post(f"/api/commands/{id}/stop", headers={"Origin": ORIGIN}).status_code == 403


# --- train ------------------------------------------------------------------------------------


def test_train_names_the_run_itself_and_never_asks(project, commands):
    c = client(project, commands)
    (project / "runs" / "001-yolo26m").mkdir()

    response = post(c, "/api/commands/train", {"family": "yolo", "note": "--fixed boxes", "val": 0.25})
    detail = finished(c, commands, response)

    assert response.json()["run"] == detail["run"] == "002-yolo26m"
    assert args_of(detail) == [
        "train", "yolo", "--name=002-yolo26m", "--note=--fixed boxes", "--val=0.25", "-y", "--", str(project)]


def test_train_takes_a_model_and_a_name(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/train", {
        "family": "rt-detr", "model": "rtdetr-x", "name": "big", "count": 300, "seed": 1, "backgrounds": 0}))

    assert args_of(detail) == ["train", "rt-detr", "--model=rtdetr-x", "--name=big", "--backgrounds=0.0",
                               "--count=300", "--seed=1", "-y", "--", str(project)]


def test_train_passes_the_training_settings_a_run_may_change(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/train", {
        "family": "rt-detr", "options": {"lr0": 0.0002, "batch": 16, "epochs": 200, "patience": 50, "imgsz": 960,
                                         "weight_decay": 0.001}}))

    assert args_of(detail)[-9:-3] == ["--epochs=200", "--patience=50", "--imgsz=960", "--batch=16", "--lr0=0.0002",
                                      "--weight-decay=0.001"]


def test_train_passes_a_batch_below_one_as_a_share_of_gpu_memory(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/train", {"family": "yolo", "options": {"batch": 0.7}}))

    assert "--batch=0.7" in args_of(detail)


@pytest.mark.parametrize(("body", "status"), [
    ({"family": "yolo", "options": {"batch": 1.5}}, 400), ({"family": "yolo", "options": {"imgsz": 650}}, 400),
    ({"family": "yolo", "options": {"epochs": 0}}, 400), ({"family": "yolo", "options": {"batch": 0}}, 400),
    ({"family": "yolo", "options": {"lr0": 0.001}}, 400), ({"family": "yolo", "options": {"momentum": 0.9}}, 400),
    ({"family": "yolo", "options": {"optimizer": "Lion"}}, 400), ({"family": "yolo", "epochs": 200}, 422),
])
def test_train_refuses_a_training_setting_it_cannot_train_with(project, commands, body, status):
    response = post(client(project, commands), "/api/commands/train", body)

    assert response.status_code == status
    assert commands.list() == []


def test_train_passes_only_labels(project, commands):
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/train", {"family": "yolo", "only_labels": ["dog", "cat"]}))

    assert "--only-labels=dog,cat" in args_of(detail)


def a_sized_cat(project, size="big"):
    pool = Pool.open(project / "pool")
    pool.add_attribute("cat", "size", ["big", "small"])
    pool.save_annotation("001.jpg", [Box("cat", 0.5, 0.5, 0.2, 0.2).with_value("size", size) if size else
                                     Box("cat", 0.5, 0.5, 0.2, 0.2)])


def test_train_passes_the_labels_trained_by_an_attribute(project, commands):
    a_sized_cat(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/train", {"family": "yolo", "by_attribute": {"cat": "size"}}))

    assert "--classes=cat:size" in args_of(detail)


@pytest.mark.parametrize(("by", "size", "status"), [
    ({"cat": "colour"}, "big", 400), ({"fox": "size"}, "big", 400), ({"cat": "size"}, None, 409),
])
def test_train_by_an_attribute_is_refused_before_it_starts(project, commands, by, size, status):
    a_sized_cat(project, size)

    response = post(client(project, commands), "/api/commands/train", {"family": "yolo", "by_attribute": by})

    assert response.status_code == status
    assert commands.list() == []


SIZES = {"big_cat": {"label": "cat", "values": {"size": "big"}},
         "small_cat": {"label": "cat", "values": {"size": "small"}}}


def test_train_passes_a_class_map_it_keeps_in_the_project(project, commands):
    a_sized_cat(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/train",
                                        {"family": "yolo", "name": "007-sizes", "class_map": SIZES}))

    kept = project / "class_maps" / "007-sizes.json"
    assert f"--classes-file={kept}" in args_of(detail)
    assert list(json.loads(kept.read_text())) == ["big_cat", "small_cat"]  # in class-ID order
    assert json.loads(kept.read_text())["big_cat"] == SIZES["big_cat"]


@pytest.mark.parametrize(("body", "size", "status"), [
    ({"class_map": {"x": {"label": "fox"}}}, "big", 400),
    ({"class_map": SIZES, "only_labels": ["cat"]}, "big", 400),
    ({"class_map": SIZES, "by_attribute": {"cat": "size"}}, "big", 400),
    ({"class_map": {"x": {"label": "cat", "colour": "red"}}}, "big", 422),
    ({"class_map": {"big_cat": SIZES["big_cat"]}}, "small", 409),  # the small cat is in no class
    ({"class_map": SIZES}, None, 409),  # unset
])
def test_train_with_a_class_map_is_refused_before_it_starts(project, commands, body, size, status):
    a_sized_cat(project, size)

    response = post(client(project, commands), "/api/commands/train", {"family": "yolo", **body})

    assert response.status_code == status
    assert commands.list() == []
    assert not (project / "class_maps").exists()


def test_a_class_map_preview_counts_each_class_and_the_boxes_in_none(project, commands):
    a_sized_cat(project, "small")
    c = client(project, commands)

    preview = post(c, "/api/class-map/preview", {"class_map": {"big_cat": SIZES["big_cat"]}}).json()

    assert preview == {"problem": None, "classes": [{"name": "big_cat", "label": "cat", "boxes": 0}],
                       "unheld": [{"label": "cat", "values": {"size": "small"}, "boxes": 1}]}
    refused = post(c, "/api/class-map/preview", {"class_map": {"x": {"label": "fox"}}}).json()
    assert "not in the Label set" in refused["problem"]


def test_train_passes_without_folders(project, commands):
    c = client(project, commands)

    body = {"family": "yolo", "without_folders": ["/media/a", "by-hand"]}
    detail = finished(c, commands, post(c, "/api/commands/train", body))

    assert "--without-folders=/media/a,by-hand" in args_of(detail)


@pytest.mark.parametrize("body", [
    {"family": "detr"}, {"family": "yolo", "name": "a/b"}, {"family": "yolo", "name": "taken"},
    {"family": "yolo", "model": "/no/such/model.pt"}, {"family": "yolo", "only_labels": []},
    {"family": "yolo", "only_labels": ["a,b"]}, {"family": "yolo", "without_folders": []},
    {"family": "yolo", "without_folders": ["/a,/b"]},
])
def test_train_refuses_a_request_it_cannot_carry_out(project, commands, body):
    (project / "runs" / "taken").mkdir()

    assert post(client(project, commands), "/api/commands/train", body).status_code == 400


def test_train_refuses_while_another_run_is_running(project, commands):
    running = project / "runs" / "001-yolo26m"
    running.mkdir()

    with hold(running / "joda_train.lock", "joda train yolo cats -y", "busy"):
        response = post(client(project, commands), "/api/commands/train", {"family": "yolo"})

    assert response.status_code == 409
    assert "joda train yolo cats -y" in response.json()["detail"]


# --- inspect ----------------------------------------------------------------------------------


def exported_run(project, name="001-yolo26m", test_split=True, pool=None, family=None):
    run = project / "runs" / name
    training_set = run / "training_set"
    splits = ["train", "val", *(["test"] if test_split else [])]
    for split in splits:
        make_image(training_set / "images" / split, f"{split}.jpg")
        (training_set / "labels" / split).mkdir(parents=True)
        (training_set / "labels" / split / f"{split}.txt").write_text("")
    (training_set / "data.yaml").write_text(
        "".join(f"{split}: images/{split}\n" for split in splits) + "names:\n  0: cat\n  1: dog\n")
    (run / "weights").mkdir()
    onnx = run / "weights" / "best.onnx"
    onnx.write_bytes(b"onnx")
    record = {"training_set": str(training_set), "onnx": str(onnx), "pool": str(pool.resolve()) if pool else None,
              **({"family": family} if family else {})}
    (run / "joda_train.json").write_text(json.dumps(record))
    return run


def test_inspect_on_a_runs_test_split_and_the_marked_images_come_back(project, commands):
    run = exported_run(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/inspect", {"run": run.name, "min_confidence": 0.4}))

    assert args_of(detail) == ["inspect", "--min-confidence=0.4", "--", str(run / "weights" / "best.onnx"),
                               str(run / "training_set" / "images" / "test")]
    assert detail["marked"] == ["007.jpg", "012.jpg"]


def test_inspect_uses_val_when_the_training_set_has_no_test_split(project, commands):
    run = exported_run(project, test_split=False)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/inspect", {"run": run.name}))

    assert args_of(detail)[-1] == str(run / "training_set" / "images" / "val")


def test_inspect_on_the_pool_by_status_or_on_any_folder(project, commands, tmp_path):
    run = exported_run(project)
    c = client(project, commands)

    pool = finished(c, commands, post(c, "/api/commands/inspect", {
        "run": run.name, "on": "pool", "status": ["unannotated", "incomplete"]}))
    folder = finished(c, commands, post(c, "/api/commands/inspect", {
        "run": run.name, "on": "folder", "folder": str(tmp_path)}))

    onnx = str(run / "weights" / "best.onnx")
    assert args_of(pool) == ["inspect", "--status", "unannotated", "incomplete", "--", onnx, str(project / "pool")]
    assert args_of(folder) == ["inspect", "--", onnx, str(tmp_path)]


def test_inspect_can_show_only_the_mistakes(project, commands):
    run = exported_run(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/inspect", {"run": run.name, "on": "pool", "mistakes": True}))

    assert args_of(detail) == ["inspect", "--mistakes", "--", str(run / "weights" / "best.onnx"), str(project / "pool")]


def test_inspect_can_start_from_an_image(project, commands):
    run = exported_run(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/inspect",
                                        {"run": run.name, "on": "pool", "start_from": " b.jpg "}))

    assert args_of(detail) == ["inspect", "--start-from", "b.jpg", "--", str(run / "weights" / "best.onnx"),
                               str(project / "pool")]


def test_inspect_on_the_current_test_reserve_opens_the_pool(project, commands):
    run = exported_run(project, pool=project / "pool")
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/inspect", {"run": run.name, "on": "test_reserve",
                                                                     "mistakes": True}))

    assert args_of(detail) == ["inspect", "--test-reserve", "--mistakes", "--", str(run / "weights" / "best.onnx"),
                               str(project / "pool")]


def test_inspect_on_the_current_test_reserve_needs_a_run_trained_from_the_pool(project, commands, tmp_path):
    run = exported_run(project, pool=tmp_path / "elsewhere")
    c = client(project, commands)

    response = post(c, "/api/commands/inspect", {"run": run.name, "on": "test_reserve"})

    assert response.status_code == 409 and "not trained from this Project's Pool" in response.json()["detail"]
    assert commands.list() == []


def test_a_run_says_whether_it_was_trained_from_the_pool(project, commands, tmp_path):
    exported_run(project, "001-from-pool", pool=project / "pool")
    exported_run(project, "002-elsewhere", pool=tmp_path / "elsewhere")
    c = client(project, commands)

    assert c.get("/api/runs/001-from-pool").json()["from_pool"] is True
    assert c.get("/api/runs/002-elsewhere").json()["from_pool"] is False


def test_inspect_needs_an_onnx_model(project, commands):
    run = exported_run(project)
    (run / "weights" / "best.onnx").unlink()
    c = client(project, commands)

    assert post(c, "/api/commands/inspect", {"run": run.name}).status_code == 409
    assert post(c, "/api/commands/inspect", {"run": "no-such-run"}).status_code == 404
    assert commands.list() == []


# --- Quantized models (ADR 0048) ---------------------------------------------------------------


def quantized(run, precision="fp16", fingerprint="abc123"):
    """A Quantized model in `run`, as joda quantize leaves it."""
    folder = run / "models" / precision
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"half")
    overall = {"label": "all", "images": 3, "instances": 3, "precision": 0.9, "recall": 0.8, "map50": 0.6,
               "map50_95": 0.269, "f1": 0.85}
    (folder / "joda_model.json").write_text(json.dumps({
        "version": 1, "made": "2026-12-02T10:15:00", "precision": precision, "size_bytes": 4,
        "test": {"split": "test", "test_fingerprint": fingerprint, "overall": overall, "labels": [],
                 "confidence": 0.35},
        "baseline": {"overall": {**overall, "map50_95": 0.270}, "labels": [], "confidence": 0.34},
    }))
    return folder / "model.onnx"


def test_quantize_starts_joda_quantize_on_the_run(project, commands):
    run = exported_run(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/quantize", {"run": run.name}))

    assert args_of(detail) == ["quantize", "--precision", "fp16", "--", str(project), run.name]
    assert detail["run"] == run.name


def test_quantize_is_refused_while_a_run_trains_or_is_tested_and_for_a_run_without_an_export(project, commands):
    run = exported_run(project)
    other = exported_run(project, "002-yolo26m")
    c = client(project, commands)

    with hold(other / "joda_test.lock", "joda test cats 002-yolo26m", "{holder}"):
        busy = post(c, "/api/commands/quantize", {"run": run.name})
    (other / "weights" / "best.onnx").unlink()
    no_export = post(c, "/api/commands/quantize", {"run": other.name})

    assert busy.status_code == 409 and "joda test cats 002-yolo26m" in busy.json()["detail"]
    assert no_export.status_code == 409 and "no ONNX model to quantize" in no_export.json()["detail"]
    assert post(c, "/api/commands/quantize", {"run": "nothing"}).status_code == 404
    assert post(c, "/api/commands/quantize", {"run": run.name, "precision": "int4"}).status_code == 422
    assert commands.list() == []


def test_the_precisions_the_api_takes_are_the_ones_quantize_makes():
    from typing import get_args

    from joda.dashboard.models import Precision
    from joda.quantize import PRECISIONS

    assert get_args(Precision) == PRECISIONS


def test_inspect_can_use_a_runs_quantized_model(project, commands):
    run = exported_run(project)
    model = quantized(run)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/inspect", {"run": run.name, "precision": "fp16"}))

    assert args_of(detail) == ["inspect", "--", str(model), str(run / "training_set" / "images" / "test")]


def test_inspect_with_a_quantized_model_the_run_does_not_have_is_refused(project, commands):
    run = exported_run(project)
    c = client(project, commands)

    response = post(c, "/api/commands/inspect", {"run": run.name, "precision": "fp16"})

    assert response.status_code == 409 and "no FP16 model; quantize it first" in response.json()["detail"]


def test_a_run_shows_its_quantized_models_with_their_scores_against_the_export(project, commands):
    run = exported_run(project)
    model = quantized(run)
    (run / "models" / ".making-fp16-x1").mkdir()  # being made: not shown
    c = client(project, commands)

    [summary] = c.get("/api/runs").json()
    detail = c.get(f"/api/runs/{run.name}").json()

    assert summary["quantized"] == ["fp16"]
    [shown] = detail["quantized_models"]
    assert shown["precision"] == "fp16"
    assert shown["path"] == str(model)
    assert shown["made"] == "2026-12-02T10:15:00"
    assert (shown["size_bytes"], shown["export_size_bytes"]) == (4, 4)
    assert (shown["split"], shown["test_fingerprint"]) == ("test", "abc123")
    assert shown["scores"]["map50_95"] == 0.269 and shown["baseline"]["map50_95"] == 0.270
    assert (shown["confidence"], shown["baseline_confidence"]) == (0.35, 0.34)


def test_a_quantized_model_with_an_unreadable_record_shows_without_scores(project, commands):
    run = exported_run(project)
    model = quantized(run)
    (model.parent / "joda_model.json").write_text("{not json")

    [shown] = client(project, commands).get(f"/api/runs/{run.name}").json()["quantized_models"]

    assert shown["scores"] is None and shown["baseline"] is None and shown["size_bytes"] == 4


def test_a_run_being_quantized_says_so_apart_from_being_tested(project, commands):
    run = exported_run(project)
    c = client(project, commands)

    with hold(run / "joda_test.lock", f"joda quantize --precision fp16 -- {project} {run.name}", "{holder}"):
        [quantizing] = c.get("/api/runs").json()
    with hold(run / "joda_test.lock", f"joda test -- {project} {run.name}", "{holder}"):
        [testing] = c.get("/api/runs").json()

    assert (quantizing["testing"], quantizing["quantizing"]) == (True, True)
    assert (testing["testing"], testing["quantizing"]) == (True, False)


# --- INT8 and progress (ADR 0054) ---------------------------------------------------------------


def test_int8_is_offered_and_started_for_a_yolo_run_only(project, commands):
    yolo = exported_run(project, "001-yolo26m", family="yolo")
    detr = exported_run(project, "002-rf-detr-medium", family="rf-detr")
    c = client(project, commands)

    runs = {run["name"]: run for run in c.get("/api/runs").json()}
    assert runs[yolo.name]["quantizable"] == ["fp16", "int8"]
    assert runs[detr.name]["quantizable"] == ["fp16"]

    detail = finished(c, commands, post(c, "/api/commands/quantize", {"run": yolo.name, "precision": "int8"}))
    assert args_of(detail) == ["quantize", "--precision", "int8", "--", str(project), yolo.name]
    refused = post(c, "/api/commands/quantize", {"run": detr.name, "precision": "int8"})
    assert refused.status_code == 409 and "INT8 is made for YOLO runs only" in refused.json()["detail"]


def test_a_run_being_quantized_shows_its_progress_only_while_its_test_lock_is_held(project, commands):
    run = exported_run(project, family="yolo")
    c = client(project, commands)
    (run / "joda_progress.json").write_text(json.dumps({"step": "calibrating", "done": 40, "total": 1240}))

    with hold(run / "joda_test.lock", f"joda quantize --precision int8 -- {project} {run.name}", "{holder}"):
        [quantizing] = c.get("/api/runs").json()
    [left_behind] = c.get("/api/runs").json()

    assert quantizing["progress"] == {"step": "calibrating", "done": 40, "total": 1240}
    assert left_behind["progress"] is None


# --- stopping a Training run (ADR 0013) ----------------------------------------------------


@pytest.fixture
def start_train(project, tmp_path):
    """Start a fake `joda train` that holds a run's lock: in a session of its own, or in ours."""
    script = tmp_path / "bin" / "joda"
    script.parent.mkdir()
    script.write_text(FAKE_TRAIN)
    processes = []

    def start(name, own_session=True):
        run = project / "runs" / name
        run.mkdir(parents=True)
        processes.append(subprocess.Popen([sys.executable, str(script), "train", str(run)],
                                          start_new_session=own_session))
        deadline = time.monotonic() + 10
        while not (run / "ready").exists():
            assert time.monotonic() < deadline, "the fake train did not start"
            time.sleep(0.02)
        return run, processes[-1]

    yield start
    for process in processes:
        process.kill()
        process.wait()


@pytest.mark.parametrize("mode, sent", [("test", "SIGINT"), ("skip-test", "SIGTERM")])
def test_stop_signals_a_run_the_dashboard_started(project, commands, start_train, mode, sent):
    run, process = start_train("001-yolo26m")

    response = post(client(project, commands), f"/api/runs/{run.name}/stop", {"mode": mode})
    process.wait(10)

    assert response.status_code == 202
    assert (run / "signal").read_text() == sent


def test_a_run_started_in_a_terminal_can_only_be_stopped_without_testing(project, commands, start_train):
    run, process = start_train("001-yolo26m", own_session=False)
    c = client(project, commands)

    refused = post(c, f"/api/runs/{run.name}/stop", {"mode": "test"})
    stopped = post(c, f"/api/runs/{run.name}/stop", {"mode": "skip-test"})
    process.wait(10)

    assert refused.status_code == 409 and "terminal" in refused.json()["detail"]
    assert stopped.status_code == 202
    assert (run / "signal").read_text() == "SIGTERM"


def test_stop_refuses_a_run_that_is_not_running_or_a_lock_held_by_something_else(project, commands):
    c = client(project, commands)
    (project / "runs" / "001-yolo26m").mkdir()
    other = project / "runs" / "002-yolo26m"
    other.mkdir()

    not_running = post(c, "/api/runs/001-yolo26m/stop", {"mode": "skip-test"})
    with hold(other / "joda_train.lock", "joda train yolo cats -y", "busy"):  # held by pytest, not joda train
        not_train = post(c, "/api/runs/002-yolo26m/stop", {"mode": "skip-test"})

    assert not_running.status_code == 409 and "not running" in not_running.json()["detail"]
    assert not_train.status_code == 409 and "no longer a joda train" in not_train.json()["detail"]
    assert post(c, "/api/runs/nothing/stop", {"mode": "test"}).status_code == 404


# --- deleting a Training run (ADR 0020) ----------------------------------------------------


def delete(c, name, **headers):
    return c.delete(f"/api/runs/{name}", headers={**CHANGE, **headers})


def test_delete_removes_a_finished_runs_folder_and_nothing_else(project, commands, tmp_path):
    outside = tmp_path / "elsewhere" / "training_set"
    outside.mkdir(parents=True)
    run = project / "runs" / "001-yolo26m"
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.pt").write_bytes(b"weights")
    (run / "joda_train.json").write_text(json.dumps({"training_set": str(outside)}))
    keep = project / "runs" / "002-yolo26m"
    keep.mkdir()
    c = client(project, commands)

    response = delete(c, "001-yolo26m")

    assert response.status_code == 204
    assert sorted(p.name for p in (project / "runs").iterdir()) == ["002-yolo26m"]
    assert outside.is_dir()
    assert [r["name"] for r in c.get("/api/runs").json()] == ["002-yolo26m"]


def test_delete_leaves_a_line_in_the_project_log_saying_what_the_run_was(project, commands):
    from joda.project_log import read_events

    run = project / "runs" / "001-yolo26m"
    run.mkdir(parents=True)
    (run / "joda_train.json").write_text(json.dumps({
        "family": "yolo", "model": "yolo26m.pt", "note": "first try", "date": "2026-11-03T10:00:00",
        "metrics": {"split": "test", "overall": {"label": "all", "images": 10, "instances": 12, "precision": 0.9,
                                                "recall": 0.8, "map50": 0.85, "map50_95": 0.61, "f1": 0.84}},
    }))

    assert delete(client(project, commands), "001-yolo26m").status_code == 204

    [event] = read_events(project)
    assert (event["event"], event["run"], event["model"], event["note"]) == (
        "delete-run", "001-yolo26m", "yolo26m.pt", "first try")
    assert (event["trained"], event["state"], event["map50_95"]) == ("2026-11-03T10:00:00", "finished", 0.61)
    assert event["started"] and event["ended"]


def test_delete_takes_a_crashed_run_whose_lock_was_left_behind(project, commands):
    run = project / "runs" / "001-yolo26m"
    run.mkdir(parents=True)
    (run / "joda_train.lock").write_text('{"pid": 1, "started": null, "command": "joda train"}\n')

    assert delete(client(project, commands), "001-yolo26m").status_code == 204
    assert not run.exists()


def test_delete_refuses_a_running_run(project, commands, start_train):
    run, _ = start_train("001-yolo26m")

    refused = delete(client(project, commands), "001-yolo26m")

    assert refused.status_code == 409 and "stop it first" in refused.json()["detail"]
    assert (run / "ready").exists()


def test_delete_of_an_unknown_run_is_404(project, commands):
    assert delete(client(project, commands), "nothing").status_code == 404


@pytest.mark.parametrize("headers", [{"X-Joda": ""}, {"Origin": "http://127.0.0.1:9999"}])
def test_only_the_dashboards_own_page_can_delete_a_run(project, commands, headers):
    run = project / "runs" / "001-yolo26m"
    run.mkdir(parents=True)

    assert delete(client(project, commands), "001-yolo26m", **headers).status_code == 403
    assert run.is_dir()


def test_a_run_names_the_runs_that_started_from_its_weights(project, commands):
    base = project / "runs" / "001-yolo26m"
    (base / "weights").mkdir(parents=True)
    best = base / "weights" / "best.pt"
    for name, record in [
        ("002-best", {"pretrained": str(best), "model": str(best)}),
        ("004-fresh", {"pretrained": "/cache/yolo26m.pt", "model": "yolo26m.pt"}),
    ]:
        (project / "runs" / name).mkdir()
        (project / "runs" / name / "joda_train.json").write_text(json.dumps(record))

    detail = client(project, commands).get("/api/runs/001-yolo26m").json()

    assert detail["trained_from_it"] == ["002-best"]


@pytest.mark.parametrize("args, expected", [
    (["/usr/bin/python3", "/home/x/.venv/bin/joda", "train", "yolo", "cats"], True),
    (["/usr/bin/python3", "-m", "joda", "train", "yolo", "cats"], True),
    (["/usr/bin/python3", "-m", "joda", "annotate", "cats"], False),
    (["/usr/bin/python3", "-m", "pytest", "tests"], False),
    (["vim", "train"], False),
    ([], False),
])
def test_is_joda_train(args, expected):
    assert is_joda_train(args) is expected


def test_the_signals_reach_a_train_started_as_the_dashboard_starts_it():
    # start_new_session makes the process lead its own group, which "stop and test" relies on.
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        assert os.getpgid(process.pid) == process.pid
    finally:
        os.kill(process.pid, signal.SIGKILL)
        process.wait()


# --- the folder dialog ------------------------------------------------------------------------


def test_the_folder_dialog_answers_with_the_chosen_folder_or_none(project, commands):
    c = client(project, commands)

    chosen = post(c, "/api/pick-folder", {"title": "Source folder", "start": "/home"})
    cancelled = post(c, "/api/pick-folder", {"title": "cancel"})
    broken = post(c, "/api/pick-folder", {"title": "broken"})

    assert chosen.status_code == 200 and chosen.json() == {"path": "/home/someone/photos"}
    assert cancelled.json() == {"path": None}
    assert broken.status_code == 500 and "no display" in broken.json()["detail"]


# --- testing runs again (ADR 0023) ----------------------------------------------------------


def a_run_with_weights(project, name="001-yolo26m"):
    run = project / "runs" / name
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "best.pt").write_bytes(b"weights")
    (run / "joda_train.json").write_text(json.dumps({"family": "yolo", "labels": ["cat", "dog"]}))
    return run


def test_test_starts_joda_test_on_the_runs_named(project, commands):
    a_run_with_weights(project, "001-yolo26m")
    a_run_with_weights(project, "002-yolo26m")
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/test", {"runs": ["002-yolo26m", "001-yolo26m"]}))

    assert args_of(detail) == ["test", "--", str(project), "002-yolo26m", "001-yolo26m"]


def test_test_is_refused_while_a_run_trains_or_is_tested_and_for_a_run_without_weights(project, commands):
    run = a_run_with_weights(project)
    (project / "runs" / "002-yolo26m").mkdir()
    c = client(project, commands)

    with hold(project / "runs" / "002-yolo26m" / "joda_test.lock", "joda test cats 002-yolo26m", "{holder}"):
        busy = post(c, "/api/commands/test", {"runs": [run.name]})
    no_weights = post(c, "/api/commands/test", {"runs": ["002-yolo26m"]})

    assert busy.status_code == 409 and "joda test cats 002-yolo26m" in busy.json()["detail"]
    assert no_weights.status_code == 400 and "no weights/best.pt" in no_weights.json()["detail"]
    assert post(c, "/api/commands/test", {"runs": ["nothing"]}).status_code == 404
    assert post(c, "/api/commands/test", {"runs": []}).status_code == 422


def test_test_is_refused_for_a_run_from_an_earlier_reserve_draw(project, commands):
    from joda.box import Box
    from joda.pool import Pool, TestReserve

    a_run_with_weights(project)  # its record does not say: draw 1
    pool = Pool.create(project / "pool", ["cat", "dog"], {"a.jpg": [Box("cat", 0.5, 0.5, 0.2, 0.2)]},
                       reserve=TestReserve(not_reserved={"a.jpg"}))
    pool.reshuffle(pool.plan_reshuffle(), "2026-11-27T10:00:00")
    c = client(project, commands)

    refused = post(c, "/api/commands/test", {"runs": ["001-yolo26m"]})

    assert refused.status_code == 409
    assert "trained under Reserve draw 1, before the Test reserve was reshuffled" in refused.json()["detail"]
    assert commands.list() == []


def test_delete_refuses_a_run_being_tested(project, commands):
    run = a_run_with_weights(project)
    c = client(project, commands)

    with hold(run / "joda_test.lock", "joda test cats 001-yolo26m", "{holder}"):
        assert c.get("/api/runs").json()[0]["testing"] is True
        refused = delete(c, run.name)

    assert refused.status_code == 409 and "being tested" in refused.json()["detail"]
    assert run.is_dir()
    assert c.get("/api/runs").json()[0]["testing"] is False


def test_a_run_shows_its_newest_test_and_lists_every_test(project, commands):
    run = a_run_with_weights(project)
    scores = {"precision": 0.8, "recall": 0.7, "map50": 0.85, "map50_95": 0.5}
    newer = {**scores, "map50_95": 0.6, "f1": 0.7}
    (run / "joda_train.json").write_text(json.dumps({
        "family": "yolo", "labels": ["cat"], "ended": "2026-11-20T10:00:00", "test_fingerprint": "old",
        "metrics": {"split": "test", "overall": {"label": "all", "images": 9, "instances": 9, **scores},
                    "labels": [{"label": "cat", "images": 9, "instances": 9, **scores}]},
        "tests": [{"date": "2026-11-22T10:00:00", "split": "test", "test_fingerprint": "new", "images": 12,
                   "overall": {"label": "all", "images": 12, "instances": 12, **newer},
                   "labels": [{"label": "cat", "images": 12, "instances": 12, **newer}], "confidence": 0.2},
                  "not a test"],
    }))
    c = client(project, commands)

    summary = c.get("/api/runs").json()[0]
    detail = c.get(f"/api/runs/{run.name}").json()

    assert summary["scores"]["map50_95"] == 0.6 and summary["test_fingerprint"] == "new"
    assert summary["confidence"] == 0.2
    assert [(t["by"], t["test_fingerprint"], t["images"]) for t in detail["tests"]] == [
        ("train", "old", 9), ("test", "new", 12)]
    assert detail["label_scores"][0]["map50_95"] == 0.6
    assert detail["current_fingerprint"] is None  # the Pool has no annotated images: no test Split


# --- reshuffling the Test reserve (ADR 0035) ----------------------------------------------------


def a_pool_to_reshuffle(project):
    """Ten images with Boxes not reserved, and one reserved: a draw at 10 % takes one of the ten."""
    from joda.box import Box
    from joda.pool import Pool, TestReserve

    names = [f"{n:03d}.jpg" for n in range(3, 13)]
    boxes = {name: [Box("cat", 0.5, 0.5, 0.2, 0.2)] for name in [*names, "r.jpg"]}
    reserve = TestReserve(reserved={"r.jpg"}, not_reserved=set(names))
    Pool.create(project / "pool", ["cat", "dog"], boxes, reserve=reserve)


def test_the_reshuffle_preview_says_what_would_move_and_which_runs_stop_being_scored(project, commands):
    a_pool_to_reshuffle(project)
    a_run_with_weights(project)  # trained under draw 1, the current one
    c = client(project, commands)

    preview = c.get("/api/reshuffle")

    assert preview.status_code == 200, preview.text
    assert preview.json() == {"draw": 2, "fraction": DEFAULT_RESERVE_FRACTION, "background_ratio": "proportional",
                              "into": 1,
                              "into_with_boxes": 1, "out_of": 1, "scored_runs": ["001-yolo26m"], "warnings": []}
    assert commands.list() == []  # nothing was drawn or started


def test_reshuffle_starts_joda_reshuffle_without_asking(project, commands):
    a_pool_to_reshuffle(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/reshuffle"))

    assert args_of(detail) == ["reshuffle", "-y", "--", str(project)]


def test_reshuffle_is_refused_while_the_pool_is_open_or_a_run_trains_or_is_tested(project, commands):
    a_pool_to_reshuffle(project)
    run = a_run_with_weights(project)
    c = client(project, commands)

    with hold_pool(project / "pool", "joda annotate cats"):
        pool_open = [c.get("/api/reshuffle"), post(c, "/api/commands/reshuffle")]
    with hold(run / "joda_test.lock", "joda test cats 001-yolo26m", "{holder}"):
        testing = [c.get("/api/reshuffle"), post(c, "/api/commands/reshuffle")]

    for answer in pool_open:
        assert answer.status_code == 409 and "joda annotate cats" in answer.json()["detail"]
    for answer in testing:
        assert answer.status_code == 409 and "joda test cats 001-yolo26m" in answer.json()["detail"]
    assert commands.list() == []


def test_the_reshuffle_preview_refuses_a_pool_without_images_with_boxes(project, commands):
    response = client(project, commands).get("/api/reshuffle")

    assert response.status_code == 409
    assert "no annotated images with Boxes" in response.json()["detail"]


def test_the_reshuffle_preview_and_reshuffle_take_new_settings(project, commands):
    a_pool_to_reshuffle(project)
    c = client(project, commands)

    preview = c.get("/api/reshuffle", params={"fraction": 0.3})
    detail = finished(c, commands, post(c, "/api/commands/reshuffle", {"fraction": 0.3, "background_ratio": 0.05}))

    assert preview.status_code == 200, preview.text
    settings = preview.json()
    assert (settings["fraction"], settings["background_ratio"], settings["into"]) == (0.3, "proportional", 3)
    assert args_of(detail) == ["reshuffle", "--reserve=0.3", "--reserve-backgrounds=0.05", "-y", "--", str(project)]


def test_the_reshuffle_preview_and_reshuffle_take_a_proportional_background_ratio(project, commands):
    a_pool_to_reshuffle(project)
    c = client(project, commands)

    preview = c.get("/api/reshuffle", params={"background_ratio": "proportional"})
    detail = finished(c, commands, post(c, "/api/commands/reshuffle", {"background_ratio": "proportional"}))

    assert preview.status_code == 200, preview.text
    assert preview.json()["background_ratio"] == "proportional"
    assert args_of(detail) == ["reshuffle", "--reserve-backgrounds=proportional", "-y", "--", str(project)]


def test_a_background_ratio_given_that_cannot_be_reached_is_refused_with_the_highest_one(project, commands):
    a_pool_to_reshuffle(project)  # no Background images at all

    response = client(project, commands).get("/api/reshuffle", params={"fraction": 0.3, "background_ratio": 0.5})

    assert response.status_code == 409
    assert "needs 3 Background images" in response.json()["detail"]


@pytest.mark.parametrize("settings", [{"fraction": 1}, {"background_ratio": -0.1}, {"fraction": "half"},
                                      {"background_ratio": "half"}, {"fraction": "proportional"}])
def test_reshuffle_settings_outside_0_to_below_1_are_refused(project, commands, settings):
    a_pool_to_reshuffle(project)
    c = client(project, commands)

    assert c.get("/api/reshuffle", params=settings).status_code == 422
    assert post(c, "/api/commands/reshuffle", settings).status_code == 422
    assert post(c, "/api/commands/reshuffle", {"reserve": 0.2}).status_code == 422  # only the two settings
    assert commands.list() == []


# --- Attributes and Sort Boxes (ADR 0050) ----------------------------------------------------------


def with_dog_boxes(project):
    from joda.box import Box
    from joda.pool import Pool

    pool = Pool.open(project / "pool")
    pool.save_annotation("001.jpg", [Box("dog", 0.5, 0.5, 0.2, 0.2)])
    pool.save_annotation("002.jpg", [])
    pool.add_attribute("dog", "size", ["big", "small"])
    return pool


def test_sort_boxes_starts_on_a_device_or_in_its_window(project, commands):
    with_dog_boxes(project)
    c = client(project, commands)

    detail = finished(c, commands, post(c, "/api/commands/sort-boxes",
                                        {"label": "dog", "attribute": "size", "remote": True}))
    assert args_of(detail) == ["sort-boxes", "--label=dog", "--attribute=size", "--remote", "--",
                               str(project / "pool")]
    detail = finished(c, commands, post(c, "/api/commands/sort-boxes", {"label": "dog", "attribute": "size"}))
    assert args_of(detail) == ["sort-boxes", "--label=dog", "--attribute=size", "--", str(project / "pool")]


@pytest.mark.parametrize("body, status", [
    ({"label": "dog", "attribute": "colour", "remote": True}, 400),
    ({"label": "cat", "attribute": "size", "remote": True}, 400),
])
def test_sort_boxes_is_refused_at_once_as_the_command_would(project, commands, body, status):
    with_dog_boxes(project)
    response = post(client(project, commands), "/api/commands/sort-boxes", body)

    assert response.status_code == status, response.text
    assert commands.list() == []


def test_sort_boxes_with_nothing_unset_is_refused(project, commands):
    from joda.box import Box

    pool = with_dog_boxes(project)
    dog = Box("dog", 0.5, 0.5, 0.2, 0.2)
    pool.replace_box("001.jpg", dog, dog.with_value("size", "big"))
    response = post(client(project, commands), "/api/commands/sort-boxes", {"label": "dog", "attribute": "size"})
    assert response.status_code == 409 and "nothing to sort" in response.json()["detail"]


def test_the_config_gives_the_choices_an_attribute_has(project, commands):
    assert client(project, commands).get("/api/config").json()["attributes"] == {"min_choices": 2, "max_choices": 6}


def test_the_log_shows_attribute_changes_and_sort_sessions(project, commands):
    from joda.project_log import append_event

    append_event(project / "pool", {"event": "attribute", "action": "add", "started": "2026-11-29T09:00:00",
                                    "ended": "2026-11-29T09:00:00", "command": "joda attribute add", "label": "dog",
                                    "attribute": "size", "choices": ["big", "small"], "boxes": 0})
    append_event(project / "pool", {"event": "sort-boxes", "started": "2026-11-29T10:00:00",
                                    "ended": "2026-11-29T10:05:00", "command": "joda sort-boxes", "label": "dog",
                                    "attribute": "size", "sorted": 3, "deleted": 1, "skipped": 0, "left": 2})
    added, sorted_ = client(project, commands).get("/api/log").json()[-2:]

    assert {k: added[k] for k in ("event", "action", "label", "attribute", "choices", "boxes")} == {
        "event": "attribute", "action": "add", "label": "dog", "attribute": "size", "choices": ["big", "small"],
        "boxes": 0}
    assert {k: sorted_[k] for k in ("event", "label", "attribute", "sorted", "deleted", "skipped", "left")} == {
        "event": "sort-boxes", "label": "dog", "attribute": "size", "sorted": 3, "deleted": 1, "skipped": 0,
        "left": 2}
