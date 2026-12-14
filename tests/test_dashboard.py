"""The Dashboard's API (ADR 0012): what it reads from a Project, and who it answers."""

import json
import random
import socket

import pytest

pytest.importorskip("fastapi")

from conftest import make_image  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from joda.box import Box  # noqa: E402
from joda.cli import main  # noqa: E402
from joda.dashboard.app import create_app  # noqa: E402
from joda.dashboard.serve import listen, listen_from, serve  # noqa: E402
from joda.errors import JodaError  # noqa: E402
from joda.lock import hold  # noqa: E402
from joda.pool import Pool  # noqa: E402
from joda.project import init_project  # noqa: E402
from joda.structure import current_test_fingerprint  # noqa: E402

TOKEN = "s3cret"
PORT = 8359
SCORES = {"precision": 0.8, "recall": 0.7, "map50": 0.85, "map50_95": 0.5}


def project(tmp_path):
    folder = tmp_path / "cats"
    init_project(folder, ["cat", "dog"])
    pool_dir = folder / "pool"
    for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"]:
        make_image(pool_dir, name)
    # nearly every image with Boxes is reserved, and the seed makes it so for a.jpg
    pool = Pool.open(pool_dir, rng=random.Random(0))
    pool.set_reserve_settings(0.99, 0.0)
    pool.save_annotation("a.jpg", [Box("cat", .5, .5, .2, .2), Box("cat", .2, .2, .1, .1), Box("dog", .7, .7, .1, .1)])
    pool.save_annotation("b.jpg", [])
    pool.discard("c.jpg")
    pool = Pool.open(pool_dir, labels=["cat", "dog", "bird"])  # a.jpg and b.jpg are Incomplete now...
    pool.save_annotation("b.jpg", [])  # ...until checked again
    return folder


def run_folder(folder, name, record=None, results=None):
    run_dir = folder / "runs" / name
    run_dir.mkdir(parents=True)
    if record is not None:
        (run_dir / "joda_train.json").write_text(json.dumps(record))
    if results is not None:
        (run_dir / "results.csv").write_text(results)
    return run_dir


def record(**changes):
    return {
        "date": "2026-11-21T10:00:00", "command": "joda train yolo cats -y", "note": "first try",
        "family": "yolo", "model": "yolo26m.pt", "training_set": "/x/training_set",
        "test_fingerprint": "0123456789abcdef", "settings": {"epochs": 150, "device": "0"},
        "trainer": "ultralytics", "interrupted": False, "trainer_version": "8.4.215",
        "metrics": {"split": "test", "overall": {"label": "all", "images": None, "instances": 3, **SCORES},
                    "labels": [{"label": "dog", "images": 1, "instances": 3, **SCORES}]},
        "onnx": "/x/best.onnx", **changes,
    }


def client(folder, page=None, signed_in=True):
    c = TestClient(create_app(folder, TOKEN, PORT, page=page), base_url=f"http://127.0.0.1:{PORT}")
    if signed_in:
        c.cookies.set(f"joda_token_{PORT}", TOKEN)
    return c


# --- who it answers ------------------------------------------------------------------------


def test_the_token_link_signs_in_with_a_strict_cookie_and_leaves_the_address_bar(tmp_path):
    c = client(project(tmp_path), signed_in=False)

    response = c.get(f"/signin?token={TOKEN}", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"joda_token_{PORT}={TOKEN};")
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert c.get("/api/project").status_code == 200


def test_the_api_refuses_requests_without_the_token(tmp_path):
    c = client(project(tmp_path), signed_in=False)

    assert c.get("/api/project").status_code == 401
    assert c.get("/api/runs").status_code == 401
    c.cookies.set(f"joda_token_{PORT}", "guess")
    assert c.get("/api/runs").status_code == 401
    assert c.get("/signin?token=guess", follow_redirects=False).status_code == 401
    assert c.get("/signin", follow_redirects=False).status_code == 401


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "192.168.1.5:8359"])
def test_other_host_names_are_refused_against_dns_rebinding(tmp_path, host):
    c = client(project(tmp_path))

    assert c.get("/api/project", headers={"Host": host}).status_code == 400


def test_localhost_is_a_local_host_too(tmp_path):
    c = client(project(tmp_path))

    assert c.get("/api/project", headers={"Host": f"localhost:{PORT}"}).status_code == 200


# --- the Pool ------------------------------------------------------------------------------


def test_the_project_summary_counts_the_pool(tmp_path):
    project_ = client(project(tmp_path)).get("/api/project").json()
    summary = project_["pool"]

    assert project_["name"] == "cats"
    assert summary["labels"] == ["cat", "dog", "bird"]
    assert summary["images"] == {"total": 5, "annotated": 0, "background": 1, "incomplete": 1,
                                 "unannotated": 2, "discarded": 1}
    # a.jpg was checked for cat and dog before bird was added; b.jpg for all three
    no_attributes = {"attributes": []}
    assert summary["label_counts"] == [
        {"label": "cat", "boxes": 2, "images": 1, "checked": 2, "to_check": 0, **no_attributes},
        {"label": "dog", "boxes": 1, "images": 1, "checked": 2, "to_check": 0, **no_attributes},
        {"label": "bird", "boxes": 0, "images": 0, "checked": 1, "to_check": 1, **no_attributes},
    ]
    assert summary["open_in"] is None
    assert summary["test_reserve"]["reserved_with_boxes"] == 1
    assert summary["test_reserve"]["undecided"] == 0
    assert summary["missing"] == 0


def test_a_damaged_metadata_file_is_an_error_with_its_reason(tmp_path):
    folder = project(tmp_path)
    (folder / "pool" / "joda_metadata.json").write_text("{")

    response = client(folder).get("/api/project")

    assert response.status_code == 500
    assert "joda_metadata.json" in response.json()["detail"]


# --- Training runs -------------------------------------------------------------------------


def test_runs_are_listed_by_name_with_their_state(tmp_path):
    folder = project(tmp_path)
    run_folder(folder, "001-yolo26m", record())
    run_folder(folder, "002-yolo26m", record(interrupted=True, metrics=None, onnx=None))
    run_folder(folder, "003-yolo26m")  # failed before the first epoch
    crashed = run_folder(folder, "004-yolo26m")
    (crashed / "joda_train.lock").write_text('{"pid": 1}\n')
    running = run_folder(folder, "005-yolo26m")
    (folder / "runs" / "yolo26m.pt").write_bytes(b"pretrained weights Ultralytics downloaded")

    with hold(running / "joda_train.lock", "joda train yolo cats -y", "busy"):
        runs = client(folder).get("/api/runs").json()

    assert [(r["name"], r["state"]) for r in runs] == [
        ("001-yolo26m", "finished"), ("002-yolo26m", "stopped"), ("003-yolo26m", "failed"),
        ("004-yolo26m", "crashed"), ("005-yolo26m", "running"),
    ]
    assert runs[0]["scores"]["map50"] == 0.85 and runs[0]["onnx"] is True
    assert runs[0]["note"] == "first try"
    assert runs[1]["scores"] is None
    assert runs[4]["pid"] is not None and runs[4]["date"]


def test_a_run_shows_its_scores_per_label_and_its_epochs_so_far(tmp_path):
    folder = project(tmp_path)
    results = (
        "                  epoch,      train/box_loss,  metrics/precision(B),     metrics/recall(B),"
        "      metrics/mAP50(B),   metrics/mAP50-95(B)\n"
        "                      1,              1.2345,                   0.5,                   0.4,"
        "                   0.3,                   0.2\n"
        "                      2,              1.1000,                   0.6,                   0.5,"
        "                   0.4,                   0.3\n"
        "                      3,              1.0\n"  # being written
    )
    run_folder(folder, "001-yolo26m", record(), results)

    run = client(folder).get("/api/runs/001-yolo26m").json()

    assert run["state"] == "finished"
    assert run["command"] == "joda train yolo cats -y"
    assert run["label_scores"][0]["label"] == "dog"
    assert [e["epoch"] for e in run["epochs"]] == [1, 2]  # the row being written is left out
    assert run["epochs"][1]["map50"] == 0.4
    assert run["epochs"][0]["values"]["train/box_loss"] == 1.2345


def test_an_rf_detr_run_shows_its_epochs_from_rfdetrs_metrics_csv(tmp_path):
    folder = project(tmp_path)
    run_dir = run_folder(folder, "002-rf-detr-medium", record(
        family="rf-detr", trainer="rfdetr", trainer_version="1.12.1", model="rf-detr-medium.pth"))
    (run_dir / "weights").mkdir()
    (run_dir / "weights" / "metrics.csv").write_text(  # as rfdetr 1.12.1 writes it: two rows an epoch
        "epoch,step,train/loss,val/mAP_50,val/mAP_50_95,val/precision,val/recall\n"
        "0,10,,0.9504,0.9454,0.5,0.5\n"
        "0,10,6.6337,,,,\n"
        "1,20,,0.9989,0.9905,0.5294,0.9687\n"
        "1,20,5.2942,,,,\n"
        "2,30,,0.96"  # being written
    )

    run = client(folder).get("/api/runs/002-rf-detr-medium").json()

    assert run["trainer"] == "rfdetr" and run["trainer_version"] == "1.12.1"
    assert [e["epoch"] for e in run["epochs"]] == [1, 2]  # rfdetr counts from 0
    assert run["epochs"][1]["map50_95"] == 0.9905 and run["epochs"][1]["recall"] == 0.9687
    assert run["epochs"][0]["values"]["train/loss"] == 6.6337  # the two rows merged


def test_a_run_shows_its_f1_and_the_confidence_threshold_it_was_measured_at(tmp_path):
    folder = project(tmp_path)
    tested = record()
    tested["metrics"]["confidence"] = 0.183
    tested["metrics"]["overall"]["f1"] = 0.75
    run_folder(folder, "001-yolo26m", tested)
    run_folder(folder, "002-yolo26m", record())  # tested before either was recorded

    runs = {r["name"]: r for r in client(folder).get("/api/runs").json()}

    assert runs["001-yolo26m"]["confidence"] == 0.183
    assert runs["001-yolo26m"]["scores"]["f1"] == 0.75
    assert runs["002-yolo26m"]["confidence"] is None
    assert runs["002-yolo26m"]["scores"]["f1"] is None


def test_a_run_shows_each_labels_own_threshold_and_hides_a_malformed_one(tmp_path):
    folder = project(tmp_path)
    tested = record()
    tested["metrics"]["labels"][0]["own"] = {"confidence": 0.31, "precision": 1.0, "recall": 0.9, "f1": 0.947}
    run_folder(folder, "001-yolo26m", tested)
    broken = record()
    broken["metrics"]["labels"][0]["own"] = {"confidence": 2, "precision": 1.0, "recall": 0.9, "f1": 0.947}
    run_folder(folder, "002-yolo26m", broken)

    c = client(folder)
    [dog] = c.get("/api/runs/001-yolo26m").json()["label_scores"]
    assert dog["own"] == {"confidence": 0.31, "precision": 1.0, "recall": 0.9, "f1": 0.947}
    [dog] = c.get("/api/runs/002-yolo26m").json()["label_scores"]
    assert dog["own"] is None and dog["map50"] is not None  # only its own threshold is hidden


def test_a_run_shows_how_many_images_each_split_of_its_training_set_had(tmp_path):
    folder = project(tmp_path)
    training_set = tmp_path / "training_set"
    training_set.mkdir()
    (training_set / "joda_structure.json").write_text(json.dumps({"counts": {"train": 80, "val": 20, "test": 12}}))
    run_folder(folder, "001-yolo26m", record(training_set=str(training_set)))
    run_folder(folder, "002-yolo26m", record())  # its Training set is gone

    c = client(folder)

    assert c.get("/api/runs/001-yolo26m").json()["split_counts"] == {"train": 80, "val": 20, "test": 12}
    assert c.get("/api/runs/002-yolo26m").json()["split_counts"] is None


def test_an_unknown_run_or_a_path_outside_runs_is_not_found(tmp_path):
    folder = project(tmp_path)
    c = client(folder)

    assert c.get("/api/runs/999-none").status_code == 404
    assert c.get("/api/runs/..%2Fpool").status_code == 404
    assert c.get("/api/nothing").status_code == 404


def test_a_damaged_record_shows_the_run_as_failed(tmp_path):
    folder = project(tmp_path)
    (run_folder(folder, "001-yolo26m") / "joda_train.json").write_text("not json")

    runs = client(folder).get("/api/runs").json()

    assert runs[0]["state"] == "failed"


# --- the Nudge -------------------------------------------------------------------------------


def with_model(folder, name, **changes):
    run_dir = run_folder(folder, name, record(**changes))
    (run_dir / "weights").mkdir()
    (run_dir / "weights" / "best.pt").write_bytes(b"weights")
    return run_dir


def log(folder, *events):
    with open(folder / "joda_log.jsonl", "a") as f:
        for ended, annotated, background, discarded in events:
            f.write(json.dumps({"event": "annotate", "started": ended, "ended": ended, "command": "joda annotate",
                                "annotated": annotated, "background": background, "discarded": discarded, "skipped": 0,
                                "added_labels": []}) + "\n")


def train_nudge(folder):
    return client(folder).get("/api/nudge").json()["train"]


def now_fingerprint(folder):
    return current_test_fingerprint(Pool.open(folder / "pool"), None)


def test_annotations_saved_after_the_newest_run_with_a_model_began_nudge(tmp_path):
    folder = project(tmp_path)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00", test_fingerprint=now_fingerprint(folder))
    log(folder, ("2026-11-20T09:00:00", 50, 5, 0),  # in that run's Training set
        ("2026-11-21T09:00:00", 30, 2, 1), ("2026-11-21T15:00:00", 7, 0, 0))

    assert train_nudge(folder) == {
        "kind": "new_data", "run": "001-yolo26m", "annotated": 37, "background": 2, "sessions": 2,
        "test_reserve_changed": False, "images_per_label": None, "draw": None,
    }


def test_a_changed_test_split_says_the_scores_will_not_be_comparable(tmp_path):
    folder = project(tmp_path)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00", test_fingerprint="0123456789abcdef")
    log(folder, ("2026-11-21T09:00:00", 3, 0, 0))

    assert train_nudge(folder)["test_reserve_changed"] is True


def test_a_failed_newer_run_does_not_silence_the_nudge(tmp_path):
    folder = project(tmp_path)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00")
    run_folder(folder, "002-yolo26m", record(date="2026-11-22T10:00:00", metrics=None))  # no model
    log(folder, ("2026-11-21T09:00:00", 3, 0, 0))

    assert train_nudge(folder)["run"] == "001-yolo26m"


def test_the_train_nudge_reads_each_runs_record_once(tmp_path, monkeypatch):
    from joda.dashboard import reading

    folder = project(tmp_path)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00")
    run_folder(folder, "002-yolo26m", record(date="2026-11-22T10:00:00", metrics=None))
    log(folder, ("2026-11-21T09:00:00", 3, 0, 0))
    read, read_record = [], reading.read_record
    monkeypatch.setattr(reading, "read_record", lambda run: read.append(run.name) or read_record(run))

    nudge = reading.train_nudge(folder, lambda labels: None, lambda: reading.pool_summary(folder / "pool"))

    assert nudge is not None and nudge.run == "001-yolo26m"
    assert sorted(read) == ["001-yolo26m", "002-yolo26m"]


@pytest.mark.parametrize("events", [
    [],
    [("2026-11-20T09:00:00", 30, 2, 0)],  # before the run began
    [("2026-11-21T09:00:00", 0, 0, 4)],  # only Discarded images
])
def test_no_new_annotations_no_nudge(tmp_path, events):
    folder = project(tmp_path)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00")
    log(folder, *events)

    assert train_nudge(folder) is None


def test_no_nudge_while_a_run_is_running(tmp_path):
    folder = project(tmp_path)
    log(folder, ("2026-11-21T09:00:00", 30, 2, 0))
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00")
    running = run_folder(folder, "002-yolo26m")
    with hold(running / "joda_train.lock", "joda train yolo cats -y", "busy"):
        assert train_nudge(folder) is None


def label_pool(tmp_path, cats, dogs):
    """A Project without runs, with `cats` images holding a cat and `dogs` holding a dog, some holding both."""
    folder = tmp_path / "pets"
    init_project(folder, ["cat", "dog"])
    pool = Pool.open(folder / "pool", rng=random.Random(0))
    for i in range(max(cats, dogs)):
        name = f"{i:03d}.jpg"
        make_image(folder / "pool", name)
        boxes = [Box("cat", .3, .3, .1, .1)] * (i < cats) + [Box("dog", .6, .6, .1, .1)] * (i < dogs)
        pool.save_annotation(name, boxes)
    return folder


@pytest.mark.parametrize(("cats", "dogs", "step"), [
    (49, 200, None), (50, 50, 50), (120, 99, 50), (100, 130, 100), (150, 151, 150), (400, 300, 150),
])
def test_without_a_model_the_label_with_fewest_images_decides_the_first_model_step(tmp_path, cats, dogs, step):
    folder = label_pool(tmp_path, cats, dogs)
    run_folder(folder, "001-yolo26m", record(metrics=None))  # failed: still no model

    nudged = train_nudge(folder)

    if step is None:
        assert nudged is None
    else:
        assert nudged["kind"] == "first_model" and nudged["images_per_label"] == step and nudged["run"] is None


def test_once_there_is_a_model_only_new_annotations_nudge(tmp_path):
    folder = label_pool(tmp_path, 60, 60)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00")

    assert train_nudge(folder) is None


def test_images_left_to_annotate_nudge_to_annotate_and_to_add_to_the_pool(tmp_path):
    folder = project(tmp_path)  # a.jpg Incomplete, d.jpg and e.jpg Unannotated

    nudged = client(folder).get("/api/nudge").json()

    assert nudged["annotate"] == {"unannotated": 2, "incomplete": 1}
    assert nudged["add_to_pool"] == {"left": 3, "limit": 100}


def test_an_empty_pool_nudges_to_add_to_it_but_not_to_annotate(tmp_path):
    folder = tmp_path / "empty"
    init_project(folder, ["cat"])

    nudged = client(folder).get("/api/nudge").json()

    assert nudged["annotate"] is None
    assert nudged["add_to_pool"] == {"left": 0, "limit": 100}


@pytest.mark.parametrize(("unannotated", "nudged"), [(99, True), (100, False)])
def test_the_add_to_pool_nudge_goes_away_at_100_images_left(tmp_path, unannotated, nudged):
    folder = tmp_path / "big"
    init_project(folder, ["cat"])
    for i in range(unannotated):
        make_image(folder / "pool", f"{i:03d}.jpg")

    body = client(folder).get("/api/nudge").json()

    assert body["annotate"] == {"unannotated": unannotated, "incomplete": 0}
    assert (body["add_to_pool"] is not None) is nudged


# --- the page ------------------------------------------------------------------------------


def test_without_a_built_page_a_placeholder_points_to_the_api(tmp_path):
    response = client(project(tmp_path), page=tmp_path / "no-page").get("/")

    assert response.status_code == 200
    assert "/api/project" in response.text and "/api/config" in response.text


def test_the_built_page_is_served_and_routes_fall_back_to_it(tmp_path):
    page = tmp_path / "static"
    (page / "assets").mkdir(parents=True)
    (page / "index.html").write_text("<!doctype html><title>page</title>")
    (page / "assets" / "index-abc123.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("outside")
    c = client(project(tmp_path), page=page)

    assert c.get("/").text.endswith("<title>page</title>")
    assert c.get("/").headers["cache-control"] == "no-cache"
    asset = c.get("/assets/index-abc123.js")
    assert asset.text == "console.log(1)" and "immutable" in asset.headers["cache-control"]
    assert c.get("/runs/001-yolo26m").text.endswith("<title>page</title>")  # the page's own routing
    assert "outside" not in c.get("/..%2Fsecret.txt").text


def test_the_schema_holds_the_models_the_front_end_types_come_from(tmp_path):
    schema = create_app(project(tmp_path), TOKEN, PORT).openapi()

    assert {"ProjectSummary", "RunSummary", "RunDetail", "Epoch", "Config", "Command", "InspectionState",
            "InspectionResult", "SortState", "SortCounts", "AnnotateState", "AnnotateCounts", "TrainQueue",
            "QueuedRun"} <= set(
        schema["components"]["schemas"])
    assert set(schema["paths"]) == {
        "/api/session", "/api/project", "/api/project/name", "/api/runs", "/api/runs/{name}", "/api/config",
        "/api/commands", "/api/commands/{id}", "/api/commands/{id}/stop", "/api/commands/add-to-pool",
        "/api/commands/annotate", "/api/commands/train", "/api/class-map/preview", "/api/commands/inspect",
        "/api/queue", "/api/queue/{id}", "/api/queue/order", "/api/queue/{id}/retry", "/api/queue/pause",
        "/api/queue/resume",
        "/api/commands/test",
        "/api/commands/quantize",
        "/api/upload-to-pool", "/api/runs/{name}/stop", "/api/pick-folder", "/api/log", "/api/nudge",
        "/api/reshuffle", "/api/commands/reshuffle", "/api/commands/sort-boxes", "/api/attributes",
        "/api/inspections", "/api/inspections/{id}", "/api/inspections/{id}/images/{position}",
        "/api/inspections/{id}/next", "/api/inspections/{id}/previous", "/api/inspections/{id}/threshold",
        "/api/inspections/{id}/mark", "/api/inspections/{id}/only-mistakes", "/api/inspections/{id}/tiles",
        "/api/inspections/{id}/stop-scan",
        "/api/sort-boxes", "/api/sort-boxes/images/{position}", "/api/sort-boxes/sort", "/api/sort-boxes/delete",
        "/api/sort-boxes/skip",
        "/api/sort-boxes/back", "/api/annotate", "/api/annotate/images/{position}", "/api/annotate/save",
        "/api/annotate/skip", "/api/annotate/discard", "/api/annotate/previous", "/api/pool/box-stats",
        "/api/pool/box-sizes",
    }
    ids = {op["operationId"] for path in schema["paths"].values() for op in path.values()}
    assert ids == {"getSession", "getProject", "setProjectName", "listRuns", "getRun", "getConfig", "listCommands",
                   "getCommand", "startAddToPool", "startAnnotate", "startTrain", "previewClassMap",
                   "getQueue", "queueTrain", "unqueueTrain", "orderQueue", "retryQueued", "pauseQueue",
                   "resumeQueue",
                   "startInspect", "startTest",
                   "startQuantize", "uploadToPool", "stopRun", "deleteRun", "pickFolder", "getLog", "getNudge",
                   "planReshuffle", "startReshuffle", "stopCommand", "startSortBoxes", "changeAttribute",
                   "openInspection", "listInspections", "getInspection", "getInspectionImage", "inspectNext",
                   "inspectPrevious", "setInspectionThreshold", "markInspectionImage", "setInspectionOnlyMistakes",
                   "setInspectionTiles", "stopInspectionScan", "closeInspection",
                   "openSortBoxes", "getSortBoxes", "getSortBoxesImage", "sortBox", "deleteSortedBox", "skipBox",
                   "sortBack", "closeSortBoxes", "openAnnotate", "getAnnotate", "getAnnotateImage",
                   "saveAnnotated", "skipImage", "discardImage", "annotatePrevious", "closeAnnotate",
                   "getBoxStats", "getBoxSizes"}
    assert "ErrorDetail" in schema["components"]["schemas"]


def test_the_api_docs_are_only_served_when_asked_for(tmp_path):
    folder = project(tmp_path)
    page = tmp_path / "no-page"

    assert client(folder, page=page).get("/docs").status_code == 404
    assert "swagger" not in client(folder, page=page).get("/openapi.json").text.lower()
    docs = TestClient(create_app(folder, TOKEN, PORT, page=page, api_docs=True), base_url=f"http://127.0.0.1:{PORT}")
    assert docs.get("/docs").status_code == 200
    assert docs.get("/openapi.json").json()["paths"]


def test_the_committed_schema_is_up_to_date():
    from pathlib import Path

    from joda.dashboard.schema import schema_json

    committed = Path(__file__).parent.parent / "frontend" / "openapi.json"
    assert committed.read_text() == schema_json(), (
        "the API changed: regenerate the front end's schema with "
        "'uv run python -m joda.dashboard.schema > frontend/openapi.json'"
    )


# --- joda serve ----------------------------------------------------------------------------


def test_serve_refuses_a_folder_that_is_not_a_project(tmp_path, capsys):
    code = main(["serve", str(tmp_path), "--no-browser"])

    assert code == 1
    assert "is not a Project" in capsys.readouterr().err


def test_listen_alone_refuses_a_taken_port(tmp_path):
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    try:
        with pytest.raises(JodaError, match=f"port {taken.getsockname()[1]} is in use"):
            listen(taken.getsockname()[1])
    finally:
        taken.close()


def test_serve_moves_on_from_a_taken_port_to_the_next_free_one_with_a_warning():
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    port = taken.getsockname()[1]
    warnings = []
    try:
        sock = listen_from(port, warnings.append)
        try:
            assert sock.getsockname()[1] > port
            assert warnings[0] == (f"joda serve: warning: port {port} is in use (maybe by another 'joda serve'); "
                                   f"trying {port + 1}")
            assert len(warnings) == sock.getsockname()[1] - port  # one for each port it passed
        finally:
            sock.close()
    finally:
        taken.close()


def test_the_server_listens_on_127_0_0_1_only(tmp_path):
    sock = listen(0)
    try:
        assert sock.getsockname()[0] == "127.0.0.1"
    finally:
        sock.close()


def test_serve_without_the_dashboard_extra_says_how_to_install_it(tmp_path, capsys, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "joda.dashboard.serve", None)  # as if uvicorn were missing

    code = main(["serve", str(project(tmp_path)), "--no-browser"])

    assert code == 1
    assert "--extra dashboard" in capsys.readouterr().err


# --- files as they come ----------------------------------------------------------------------


@pytest.mark.parametrize("changes, state", [
    ({"metrics": [1, 2]}, "failed"),
    ({"metrics": {"overall": None, "labels": "x"}}, "failed"),
    ({"metrics": {"overall": {"label": "all", "precision": "high"}}}, "finished"),  # tested; scores unreadable
    ({"settings": {"epochs": 150, "augment": ["mosaic"], "lr": float("nan")}}, "finished"),
    ({"date": 7, "note": ["x"], "onnx": True, "stopped_during": "lunch"}, "finished"),
], ids=["metrics-list", "overall-null", "scores-wrong-type", "nested-settings", "wrong-types"])
def test_an_unusual_record_shows_empty_fields_never_an_error(tmp_path, changes, state):
    folder = project(tmp_path)
    run_folder(folder, "001-yolo26m", record(**changes))
    c = client(folder)

    runs = c.get("/api/runs")
    run = c.get("/api/runs/001-yolo26m")

    assert runs.status_code == 200 and run.status_code == 200
    assert run.json()["state"] == state
    if "metrics" in changes:
        assert run.json()["scores"] is None
    if "settings" in changes:
        assert run.json()["settings"] == {"epochs": 150}
    if "date" in changes:
        assert run.json()["date"] is None and run.json()["onnx"] is False
        assert run.json()["stopped_during"] is None


def test_nan_in_results_becomes_null_and_a_nan_epoch_is_left_out(tmp_path):
    folder = project(tmp_path)
    results = ("epoch,train/box_loss,metrics/mAP50(B)\n"
               "1,1.5,0.3\n"
               "2,nan,inf\n"
               "nan,1.0,0.2\n"
               "4,1.0\n"  # columns missing
               "5,1.0,0.2,9\n")  # one too many
    run_folder(folder, "001-yolo26m", record(), results)

    epochs = client(folder).get("/api/runs/001-yolo26m").json()["epochs"]

    assert [e["epoch"] for e in epochs] == [1, 2]
    assert epochs[1]["values"]["train/box_loss"] is None
    assert epochs[1]["map50"] is None


def test_an_unexpected_error_is_answered_as_json(tmp_path, monkeypatch):
    from joda.dashboard import app as app_module

    folder = project(tmp_path)
    monkeypatch.setattr(app_module, "run_folders", lambda project: 1 / 0)

    response = TestClient(create_app(folder, TOKEN, PORT), base_url=f"http://127.0.0.1:{PORT}",
                          raise_server_exceptions=False, cookies={f"joda_token_{PORT}": TOKEN}).get("/api/runs")

    assert response.status_code == 500
    assert "ZeroDivisionError" in response.json()["detail"]


def test_a_run_stopped_while_testing_shows_as_stopped(tmp_path):
    folder = project(tmp_path)
    run_folder(folder, "001-yolo26m", record(metrics=None, stopped_during="test"))
    run_folder(folder, "002-yolo26m", record(onnx=None, stopped_during="export"))

    runs = client(folder).get("/api/runs").json()

    assert [(r["state"], r["stopped_during"]) for r in runs] == [("stopped", "test"), ("finished", "export")]


# --- polling the Pool ------------------------------------------------------------------------


def test_the_pool_summary_has_an_etag_and_is_not_read_again_while_unchanged(tmp_path, monkeypatch):
    from joda.dashboard import app as app_module

    folder = project(tmp_path)
    reads = []
    real = app_module.project_summary
    monkeypatch.setattr(app_module, "project_summary", lambda p, choice=None: reads.append(p) or real(p, choice))
    c = client(folder)

    first = c.get("/api/project")
    again = c.get("/api/project", headers={"If-None-Match": first.headers["etag"]})
    plain = c.get("/api/project")

    assert again.status_code == 304
    assert plain.json() == first.json()
    assert len(reads) == 1

    make_image(folder / "pool", "f.jpg")  # the folder changes
    changed = c.get("/api/project", headers={"If-None-Match": first.headers["etag"]})

    assert changed.status_code == 200
    assert changed.json()["pool"]["images"]["total"] == 6
    assert changed.headers["etag"] != first.headers["etag"]
    assert len(reads) == 2


def test_a_restarted_server_never_answers_304_to_an_etag_of_the_server_before(tmp_path):
    folder = project(tmp_path)
    first = client(folder).get("/api/project")

    again = client(folder).get("/api/project", headers={"If-None-Match": first.headers["etag"]})

    assert again.status_code == 200  # the old answer may lack fields this server has


def test_the_pool_lists_its_source_folders_from_the_newest_runs_choice(tmp_path):
    folder = project(tmp_path)
    pool_dir = folder / "pool"
    (pool_dir / "manifest.txt").write_text("# joda-pool-manifest run 2026-11-25\n"
                                           "a.jpg\t/media/x/1.jpg\nb.jpg\t/media/y/2.jpg\nd.jpg\tupload:3.jpg\n")
    c = client(folder)

    before = c.get("/api/project")
    assert [(f["path"], f["left_out"]) for f in before.json()["pool"]["source_folders"]] == [
        ("/media/x", False), ("/media/y", False), ("by-hand", False)]
    assert before.json()["pool"]["source_folders_from"] is None

    run_folder(folder, "001-yolo26m", record(pool=str(pool_dir.resolve()), without_folders=["/media/y"]))
    run_folder(folder, "002-yolo26m", record(pool="/elsewhere", without_folders=["/media/x"]))  # not this Pool
    after = c.get("/api/project", headers={"If-None-Match": before.headers["etag"]})

    assert after.status_code == 200
    folders = {f["path"]: f for f in after.json()["pool"]["source_folders"]}
    assert (folders["/media/x"]["left_out"], folders["/media/y"]["left_out"]) == (False, True)
    assert folders["by-hand"]["name"] == "Added by hand" and folders["by-hand"]["images"] == 2  # d.jpg, e.jpg
    assert after.json()["pool"]["source_folders_from"] == "001-yolo26m"
    runs = c.get("/api/runs").json()
    assert [r["without_folders"] for r in runs] == [["/media/y"], ["/media/x"]]


def test_the_session_says_when_the_server_started(tmp_path):
    session = client(project(tmp_path)).get("/api/session").json()

    assert session["started"] and session["joda_version"]


def test_a_running_run_shows_its_record_and_a_failed_one_why(tmp_path):
    folder = project(tmp_path)
    running = run_folder(folder, "001-yolo26m", record(metrics=None, onnx=None, ended=None))
    run_folder(folder, "002-yolo26m", record(metrics=None, onnx=None, ended="2026-11-21T10:05:00",
                                              error="training failed (exit code 1)"))

    with hold(running / "joda_train.lock", "joda train yolo cats -y", "busy"):
        runs = client(folder).get("/api/runs").json()

    assert runs[0]["state"] == "running"
    assert (runs[0]["model"], runs[0]["note"], runs[0]["ended"]) == ("yolo26m.pt", "first try", None)
    assert runs[1]["state"] == "failed"
    assert runs[1]["error"] == "training failed (exit code 1)"
    assert runs[1]["ended"] == "2026-11-21T10:05:00"


@pytest.mark.parametrize("url", ["https://127.0.0.1:5173", "http://example.com:5173", "http://127.0.0.1:5173/x"])
def test_the_dev_page_must_be_a_dev_server_on_this_machine(tmp_path, url):
    with pytest.raises(JodaError, match="--dev-page"):
        serve(project(tmp_path), port=0, open_browser=False, dev_page=url)


# --- Reserve draws (ADR 0035) -----------------------------------------------------------------


def reshuffled(folder, drawn="2026-11-27T10:00:00"):
    pool = Pool.open(folder / "pool")
    pool.reshuffle(pool.plan_reshuffle(fraction=0.0), drawn)  # a.jpg, the only image with Boxes, is reserved now


def test_the_test_reserve_says_which_reserve_draw_it_is_and_when_it_was_drawn(tmp_path):
    folder = project(tmp_path)
    c = client(folder)
    before = c.get("/api/project").json()["pool"]["test_reserve"]

    reshuffled(folder)
    after = c.get("/api/project").json()["pool"]["test_reserve"]

    assert (before["draw"], before["drawn"]) == (1, None)
    assert (after["draw"], after["drawn"]) == (2, "2026-11-27T10:00:00")


def test_the_test_reserve_says_when_its_background_ratio_is_proportional(tmp_path):
    folder = project(tmp_path)
    pool = Pool.open(folder / "pool")
    pool.reshuffle(pool.plan_reshuffle(fraction=0.0, background_ratio="proportional"), "2026-11-28T10:00:00")

    assert client(folder).get("/api/project").json()["pool"]["test_reserve"]["background_ratio"] == "proportional"


def test_a_run_says_which_reserve_draw_it_trained_under_and_whether_that_is_an_earlier_one(tmp_path):
    folder = project(tmp_path)
    run_folder(folder, "001-yolo26m", record())  # from before Reserve draws: draw 1
    run_folder(folder, "002-yolo26m", record(reserve_draw=2))
    reshuffled(folder)
    c = client(folder)

    assert [r["reserve_draw"] for r in c.get("/api/runs").json()] == [1, 2]
    assert c.get("/api/runs/001-yolo26m").json()["earlier_draw"] is True
    assert c.get("/api/runs/002-yolo26m").json()["earlier_draw"] is False


def test_after_a_reshuffle_the_train_nudge_says_no_model_is_trained_on_the_new_draw(tmp_path):
    folder = project(tmp_path)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00")
    reshuffled(folder)

    assert train_nudge(folder) == {
        "kind": "new_draw", "run": "001-yolo26m", "annotated": 0, "background": 0, "sessions": 0,
        "test_reserve_changed": None, "images_per_label": None, "draw": 2,
    }


def test_a_model_trained_on_the_new_draw_ends_its_nudge(tmp_path):
    folder = project(tmp_path)
    with_model(folder, "001-yolo26m", date="2026-11-20T10:00:00")
    reshuffled(folder)
    with_model(folder, "002-yolo26m", date="2026-11-28T10:00:00", reserve_draw=2)

    assert train_nudge(folder) is None


def test_box_stats_show_one_labels_boxes_in_pixels(tmp_path):
    c = client(project(tmp_path))

    stats = c.get("/api/pool/box-stats", params={"label": "cat"}).json()

    # a.jpg is 40 × 30; its cat Boxes are 0.2 and 0.1 of it
    assert stats["boxes"] == 2
    assert sorted((p["w"], p["h"]) for p in stats["points"]) == [(4, 3), (8, 6)]
    assert stats["images_unread"] == 0
    assert sum(map(sum, stats["centres"])) == 2


def test_box_stats_of_an_unknown_label_are_not_found(tmp_path):
    assert client(project(tmp_path)).get("/api/pool/box-stats", params={"label": "cow"}).status_code == 404


def test_box_sizes_give_every_labels_size_spread_in_the_label_sets_order(tmp_path):
    sizes = client(project(tmp_path)).get("/api/pool/box-sizes").json()

    assert [(s["label"], s["boxes"]) for s in sizes] == [("cat", 2), ("dog", 1), ("bird", 0)]
    # a.jpg is 40 × 30: the dog Box is 4 × 3, √12 px
    assert round(sizes[1]["size"]["median"], 2) == 3.46
    assert sizes[2]["size"] is None


def test_the_summary_and_the_sort_nudge_count_the_values_boxes_have(tmp_path):
    folder = project(tmp_path)
    pool = Pool.open(folder / "pool")
    pool.add_attribute("cat", "colour", ["black", "white"])
    cat = Box("cat", .5, .5, .2, .2)
    pool.save_annotation("d.jpg", [cat.with_value("colour", "black"), cat.with_value("colour", "white"), cat])
    c = client(folder)

    counts = c.get("/api/project").json()["pool"]["label_counts"][0]["attributes"][0]

    # a.jpg's two cat Boxes and one of d.jpg's are unset
    assert counts["choices"] == [{"choice": "black", "boxes": 1}, {"choice": "white", "boxes": 1}]
    assert counts["unset"] == 3
    assert c.get("/api/nudge").json()["sort"] == {"boxes_left": 3}
