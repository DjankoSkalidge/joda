import json
from pathlib import Path

import pytest
from conftest import make_image

from jdas.box import Box
from jdas.cli import main
from jdas.detector import ModelUnavailable, Prediction
from jdas.inspection import ManualStatus
from jdas.pool import Pool, TestReserve


class FakeDetector:
    labels = ["cat", "dog"]
    device = "CPU"
    input_size = (640, 640)

    def predict(self, image):
        return [Prediction(Box("cat", 0.5, 0.5, 0.2, 0.2), 0.8)]


class FakeInspectUI:
    """Stands in for the Tkinter window: records the session and marks the images asked for."""

    def __init__(self, mark=()):
        self.mark = set(mark)
        self.session = None
        self.labels = None

    def __call__(self, session, labels):
        self.session, self.labels = session, labels
        for _ in session.images:
            if session.image_name in self.mark:
                session.toggle_mark()
            session.next()


def run(argv, mark=(), load_model=None):
    ui = FakeInspectUI(mark)
    loaded = []

    def fake_load(model, min_score):
        loaded.append((model, min_score))
        return FakeDetector()

    code = main(argv, inspect_ui=ui, load_model=load_model or fake_load)
    return code, ui, loaded


def a_run_with_confidence(tmp_path, confidence):
    """An ONNX export in a Training run whose record says where F1 was best."""
    run_dir = tmp_path / "runs" / "001-yolo26m"
    onnx = run_dir / "weights" / "best.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"onnx")
    (run_dir / "jdas_train.json").write_text(json.dumps({"onnx": str(onnx), "metrics": {"confidence": confidence}}))
    return onnx


def test_inspect_starts_at_the_threshold_where_the_runs_f1_was_best(tmp_path, capsys):
    onnx = a_run_with_confidence(tmp_path, 0.183)
    make_image(tmp_path / "images", "a.jpg")

    _, ui, _ = run(["inspect", str(onnx), str(tmp_path / "images")])

    assert ui.session.threshold == 0.18
    assert "Confidence threshold 0.18: where F1 was best" in capsys.readouterr().err


def test_inspect_keeps_the_best_threshold_within_the_sliders_range(tmp_path):
    onnx = a_run_with_confidence(tmp_path, 0.02)
    make_image(tmp_path / "images", "a.jpg")

    _, ui, _ = run(["inspect", str(onnx), str(tmp_path / "images")])

    assert ui.session.threshold == 0.05


def test_a_threshold_given_wins_over_the_runs_and_a_model_outside_a_run_starts_at_the_default(tmp_path):
    onnx = a_run_with_confidence(tmp_path, 0.183)
    make_image(tmp_path / "images", "a.jpg")

    _, given, _ = run(["inspect", str(onnx), str(tmp_path / "images"), "--min-confidence", "0.4"])
    _, outside, _ = run(["inspect", "best.onnx", str(tmp_path / "images")])

    assert given.session.threshold == 0.4
    assert outside.session.threshold == 0.25


def test_inspect_opens_the_window_on_every_image_with_the_model(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "sub/b.jpg")

    code, ui, loaded = run(["inspect", "best.onnx", str(tmp_path), "--min-confidence", "0.4"])

    assert code == 0
    assert loaded == [(Path("best.onnx"), 0.05)]  # Predictions down to the lowest threshold are kept
    assert ui.session.images == ["a.jpg", "sub/b.jpg"]
    assert ui.session.threshold == 0.4
    assert not ui.session.has_manual
    assert ui.labels == ["cat", "dog"]


def test_marked_images_are_printed_one_per_line_on_stdout(tmp_path, capsys):
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)

    run(["inspect", "best.onnx", str(tmp_path)], mark={"a.jpg", "c.jpg"})

    out, err = capsys.readouterr()
    assert out == "a.jpg\nc.jpg\n"
    assert "2 marked images" in err


def test_nothing_marked_prints_nothing_on_stdout(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    run(["inspect", "best.onnx", str(tmp_path)])

    out, err = capsys.readouterr()
    assert out == ""
    assert "No images marked" in err


def test_a_pool_offers_its_manual_boxes(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    Pool.create(tmp_path, ["dog", "bird"], {"a.jpg": [Box("dog", 0.5, 0.5, 0.1, 0.1)]})

    _, ui, _ = run(["inspect", "best.onnx", str(tmp_path)])

    assert ui.session.has_manual
    assert ui.session.manual_status == ManualStatus.ANNOTATED
    assert ui.labels == ["cat", "dog", "bird"]  # model's Labels first, then the Pool's others
    assert "jdas_metadata.json" in capsys.readouterr().err


def test_a_training_set_split_offers_its_yolo_labels(tmp_path, capsys):
    split = tmp_path / "images" / "test"
    make_image(split, "a.jpg")
    (tmp_path / "labels" / "test").mkdir(parents=True)
    (tmp_path / "labels" / "test" / "a.txt").write_text("1 0.5 0.5 0.1 0.1\n")

    _, ui, _ = run(["inspect", "best.onnx", str(split)])

    ui.session.previous()
    ui.session.toggle_manual()
    assert ui.session.manual_boxes == [Box("dog", 0.5, 0.5, 0.1, 0.1)]  # named by the model
    assert "YOLO label files" in capsys.readouterr().err


def test_a_folder_without_images_is_an_error(tmp_path, capsys):
    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path)])

    assert code == 1
    assert ui.session is None
    assert "no images" in capsys.readouterr().err


def test_a_missing_folder_is_an_error(tmp_path, capsys):
    code, _, _ = run(["inspect", "best.onnx", str(tmp_path / "nope")])

    assert code == 1
    assert "is not a folder" in capsys.readouterr().err


def test_an_unusable_model_is_an_error(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    def refuse(model, min_score):
        raise ModelUnavailable(f"no model file at {model}")

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path)], load_model=refuse)

    assert code == 1
    assert ui.session is None
    assert "jdas: error: no model file at best.onnx" in capsys.readouterr().err


def test_a_threshold_out_of_range_is_refused(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    with pytest.raises(SystemExit) as exit:
        run(["inspect", "best.onnx", str(tmp_path), "--min-confidence", "0.99"])
    assert exit.value.code == 2
    assert "--min-confidence must be from 0.05 to 0.95" in capsys.readouterr().err


def _pool_with_every_type(folder):
    for name in ["a.jpg", "i.jpg", "l.jpg", "n.jpg", "u.jpg"]:
        make_image(folder, name)
    pool = Pool.create(
        folder,
        ["cat", "dog"],
        {"a.jpg": [Box("cat", 0.5, 0.5, 0.1, 0.1)], "i.jpg": [Box("cat", 0.5, 0.5, 0.1, 0.1)], "n.jpg": []},
        checked={"i.jpg": ["cat"]},  # annotated before 'dog' was added
    )
    pool.discard("l.jpg")


@pytest.mark.parametrize(
    "types, expected",
    [
        (["annotated"], ["a.jpg"]),
        (["negative"], ["n.jpg"]),
        (["incomplete"], ["i.jpg"]),
        (["unannotated"], ["u.jpg"]),
        (["discarded"], ["l.jpg"]),
        (["annotated", "negative", "incomplete"], ["a.jpg", "i.jpg", "n.jpg"]),
    ],
)
def test_status_shows_only_the_pool_images_of_those_types(tmp_path, types, expected):
    _pool_with_every_type(tmp_path)

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--status", *types])

    assert code == 0
    assert ui.session.images == expected


def test_status_is_refused_on_a_folder_that_is_not_a_pool(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    code, ui, loaded = run(["inspect", "best.onnx", str(tmp_path), "--status", "annotated"])

    assert code == 1
    assert ui.session is None
    assert loaded == []  # refused before the model is loaded
    assert "--status needs a Pool" in capsys.readouterr().err


def test_status_matching_no_image_is_an_error(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    Pool.create(tmp_path, ["cat"], {"a.jpg": [Box("cat", 0.5, 0.5, 0.1, 0.1)]})

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--status", "discarded"])

    assert code == 1
    assert ui.session is None
    assert "no discarded images" in capsys.readouterr().err


def test_an_unknown_type_is_refused(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    with pytest.raises(SystemExit) as exit:
        run(["inspect", "best.onnx", str(tmp_path), "--status", "annotated", "blurry"])
    assert exit.value.code == 2
    assert "blurry" in capsys.readouterr().err


class SteppingUI:
    """Stands in for the window: steps forward `steps` times, then closes."""

    def __init__(self, steps):
        self.steps = steps
        self.session = None

    def __call__(self, session, labels):
        self.session = session
        for _ in range(self.steps):
            session.next()


def run_stepping(argv, steps):
    ui = SteppingUI(steps)
    code = main(argv, inspect_ui=ui, load_model=lambda model, min_score: FakeDetector())
    return code, ui


def test_start_from_opens_the_inspection_at_that_image(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)

    code, ui = run_stepping(["inspect", "best.onnx", str(tmp_path), "--start-from", "b.jpg"], steps=0)

    assert code == 0
    assert ui.session.image_name == "b.jpg"
    assert ui.session.images == ["a.jpg", "b.jpg", "c.jpg"]  # the earlier images stay reachable


def test_closing_prints_where_it_stopped_with_a_command_to_continue(tmp_path, capsys):
    for i in range(5):
        make_image(tmp_path, f"{i}.jpg")

    run_stepping(["inspect", "best.onnx", str(tmp_path), "--min-confidence", "0.4"], steps=2)

    err = capsys.readouterr().err
    assert (
        f"Stopped at 2.jpg (3 of 5); to continue: "
        f"jdas inspect best.onnx {tmp_path} --min-confidence 0.4 --start-from 2.jpg"
    ) in err


def test_the_command_to_continue_replaces_an_earlier_start_from(tmp_path, capsys):
    for i in range(5):
        make_image(tmp_path, f"{i}.jpg")

    run_stepping(["inspect", "best.onnx", str(tmp_path), "--start-from=1.jpg"], steps=2)

    err = capsys.readouterr().err
    assert f"to continue: jdas inspect best.onnx {tmp_path} --start-from 3.jpg" in err


def test_stdout_holds_only_the_marked_images_so_they_can_be_passed_on(tmp_path, capsys):
    pool = Pool.open(tmp_path, labels=["cat"])
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)
        pool.save_annotation(name, [])

    run(["inspect", "best.onnx", str(tmp_path), "--status", "negative"], mark=["a.jpg", "c.jpg"])

    assert capsys.readouterr().out.split() == ["a.jpg", "c.jpg"]


def test_start_from_an_image_not_in_the_folder_is_an_error(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    code, ui = run_stepping(["inspect", "best.onnx", str(tmp_path), "--start-from", "nope.jpg"], steps=0)

    assert code == 1
    assert ui.session is None
    assert "nope.jpg is not an image in" in capsys.readouterr().err


def test_start_from_an_image_left_out_by_status_says_so(tmp_path, capsys):
    pool = Pool.open(tmp_path, labels=["cat"])
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    pool.save_annotation("a.jpg", [])

    code, ui = run_stepping(
        ["inspect", "best.onnx", str(tmp_path), "--status", "negative", "--start-from", "b.jpg"], steps=0
    )

    assert code == 1
    assert "b.jpg is not one of the negative images" in capsys.readouterr().err


# --- Mistakes (ADR 0025) ----------------------------------------------------------------


def test_mistakes_starts_the_window_with_only_mistakes_on(tmp_path, capsys):
    _pool_with_every_type(tmp_path)

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--mistakes"])

    assert code == 0
    assert ui.session.only_mistakes
    assert ui.session.images == ["a.jpg", "i.jpg", "l.jpg", "n.jpg", "u.jpg"]  # W can switch it off
    assert "2 of 5 images can be judged for Mistakes (annotated or negative)" in capsys.readouterr().err


def test_without_mistakes_the_window_shows_every_image(tmp_path):
    _pool_with_every_type(tmp_path)

    _, ui, _ = run(["inspect", "best.onnx", str(tmp_path)])

    assert not ui.session.only_mistakes


def test_mistakes_is_refused_on_a_folder_without_manual_boxes(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    code, ui, loaded = run(["inspect", "best.onnx", str(tmp_path), "--mistakes"])

    assert code == 1
    assert ui.session is None
    assert loaded == []
    assert "--mistakes needs Manual Boxes" in capsys.readouterr().err


def test_mistakes_with_statuses_that_are_never_judged_is_refused(tmp_path, capsys):
    _pool_with_every_type(tmp_path)

    code, ui, loaded = run(["inspect", "best.onnx", str(tmp_path), "--status", "unannotated", "incomplete", "--mistakes"])

    assert code == 1
    assert loaded == []
    assert "--mistakes judges only annotated and negative images" in capsys.readouterr().err


def test_mistakes_with_status_counts_the_judged_images_among_those_shown(tmp_path, capsys):
    _pool_with_every_type(tmp_path)

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--status", "annotated", "incomplete", "--mistakes"])

    assert code == 0
    assert ui.session.images == ["a.jpg", "i.jpg"]
    assert "1 of 2 images can be judged for Mistakes" in capsys.readouterr().err


def test_mistakes_on_a_pool_with_no_judged_image_is_refused(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    Pool.create(tmp_path, ["cat"], {})

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--mistakes"])

    assert code == 1
    assert "no annotated or negative images" in capsys.readouterr().err


class TogglingUI:
    """Stands in for the window: toggles Only Mistakes, then closes."""

    def __init__(self):
        self.session = None

    def __call__(self, session, labels):
        self.session = session
        session.toggle_only_mistakes()


def test_the_command_to_continue_follows_whether_only_mistakes_was_on_at_the_end(tmp_path, capsys):
    _pool_with_every_type(tmp_path)
    load = lambda model, min_score: FakeDetector()

    main(["inspect", "best.onnx", str(tmp_path)], inspect_ui=TogglingUI(), load_model=load)
    assert f"to continue: jdas inspect best.onnx {tmp_path} --mistakes --start-from a.jpg" in capsys.readouterr().err

    main(["inspect", "best.onnx", str(tmp_path), "--mistakes"], inspect_ui=TogglingUI(), load_model=load)
    assert f"to continue: jdas inspect best.onnx {tmp_path} --start-from a.jpg" in capsys.readouterr().err


def test_the_command_to_continue_puts_its_options_before_a_double_dash(tmp_path, capsys):
    # The Dashboard starts inspect as: jdas inspect [options] -- MODEL FOLDER
    _pool_with_every_type(tmp_path)

    main(["inspect", "--", "best.onnx", str(tmp_path)], inspect_ui=TogglingUI(),
         load_model=lambda model, min_score: FakeDetector())

    assert f"to continue: jdas inspect --mistakes --start-from a.jpg -- best.onnx {tmp_path}" in capsys.readouterr().err


# --- --test-reserve (ADR 0027) ---------------------------------------------------------------


def _pool_with_a_test_reserve(folder, labels=("cat", "dog")):
    """t1 and t2 are reserved for Test, a is not; t2 is checked for cat only."""
    for name in ["a.jpg", "t1.jpg", "t2.jpg"]:
        make_image(folder, name)
    return Pool.create(
        folder, list(labels),
        {"a.jpg": [Box("cat", 0.5, 0.5, 0.2, 0.2)], "t1.jpg": [Box("cat", 0.5, 0.5, 0.2, 0.2)],
         "t2.jpg": [Box("cat", 0.5, 0.5, 0.2, 0.2), Box("bird", 0.2, 0.2, 0.1, 0.1)] if "bird" in labels
         else [Box("cat", 0.5, 0.5, 0.2, 0.2)]},
        checked={"t2.jpg": ["cat"]},
        reserve=TestReserve(reserved={"t1.jpg", "t2.jpg"}, not_reserved={"a.jpg"}),
    )


def test_test_reserve_shows_only_the_reserved_images_usable_for_the_models_labels(tmp_path):
    _pool_with_a_test_reserve(tmp_path)  # t2 is not checked for dog, which the model knows

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--test-reserve"])

    assert code == 0
    assert ui.session.images == ["t1.jpg"]


def test_test_reserve_shows_the_boxes_as_they_are_now(tmp_path):
    pool = _pool_with_a_test_reserve(tmp_path)
    pool.save_annotation("t1.jpg", [Box("dog", 0.3, 0.3, 0.1, 0.1)])

    _, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--test-reserve"])

    ui.session.toggle_manual()
    ui.session._index = 0
    assert ui.session.manual_boxes == [Box("dog", 0.3, 0.3, 0.1, 0.1)]


def test_test_reserve_needs_a_pool(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")

    code, _, loaded = run(["inspect", "best.onnx", str(tmp_path), "--test-reserve"])

    assert code == 1 and loaded == []
    assert "--test-reserve needs a Pool" in capsys.readouterr().err


def test_a_box_of_a_label_the_model_does_not_know_is_no_mistake(tmp_path):
    # The model knows cat and dog; t2 also has a bird, a Label it was not trained on (ADR 0017).
    _pool_with_a_test_reserve(tmp_path, labels=("cat", "dog", "bird"))
    pool = Pool.open(tmp_path)
    pool.save_annotation("t2.jpg", pool.annotation("t2.jpg"))  # saving checks it for every Label, dog too

    _, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--test-reserve", "--mistakes"])

    ui.session._index = ui.session.images.index("t2.jpg")
    assert ui.session.manual_status is ManualStatus.ANNOTATED
    assert ui.session.disagreement.missed == 0  # the bird is not counted against the model


# --- --tiled (ADR 0029) ---------------------------------------------------------------


def test_tiles_start_off_and_tiled_starts_them_on(tmp_path):
    make_image(tmp_path / "images", "a.jpg")

    _, off, _ = run(["inspect", "best.onnx", str(tmp_path / "images")])
    _, on, _ = run(["inspect", "best.onnx", str(tmp_path / "images"), "--tiled"])

    assert off.session.can_tile and not off.session.tiled
    assert on.session.tiled


class SizeRecordingDetector(FakeDetector):
    def __init__(self):
        self.sizes = []

    def predict(self, image):
        self.sizes.append(image.size)
        return []


def test_tiles_are_the_models_input_size_and_overlap_as_given(tmp_path):
    make_image(tmp_path / "images", "big.jpg", size=(1000, 500))
    detector = SizeRecordingDetector()

    _, ui, _ = run(["inspect", "best.onnx", str(tmp_path / "images"), "--tiled", "--tile-overlap", "0.5"],
                   load_model=lambda model, min_score: detector)
    ui.session.predictions

    # the whole image, then tiles starting at 0, 320 and 360
    assert detector.sizes == [(1000, 500), (640, 500), (640, 500), (640, 500)]


def test_an_overlap_out_of_range_is_refused(tmp_path, capsys):
    make_image(tmp_path / "images", "a.jpg")

    with pytest.raises(SystemExit):
        run(["inspect", "best.onnx", str(tmp_path / "images"), "--tile-overlap", "0.9"])

    assert "--tile-overlap must be from 0.05 to 0.75" in capsys.readouterr().err


class TileTogglingUI:
    def __call__(self, session, labels):
        session.toggle_tiled()


def test_the_command_to_continue_follows_whether_tiles_were_on_at_the_end(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    load = lambda model, min_score: FakeDetector()

    main(["inspect", "best.onnx", str(tmp_path)], inspect_ui=TileTogglingUI(), load_model=load)
    assert f"to continue: jdas inspect best.onnx {tmp_path} --tiled --start-from a.jpg" in capsys.readouterr().err

    main(["inspect", "best.onnx", str(tmp_path), "--tiled"], inspect_ui=TileTogglingUI(), load_model=load)
    assert f"to continue: jdas inspect best.onnx {tmp_path} --start-from a.jpg" in capsys.readouterr().err
