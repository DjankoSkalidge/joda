from pathlib import Path

import pytest
from conftest import make_image

from jdas.cli import main
from jdas.detector import ModelUnavailable, Prediction
from jdas.inspection import ManualStatus
from jdas.pool import Box, Pool


class FakeDetector:
    labels = ["cat", "dog"]
    device = "CPU"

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
    pool.lose("l.jpg")


@pytest.mark.parametrize(
    "types, expected",
    [
        (["annotated"], ["a.jpg"]),
        (["negative"], ["n.jpg"]),
        (["incomplete"], ["i.jpg"]),
        (["unannotated"], ["u.jpg"]),
        (["lost"], ["l.jpg"]),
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

    code, ui, _ = run(["inspect", "best.onnx", str(tmp_path), "--status", "lost"])

    assert code == 1
    assert ui.session is None
    assert "no lost images" in capsys.readouterr().err


def test_an_unknown_type_is_refused(tmp_path, capsys):
    make_image(tmp_path, "a.jpg")
    with pytest.raises(SystemExit) as exit:
        run(["inspect", "best.onnx", str(tmp_path), "--status", "annotated", "blurry"])
    assert exit.value.code == 2
    assert "blurry" in capsys.readouterr().err
