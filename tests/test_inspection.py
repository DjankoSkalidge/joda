import json
from pathlib import Path

import pytest
from conftest import make_image
from PIL import Image

from jdas.detector import Prediction
from jdas.inspection import (
    InspectionSession,
    ManualStatus,
    PoolBoxes,
    YoloLabelBoxes,
    find_images,
    manual_boxes_for,
    read_data_yaml_names,
    yolo_label_path,
)
from jdas.pool import Box, Pool


def prediction(confidence, label="cat"):
    return Prediction(Box(label, 0.5, 0.5, 0.2, 0.2), confidence)


class FakeModel:
    """Gives fixed Predictions and counts how often it ran."""

    def __init__(self, predictions=()):
        self.predictions = list(predictions)
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        return list(self.predictions)


def session_for(tmp_path, names, model=None, **kwargs):
    for name in names:
        make_image(tmp_path, name)
    return InspectionSession(tmp_path, find_images(tmp_path), model or FakeModel(), **kwargs)


# --- finding images ---------------------------------------------------------------


def test_images_in_subfolders_are_found_and_hidden_ones_are_not(tmp_path):
    for name in ["b.jpg", "a.png", "sub/c.JPG", "sub/deeper/d.webp", ".hidden.jpg", ".cache/e.jpg"]:
        make_image(tmp_path, name)
    (tmp_path / "notes.txt").write_text("not an image")

    assert find_images(tmp_path) == ["a.png", "b.jpg", "sub/c.JPG", "sub/deeper/d.webp"]


# --- browsing ---------------------------------------------------------------------


def test_next_and_previous_stop_at_the_ends(tmp_path):
    session = session_for(tmp_path, ["a.jpg", "b.jpg"])
    assert (session.image_name, session.position) == ("a.jpg", (1, 2))

    session.previous()
    assert session.image_name == "a.jpg"
    session.next()
    session.next()
    assert (session.image_name, session.position) == ("b.jpg", (2, 2))
    session.previous()
    assert session.image_name == "a.jpg"


def test_the_image_is_shown_upright_per_its_exif_tag(tmp_path):
    image = Image.new("RGB", (40, 30), "white")
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to view
    image.save(tmp_path / "a.jpg", exif=exif.tobytes())

    session = InspectionSession(tmp_path, ["a.jpg"], FakeModel())

    assert session.image.size == (30, 40)


def test_the_model_runs_once_per_image_however_often_it_is_shown(tmp_path):
    model = FakeModel([prediction(0.9)])
    session = session_for(tmp_path, ["a.jpg", "b.jpg"], model)

    session.predictions
    session.next()
    session.predictions
    session.previous()
    session.predictions
    session.raise_threshold()
    session.predictions

    assert model.calls == 2


def test_an_unreadable_image_shows_an_error_and_no_predictions(tmp_path):
    (tmp_path / "broken.jpg").write_bytes(b"not a jpeg")
    model = FakeModel([prediction(0.9)])
    session = InspectionSession(tmp_path, ["broken.jpg"], model)

    assert session.image is None
    assert session.predictions == []
    assert "cannot read the image" in session.error
    assert model.calls == 0


def test_a_model_failing_on_one_image_shows_an_error(tmp_path):
    def failing(image):
        raise RuntimeError("out of memory")

    session = session_for(tmp_path, ["a.jpg"], failing)

    assert session.predictions == []
    assert "out of memory" in session.error


# --- Confidence threshold --------------------------------------------------------------


def test_only_predictions_at_or_above_the_threshold_are_shown(tmp_path):
    model = FakeModel([prediction(0.9), prediction(0.5), prediction(0.3), prediction(0.1)])
    session = session_for(tmp_path, ["a.jpg"], model, threshold=0.3)

    assert [p.confidence for p in session.predictions] == [0.9, 0.5, 0.3]

    for _ in range(4):
        session.raise_threshold()
    assert session.threshold == 0.5
    assert [p.confidence for p in session.predictions] == [0.9, 0.5]


def test_the_threshold_moves_in_steps_between_its_limits(tmp_path):
    session = session_for(tmp_path, ["a.jpg"], threshold=0.1)

    session.lower_threshold()
    assert session.threshold == 0.05
    session.lower_threshold()
    assert session.threshold == 0.05

    for _ in range(30):
        session.raise_threshold()
    assert session.threshold == 0.95


def test_a_threshold_set_directly_is_kept_within_limits_and_to_two_decimals(tmp_path):
    session = session_for(tmp_path, ["a.jpg"])

    session.set_threshold(0.4321)
    assert session.threshold == 0.43
    session.set_threshold(0.0)
    assert session.threshold == 0.05
    session.set_threshold(1.0)
    assert session.threshold == 0.95


# --- Marked images -------------------------------------------------------------------


def test_marked_images_are_listed_in_folder_order(tmp_path):
    session = session_for(tmp_path, ["a.jpg", "b.jpg", "sub/c.jpg"])
    session.next()
    session.next()
    session.toggle_mark()
    session.previous()
    session.previous()
    session.toggle_mark()
    assert session.is_marked

    assert session.marked == ["a.jpg", "sub/c.jpg"]


def test_marking_again_unmarks(tmp_path):
    session = session_for(tmp_path, ["a.jpg"])
    session.toggle_mark()
    session.toggle_mark()

    assert not session.is_marked
    assert session.marked == []


# --- Manual Boxes from a Pool -----------------------------------------------------------


def pool_folder(tmp_path):
    for name in ["boxed.jpg", "empty.jpg", "lost.jpg", "new.jpg", "old.jpg"]:
        make_image(tmp_path, name)
    cat = Box("cat", 0.5, 0.5, 0.2, 0.2)
    Pool.create(
        tmp_path, ["cat", "dog"],
        {"boxed.jpg": [cat], "empty.jpg": [], "old.jpg": [cat]},
        checked={"old.jpg": ["cat"]},
    )
    pool = Pool.open(tmp_path)
    pool.lose("lost.jpg")
    return cat


def test_a_metadata_file_gives_manual_boxes_and_the_status_of_each_image(tmp_path):
    cat = pool_folder(tmp_path)
    manual = manual_boxes_for(tmp_path, find_images(tmp_path), ["cat", "dog"])

    assert isinstance(manual, PoolBoxes)
    assert manual.lookup("boxed.jpg") == (ManualStatus.ANNOTATED, [cat])
    assert manual.lookup("empty.jpg") == (ManualStatus.NEGATIVE, [])
    assert manual.lookup("old.jpg") == (ManualStatus.INCOMPLETE, [cat])
    assert manual.lookup("lost.jpg") == (ManualStatus.LOST, [])
    assert manual.lookup("new.jpg") == (ManualStatus.UNANNOTATED, [])


def test_inspecting_never_changes_the_metadata_file(tmp_path):
    pool_folder(tmp_path)
    before = (tmp_path / "jdas_metadata.json").read_bytes()
    session = InspectionSession(
        tmp_path, find_images(tmp_path), FakeModel(),
        manual=manual_boxes_for(tmp_path, find_images(tmp_path), ["cat"]),
    )
    session.toggle_manual()
    for _ in session.images:
        session.manual_boxes, session.predictions
        session.toggle_mark()
        session.next()

    assert (tmp_path / "jdas_metadata.json").read_bytes() == before


def test_manual_boxes_are_shown_only_when_switched_on(tmp_path):
    cat = pool_folder(tmp_path)
    session = InspectionSession(
        tmp_path, ["boxed.jpg"], FakeModel(), manual=manual_boxes_for(tmp_path, ["boxed.jpg"], [])
    )
    assert session.has_manual
    assert session.manual_status == ManualStatus.ANNOTATED
    assert session.manual_boxes == []

    session.toggle_manual()
    assert session.manual_boxes == [cat]

    session.toggle_manual()
    assert session.manual_boxes == []


def test_a_plain_folder_has_no_manual_boxes_to_show(tmp_path):
    session = session_for(tmp_path, ["a.jpg"])
    session.toggle_manual()

    assert manual_boxes_for(tmp_path, ["a.jpg"], ["cat"]) is None
    assert not session.has_manual
    assert not session.show_manual
    assert session.manual_status is None


# --- Manual Boxes from a Training set ----------------------------------------------------


def training_set(tmp_path, data_yaml='names:\n  0: "cat"\n  1: "dog"\n'):
    root = tmp_path / "training_set"
    for name in ["boxed.jpg", "empty.jpg", "bare.jpg"]:
        make_image(root / "images" / "test", name)
    labels = root / "labels" / "test"
    labels.mkdir(parents=True)
    (labels / "boxed.txt").write_text("1 0.500000 0.400000 0.200000 0.100000\n")
    (labels / "empty.txt").write_text("")
    if data_yaml is not None:
        (root / "data.yaml").write_text(f'path: "{root}"\ntest: images/test\n{data_yaml}')
    return root


def test_yolo_label_files_are_found_where_ultralytics_looks():
    assert yolo_label_path(Path("/t/images/test/a.jpg")) == Path("/t/labels/test/a.txt")
    assert yolo_label_path(Path("/images/x/images/val/sub/a.png")) == Path("/images/x/labels/val/sub/a.txt")
    assert yolo_label_path(Path("/photos/a.jpg")) is None


def test_a_training_set_split_gives_manual_boxes_named_from_its_data_yaml(tmp_path):
    folder = training_set(tmp_path) / "images" / "test"
    manual = manual_boxes_for(folder, find_images(folder), ["model-cat", "model-dog"])

    assert isinstance(manual, YoloLabelBoxes)
    assert manual.lookup("boxed.jpg") == (ManualStatus.ANNOTATED, [Box("dog", 0.5, 0.4, 0.2, 0.1)])
    assert manual.lookup("empty.jpg") == (ManualStatus.NEGATIVE, [])
    assert manual.lookup("bare.jpg") == (ManualStatus.NO_LABEL_FILE, [])


def test_a_whole_training_set_can_be_inspected(tmp_path):
    root = training_set(tmp_path)
    manual = manual_boxes_for(root, find_images(root), [])

    assert manual.lookup("images/test/boxed.jpg")[1] == [Box("dog", 0.5, 0.4, 0.2, 0.1)]


def test_without_a_data_yaml_the_models_label_names_are_used(tmp_path):
    folder = training_set(tmp_path, data_yaml=None) / "images" / "test"
    manual = manual_boxes_for(folder, find_images(folder), ["cat", "dog"])

    assert manual.lookup("boxed.jpg")[1][0].label == "dog"


def test_a_broken_label_file_is_reported_not_fatal(tmp_path):
    root = training_set(tmp_path)
    (root / "labels" / "test" / "boxed.txt").write_text("one two\n")
    folder = root / "images" / "test"

    manual = manual_boxes_for(folder, find_images(folder), [])

    assert manual.lookup("boxed.jpg") == (ManualStatus.UNREADABLE, [])


@pytest.mark.parametrize("text, names", [
    ('path: "/x"\nnames:\n  0: "cat"\n  1: "traffic light"\n', {0: "cat", 1: "traffic light"}),
    ("names:\n  0: cat\n  1: 'dog''s toy'\nother: 1\n", {0: "cat", 1: "dog's toy"}),
    ("names: ['cat', dog]\n", {0: "cat", 1: "dog"}),
    ("names:\n  - cat\n", None),
    ("path: /x\n", None),
])
def test_data_yaml_names_are_read_in_the_usual_forms(tmp_path, text, names):
    (tmp_path / "data.yaml").write_text(text)
    assert read_data_yaml_names(tmp_path / "data.yaml") == names


def test_jdas_data_yaml_names_survive_quoting(tmp_path):
    (tmp_path / "data.yaml").write_text(f"names:\n  0: {json.dumps('say \"hi\"')}\n")
    assert read_data_yaml_names(tmp_path / "data.yaml") == {0: 'say "hi"'}


def test_a_session_can_start_at_any_image_and_still_go_back(tmp_path):
    session = session_for(tmp_path, ["a.jpg", "b.jpg", "c.jpg"], start=2)

    assert session.image_name == "c.jpg"
    assert session.position == (3, 3)
    session.previous()
    assert session.image_name == "b.jpg"


def test_an_image_too_large_to_decode_safely_shows_an_error(tmp_path, monkeypatch):
    # Pillow refuses images over twice MAX_IMAGE_PIXELS with DecompressionBombError,
    # which is not an OSError.
    session = session_for(tmp_path, ["huge.jpg"])
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)

    assert session.image is None
    assert "cannot read the image" in session.error
