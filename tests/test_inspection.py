import json
from pathlib import Path

import pytest
from conftest import make_image
from PIL import Image

from jdas.box import Box
from jdas.classes import Classes
from jdas.detector import Prediction
from jdas.inspection import (
    Disagreement,
    InspectionSession,
    GroundTruthStatus,
    PoolBoxes,
    YoloLabelBoxes,
    compare,
    find_images,
    ground_truth_for,
)
from jdas.pool import Pool, TestReserve
from jdas.yolo_folder import read_data_yaml_names, yolo_label_path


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


# --- Ground Truth from a Pool -----------------------------------------------------------


def pool_folder(tmp_path):
    for name in ["boxed.jpg", "empty.jpg", "discarded.jpg", "new.jpg", "old.jpg"]:
        make_image(tmp_path, name)
    cat = Box("cat", 0.5, 0.5, 0.2, 0.2)
    Pool.create(
        tmp_path, ["cat", "dog"],
        {"boxed.jpg": [cat], "empty.jpg": [], "old.jpg": [cat]},
        checked={"old.jpg": ["cat"]},
    )
    pool = Pool.open(tmp_path)
    pool.discard("discarded.jpg")
    return cat


def test_a_metadata_file_gives_ground_truth_and_the_status_of_each_image(tmp_path):
    cat = pool_folder(tmp_path)
    ground_truth = ground_truth_for(tmp_path, find_images(tmp_path), Classes.plain(["cat", "dog"]))

    assert isinstance(ground_truth, PoolBoxes)
    assert ground_truth.lookup("boxed.jpg") == (GroundTruthStatus.ANNOTATED, [cat])
    assert ground_truth.lookup("empty.jpg") == (GroundTruthStatus.BACKGROUND, [])
    assert ground_truth.lookup("old.jpg") == (GroundTruthStatus.INCOMPLETE, [cat])
    assert ground_truth.lookup("discarded.jpg") == (GroundTruthStatus.DISCARDED, [])
    assert ground_truth.lookup("new.jpg") == (GroundTruthStatus.UNANNOTATED, [])


def test_inspecting_never_changes_the_metadata_file(tmp_path):
    pool_folder(tmp_path)
    before = (tmp_path / "jdas_metadata.json").read_bytes()
    session = InspectionSession(
        tmp_path, find_images(tmp_path), FakeModel(),
        ground_truth=ground_truth_for(tmp_path, find_images(tmp_path), Classes.plain(["cat"])),
    )
    session.toggle_ground_truth()
    for _ in session.images:
        session.ground_truth_boxes, session.predictions
        session.toggle_mark()
        session.next()

    assert (tmp_path / "jdas_metadata.json").read_bytes() == before


def test_ground_truth_is_shown_only_when_switched_on(tmp_path):
    cat = pool_folder(tmp_path)
    session = InspectionSession(
        tmp_path, ["boxed.jpg"], FakeModel(), ground_truth=ground_truth_for(tmp_path, ["boxed.jpg"], None)
    )
    assert session.has_ground_truth
    assert session.ground_truth_status == GroundTruthStatus.ANNOTATED
    assert session.ground_truth_boxes == []

    session.toggle_ground_truth()
    assert session.ground_truth_boxes == [cat]

    session.toggle_ground_truth()
    assert session.ground_truth_boxes == []


def test_a_plain_folder_has_no_ground_truth_to_show(tmp_path):
    session = session_for(tmp_path, ["a.jpg"])
    session.toggle_ground_truth()

    assert ground_truth_for(tmp_path, ["a.jpg"], Classes.plain(["cat"])) is None
    assert not session.has_ground_truth
    assert not session.show_ground_truth
    assert session.ground_truth_status is None


# --- Ground Truth from a Training set ----------------------------------------------------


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


def test_a_training_set_split_gives_ground_truth_named_from_its_data_yaml(tmp_path):
    folder = training_set(tmp_path) / "images" / "test"
    ground_truth = ground_truth_for(folder, find_images(folder), Classes.plain(["model-cat", "model-dog"]))

    assert isinstance(ground_truth, YoloLabelBoxes)
    assert ground_truth.lookup("boxed.jpg") == (GroundTruthStatus.ANNOTATED, [Box("dog", 0.5, 0.4, 0.2, 0.1)])
    assert ground_truth.lookup("empty.jpg") == (GroundTruthStatus.BACKGROUND, [])
    assert ground_truth.lookup("bare.jpg") == (GroundTruthStatus.NO_LABEL_FILE, [])


def test_a_whole_training_set_can_be_inspected(tmp_path):
    root = training_set(tmp_path)
    ground_truth = ground_truth_for(root, find_images(root), None)

    assert ground_truth.lookup("images/test/boxed.jpg")[1] == [Box("dog", 0.5, 0.4, 0.2, 0.1)]


def test_without_a_data_yaml_the_models_label_names_are_used(tmp_path):
    folder = training_set(tmp_path, data_yaml=None) / "images" / "test"
    ground_truth = ground_truth_for(folder, find_images(folder), Classes.plain(["cat", "dog"]))

    assert ground_truth.lookup("boxed.jpg")[1][0].label == "dog"


def test_a_broken_label_file_is_reported_not_fatal(tmp_path):
    root = training_set(tmp_path)
    (root / "labels" / "test" / "boxed.txt").write_text("one two\n")
    folder = root / "images" / "test"

    ground_truth = ground_truth_for(folder, find_images(folder), None)

    assert ground_truth.lookup("boxed.jpg") == (GroundTruthStatus.UNREADABLE, [])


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


# --- Mistakes (ADR 0025) ----------------------------------------------------------------

CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)


def at(box, confidence=0.9, label=None):
    return Prediction(Box(label or box.label, box.cx, box.cy, box.w, box.h), confidence)


def test_predictions_matching_every_ground_truth_box_are_no_mistake():
    assert compare([at(CAT)], [CAT]) == Disagreement(missed=0, extra=0)
    assert not compare([at(CAT)], [CAT]).is_mistake
    assert not compare([], []).is_mistake


def test_a_ground_truth_box_without_a_prediction_is_missed_and_a_prediction_without_one_is_extra():
    dog = Box("dog", 0.2, 0.2, 0.1, 0.1)

    assert compare([], [CAT]) == Disagreement(missed=1, extra=0)
    assert compare([at(CAT), at(dog)], [CAT]) == Disagreement(missed=0, extra=1)
    assert compare([at(dog)], []).is_mistake  # any Prediction on a Background image


def test_a_prediction_with_the_wrong_label_is_one_missed_and_one_extra():
    assert compare([at(CAT, label="dog")], [CAT]) == Disagreement(missed=1, extra=1)


def test_a_prediction_matches_from_an_iou_of_one_half():
    # Same height; overlap 0.1 of widths 0.2 and 0.2 -> IoU 1/3; overlap 0.15 -> IoU 0.6
    third = Box("cat", 0.6, 0.5, 0.2, 0.2)
    sixty = Box("cat", 0.55, 0.5, 0.2, 0.2)

    assert compare([at(third)], [CAT]) == Disagreement(missed=1, extra=1)
    assert compare([at(sixty)], [CAT]) == Disagreement(missed=0, extra=0)


def test_each_ground_truth_box_matches_one_prediction_the_most_confident_first():
    # Two Predictions on one cat: the second is a duplicate, so extra.
    assert compare([at(CAT, 0.6), at(CAT, 0.9)], [CAT]) == Disagreement(missed=0, extra=1)


def test_a_prediction_takes_the_ground_truth_box_it_overlaps_most():
    a = Box("cat", 0.50, 0.5, 0.2, 0.2)
    b = Box("cat", 0.56, 0.5, 0.2, 0.2)
    # The first Prediction sits on b and overlaps a too (IoU 0.54); the second overlaps only a.
    predictions = [at(Box("cat", 0.56, 0.5, 0.2, 0.2), 0.9), at(Box("cat", 0.44, 0.5, 0.2, 0.2), 0.5)]

    assert compare(predictions, [a, b]) == Disagreement(0, 0)


class ModelBySize:
    """Gives the Predictions listed for an image's width, and counts which widths it ran on."""

    def __init__(self, by_width):
        self.by_width = by_width
        self.ran = []

    def __call__(self, image):
        self.ran.append(image.size[0])
        return list(self.by_width.get(image.size[0], []))


def mistakes_pool(tmp_path, predictions, annotations, discarded=(), reserved=()):
    """A Pool of images named by their width, e.g. 41.jpg, with a model giving `predictions` per width."""
    names = sorted({*predictions, *annotations, *discarded})
    for width in names:
        make_image(tmp_path, f"{width}.jpg", size=(width, 30))
    Pool.create(
        tmp_path, ["cat", "dog"], {f"{w}.jpg": boxes for w, boxes in annotations.items()},
        reserve=TestReserve(reserved={f"{w}.jpg" for w in reserved}),
    )
    pool = Pool.open(tmp_path)
    for width in discarded:
        pool.discard(f"{width}.jpg")
    return ModelBySize(predictions)


def mistakes_session(tmp_path, model, **kwargs):
    images = find_images(tmp_path)
    return InspectionSession(tmp_path, images, model, ground_truth=ground_truth_for(tmp_path, images, None), **kwargs)


def test_the_current_image_says_how_its_predictions_disagree_at_the_threshold(tmp_path):
    model = mistakes_pool(tmp_path, {41: [at(CAT, 0.3)]}, {41: [CAT]})
    session = mistakes_session(tmp_path, model, threshold=0.25)

    assert session.disagreement == Disagreement(0, 0)
    session.set_threshold(0.4)
    assert session.disagreement == Disagreement(missed=1, extra=0)


def test_only_annotated_images_and_background_images_are_judged(tmp_path):
    model = mistakes_pool(tmp_path, {}, {41: [CAT], 42: []}, discarded=[43])
    make_image(tmp_path, "44.jpg")  # Unannotated
    session = mistakes_session(tmp_path, model)

    judged = []
    for _ in session.images:
        judged.append(session.disagreement is not None)
        session.next()
    assert judged == [True, True, False, False]


def test_an_incomplete_image_is_not_judged(tmp_path):
    for name in ["a.jpg"]:
        make_image(tmp_path, name)
    Pool.create(tmp_path, ["cat", "dog"], {"a.jpg": [CAT]}, checked={"a.jpg": ["cat"]})
    session = mistakes_session(tmp_path, FakeModel())

    assert session.disagreement is None


def test_an_image_the_model_failed_on_is_not_judged(tmp_path):
    mistakes_pool(tmp_path, {}, {41: [CAT]})

    def failing(image):
        raise RuntimeError("out of memory")

    assert mistakes_session(tmp_path, failing).disagreement is None


def test_without_ground_truth_there_is_no_mistakes_filter(tmp_path):
    session = session_for(tmp_path, ["a.jpg"])

    assert session.disagreement is None
    session.toggle_only_mistakes()
    assert not session.only_mistakes


def scan_all(scan):
    while not scan.step():
        pass
    return scan


def test_scanning_forward_stops_at_the_next_mistake(tmp_path):
    model = mistakes_pool(
        tmp_path, {41: [at(CAT)], 42: [at(CAT)], 43: [], 44: [at(CAT)]},
        {41: [CAT], 42: [CAT], 43: [CAT], 44: []},
    )
    session = mistakes_session(tmp_path, model)

    scan = scan_all(session.scan(+1))

    assert scan.found
    assert session.image_name == "43.jpg"
    assert session.disagreement == Disagreement(missed=1, extra=0)
    scan_all(session.scan(+1))
    assert session.image_name == "44.jpg"
    scan_all(session.scan(-1))
    assert session.image_name == "43.jpg"


def test_a_scan_skips_images_that_are_not_judged(tmp_path):
    model = mistakes_pool(tmp_path, {42: [at(CAT)], 43: [at(CAT)]}, {41: [CAT], 43: []}, discarded=[42])
    session = mistakes_session(tmp_path, model)

    scan_all(session.scan(+1))

    assert session.image_name == "43.jpg"


def test_a_scan_from_the_current_image_stops_there_if_it_is_a_mistake(tmp_path):
    model = mistakes_pool(tmp_path, {41: []}, {41: [CAT], 42: [CAT]})
    session = mistakes_session(tmp_path, model)

    assert scan_all(session.scan(+1, from_current=True)).found
    assert session.image_name == "41.jpg"


def test_a_scan_finding_nothing_stays_put_and_says_so(tmp_path):
    model = mistakes_pool(tmp_path, {41: [], 42: [at(CAT)], 43: [at(CAT)]}, {41: [CAT], 42: [CAT], 43: [CAT]})
    session = mistakes_session(tmp_path, model, threshold=0.3)

    scan = scan_all(session.scan(+1))

    assert not scan.found
    assert session.image_name == "41.jpg"
    assert session.notice == "no more Mistakes after this at threshold 0.30"
    assert scan_all(session.scan(-1)).found is False
    assert session.notice == "no more Mistakes before this at threshold 0.30"
    session.next()
    assert session.notice is None


def test_a_scan_shows_its_progress_and_runs_the_model_once_per_image(tmp_path):
    model = mistakes_pool(tmp_path, {41: [at(CAT)], 42: [at(CAT)], 43: []}, {41: [CAT], 42: [CAT], 43: [CAT]})
    session = mistakes_session(tmp_path, model)
    scan = session.scan(+1)

    assert scan.progress == (2, 3)
    assert not scan.step()
    assert scan.progress == (3, 3)
    assert scan.step() and scan.found
    scan_all(session.scan(-1))

    assert sorted(model.ran) == [41, 42, 43]


def test_a_cancelled_scan_leaves_the_session_at_the_last_image_checked(tmp_path):
    model = mistakes_pool(tmp_path, {}, {41: [], 42: [], 43: [], 44: [CAT]})
    session = mistakes_session(tmp_path, model)
    scan = session.scan(+1)
    scan.step()
    scan.step()

    scan.cancel()

    assert scan.done
    assert not scan.found
    assert session.image_name == "43.jpg"
    assert session.notice is None


def test_a_scan_judges_at_the_threshold_when_it_runs(tmp_path):
    model = mistakes_pool(tmp_path, {42: [at(CAT, 0.3)]}, {41: [], 42: [CAT]})
    session = mistakes_session(tmp_path, model, threshold=0.25)
    assert not scan_all(session.scan(+1)).found

    session.set_threshold(0.5)
    assert scan_all(session.scan(+1)).found
    assert session.image_name == "42.jpg"


def test_the_mistakes_filter_toggles_and_can_start_on(tmp_path):
    model = mistakes_pool(tmp_path, {}, {41: []})
    session = mistakes_session(tmp_path, model, only_mistakes=True)

    assert session.only_mistakes
    session.toggle_only_mistakes()
    assert not session.only_mistakes


def test_images_in_the_test_reserve_are_known(tmp_path):
    model = mistakes_pool(tmp_path, {}, {41: [CAT], 42: [CAT]}, reserved=[42])
    session = mistakes_session(tmp_path, model)

    assert not session.in_test_reserve
    session.next()
    assert session.in_test_reserve


def test_a_training_set_has_no_test_reserve_to_show(tmp_path):
    root = training_set(tmp_path)
    folder = root / "images" / "test"
    images = find_images(folder)
    session = InspectionSession(
        folder, images, FakeModel(), ground_truth=ground_truth_for(folder, images, None),
        start=images.index("boxed.jpg"),
    )

    assert not session.in_test_reserve
    assert session.disagreement is not None  # label files are judged too


# --- Tiled inspection (ADR 0029) ----------------------------------------------------------


def at_tile(cx, confidence, label="cat"):
    return Prediction(Box(label, cx, 0.5, 0.1, 0.1), confidence)


def tiled_session(tmp_path, whole, tiles, **kwargs):
    whole_model, tile_model = FakeModel(whole), FakeModel(tiles)
    session = session_for(tmp_path, ["a.jpg", "b.jpg"], whole_model, predict_tiles=tile_model, **kwargs)
    return session, whole_model, tile_model


def test_without_a_tile_predictor_there_is_nothing_to_toggle(tmp_path):
    session = session_for(tmp_path, ["a.jpg"], tiled=True)

    assert not session.can_tile and not session.tiled
    session.toggle_tiled()
    assert not session.tiled


def test_tiles_are_off_until_toggled_and_then_add_their_predictions(tmp_path):
    whole = [at_tile(0.2, 0.9)]
    added = at_tile(0.8, 0.7)
    session, _, tile_model = tiled_session(tmp_path, whole, [added])

    assert session.predictions == whole and session.tile_predictions == []
    assert tile_model.calls == 0

    session.toggle_tiled()
    assert session.predictions == [*whole, added]
    assert session.tile_predictions == [added]


def test_a_tile_prediction_of_what_the_whole_image_found_is_not_added(tmp_path):
    session, _, _ = tiled_session(tmp_path, [at_tile(0.2, 0.5)], [at_tile(0.2, 0.9)], tiled=True)

    assert [p.confidence for p in session.predictions] == [0.5]


def test_tile_predictions_merge_at_the_threshold(tmp_path):
    # Below the threshold, the whole image's Prediction must not hide the tile's.
    whole = [at_tile(0.2, 0.2)]
    from_tile = at_tile(0.2, 0.6)
    session, _, _ = tiled_session(tmp_path, whole, [from_tile], tiled=True, threshold=0.1)

    assert session.tile_predictions == []
    session.set_threshold(0.3)
    assert session.predictions == [from_tile]


def test_toggling_tiles_runs_each_model_once_per_image(tmp_path):
    session, whole_model, tile_model = tiled_session(tmp_path, [], [at_tile(0.8, 0.7)])

    for _ in range(3):
        session.toggle_tiled()
        session.predictions
    session.next()
    session.predictions  # tiles are on: both run on b.jpg
    session.previous()
    session.predictions

    assert (whole_model.calls, tile_model.calls) == (2, 2)
    assert session.tiles_pending is False


def test_tiles_failing_show_an_error_but_not_with_tiles_off(tmp_path):
    def failing(image):
        raise RuntimeError("out of memory")

    session = session_for(tmp_path, ["a.jpg"], FakeModel([at_tile(0.2, 0.9)]), predict_tiles=failing, tiled=True)

    assert "a tile of this image: out of memory" in session.error
    assert len(session.predictions) == 1
    session.toggle_tiled()
    assert session.error is None


def test_an_image_the_whole_model_failed_on_runs_no_tiles(tmp_path):
    def failing(image):
        raise RuntimeError("bad model")

    tile_model = FakeModel([at_tile(0.8, 0.7)])
    session = session_for(tmp_path, ["a.jpg"], failing, predict_tiles=tile_model, tiled=True)

    assert session.predictions == []
    assert tile_model.calls == 0


def test_mistakes_are_judged_with_the_tiles_when_they_are_on(tmp_path):
    # 41 has a Ground Truth cat the whole image misses and a tile finds.
    cat = Prediction(CAT, 0.9)
    model = mistakes_pool(tmp_path, {}, {41: [CAT]})
    session = mistakes_session(tmp_path, model, predict_tiles=lambda image: [cat])

    assert session.disagreement == Disagreement(missed=1, extra=0)
    session.toggle_tiled()
    assert session.disagreement == Disagreement(missed=0, extra=0)
