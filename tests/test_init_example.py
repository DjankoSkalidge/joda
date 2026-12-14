"""`joda init PROJECT --example NAME`: a Project of drawn pictures to try joda on (ADR 0049)."""

import random

import pytest
from PIL import Image

import joda.examples as examples
from joda.box import Box
from joda.cli import main
from joda.errors import JodaError
from joda.examples import EXAMPLES, Drawing
from joda.examples import drawing
from joda.pool import Pool
from joda.project import init_example
from joda.project_log import read_events


def test_the_default_example_project_has_300_pictures_240_of_them_annotated(tmp_path):
    report = init_example(tmp_path / "p", "pizza_hotdog", seed=3)
    pool = Pool.open(tmp_path / "p" / "pool")
    assert len(pool.images()) == 300
    assert report.annotated + report.background == 240
    assert report.unannotated == 60
    assert report.background > 0, "about a tenth of the pictures hold neither Label"
    assert list(pool.labels) == ["hotdog", "pizza"]
    assert (tmp_path / "p" / "runs").is_dir() and (tmp_path / "p" / "joda_project.json").is_file()


def test_counts_can_be_chosen_and_every_box_lies_on_its_image(tmp_path):
    report = init_example(tmp_path / "p", "pizza_hotdog", images=20, annotated=15, seed=1)
    pool = Pool.open(tmp_path / "p" / "pool")
    assert len(pool.images()) == 20
    annotated = [name for name in pool.images() if pool.annotation(name) is not None]
    assert len(annotated) == 15 == report.annotated + report.background
    assert pool.undecided() == [], "every annotated picture is decided for the Test reserve"
    boxes = [box for name in annotated for box in pool.annotation(name)]
    assert boxes and {box.label for box in boxes} <= {"hotdog", "pizza"}
    for box in boxes:
        assert box.cx - box.w / 2 >= 0 and box.cx + box.w / 2 <= 1
        assert box.cy - box.h / 2 >= 0 and box.cy + box.h / 2 <= 1
        assert box.w > 0 and box.h > 0


def test_annotated_defaults_to_eighty_percent_of_the_images(tmp_path):
    report = init_example(tmp_path / "p", "pizza_hotdog", images=10, seed=1)
    assert report.annotated + report.background == 8
    assert report.unannotated == 2


def test_the_same_seed_draws_the_same_project(tmp_path):
    init_example(tmp_path / "a", "pizza_hotdog", images=6, annotated=4, seed=11)
    init_example(tmp_path / "b", "pizza_hotdog", images=6, annotated=4, seed=11)
    a, b = Pool.open(tmp_path / "a" / "pool"), Pool.open(tmp_path / "b" / "pool")
    for name in a.images():
        assert (tmp_path / "a" / "pool" / name).read_bytes() == (tmp_path / "b" / "pool" / name).read_bytes()
        assert a.annotation(name) == b.annotation(name)
        assert a.is_reserved(name) == b.is_reserved(name)


@pytest.mark.parametrize("images, annotated", [(0, 0), (5, 6), (5, -1)])
def test_impossible_counts_are_refused_before_anything_is_written(tmp_path, images, annotated):
    with pytest.raises(JodaError):
        init_example(tmp_path / "p", "pizza_hotdog", images=images, annotated=annotated)
    assert not (tmp_path / "p").exists()


def test_a_folder_that_is_not_empty_is_refused(tmp_path):
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "notes.txt").write_text("mine")
    with pytest.raises(JodaError, match="new or empty"):
        init_example(tmp_path / "p", "pizza_hotdog", images=2)


def test_an_unknown_example_names_the_ones_there_are(tmp_path):
    with pytest.raises(JodaError, match="pizza_hotdog"):
        init_example(tmp_path / "p", "tennis")


def test_init_logs_the_example_and_its_seed(tmp_path):
    init_example(tmp_path / "p", "pizza_hotdog", images=4, annotated=3, seed=5, command="joda init p --example x")
    [event] = read_events(tmp_path / "p")
    assert event["event"] == "init"
    assert event["example"] == "pizza_hotdog" and event["seed"] == 5
    assert event["images"] == 4 and event["annotated"] + event["background"] == 3 and event["unannotated"] == 1


class Squares:
    """An Example of the simplest kind: one square on grey, or none."""

    name = "squares"
    labels = ["square"]
    description = "a square on grey"

    def draw(self, rng: random.Random) -> Drawing:
        image = Image.new("RGB", (100, 50), "grey")
        if rng.random() < 0.5:
            return Drawing(image, [])
        image.paste((255, 0, 0), (10, 10, 30, 30))
        return Drawing(image, [Box("square", 0.2, 0.4, 0.2, 0.4)])


def test_any_example_that_draws_will_do(tmp_path, monkeypatch):
    monkeypatch.setitem(EXAMPLES, "squares", Squares())
    init_example(tmp_path / "p", "squares", images=8, annotated=8, seed=2)
    pool = Pool.open(tmp_path / "p" / "pool")
    assert list(pool.labels) == ["square"]
    with Image.open(tmp_path / "p" / "pool" / pool.images()[0]) as image:
        assert image.size == (100, 50)
    assert {tuple(pool.annotation(name) or ()) for name in pool.images()} <= {(), (Box("square", 0.2, 0.4, 0.2, 0.4),)}
    assert examples.example("squares").name == "squares"


def test_the_cli_starts_an_example_project(tmp_path, capsys):
    assert main(["init", str(tmp_path / "p"), "--example", "pizza_hotdog", "--images", "5", "--annotated", "3",
                 "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "from the example pizza_hotdog: 5 images" in out
    assert "2 Unannotated" in out and "Next: joda annotate" in out


@pytest.mark.parametrize("extra, said", [
    (["--labels", "cat"], "--labels"),
    (["--from", "somewhere"], "--from"),
    (["--hardlink"], "--hardlink"),
])
def test_the_cli_refuses_options_an_example_brings_itself(tmp_path, capsys, extra, said):
    assert main(["init", str(tmp_path / "p"), "--example", "pizza_hotdog", *extra]) != 0
    assert said in capsys.readouterr().err
    assert not (tmp_path / "p").exists()


def test_the_cli_refuses_example_options_without_an_example(tmp_path, capsys):
    assert main(["init", str(tmp_path / "p"), "--labels", "cat", "--images", "5"]) != 0
    assert "--images goes with --example" in capsys.readouterr().err


def test_a_turned_object_gets_the_box_of_its_visible_pixels():
    layer, draw = drawing.canvas((40, 10))
    draw.rectangle((0, 0, 79, 19), fill=(255, 0, 0, 255))
    turned = drawing.finish(layer, 90)
    assert turned.size == (10, 40)
    picture = Image.new("RGB", (100, 100), "white")
    rect = drawing.place(picture, turned, random.Random(0), [], shadow=False)
    assert rect is not None and (rect[2] - rect[0], rect[3] - rect[1]) == (10, 40)
    box = drawing.box("thing", rect, picture.size)
    assert (box.w, box.h) == (0.1, 0.4)
    assert picture.getpixel((int(box.cx * 100), int(box.cy * 100))) == (255, 0, 0)


def test_place_keeps_objects_from_covering_one_another():
    picture = Image.new("RGB", (60, 60), "white")
    layer, draw = drawing.canvas((50, 50))
    draw.rectangle((0, 0, 99, 99), fill=(0, 0, 255, 255))
    square = drawing.finish(layer, 0)
    taken: list = []
    assert drawing.place(picture, square, random.Random(0), taken) is not None
    assert drawing.place(picture, square, random.Random(0), taken) is None, "no room for a second"
    assert len(taken) == 1


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_draws_boxes_of_its_labels_on_the_picture(name):
    example = EXAMPLES[name]
    drawings = [example.draw(random.Random(seed)) for seed in range(30)]
    boxes = [box for drawn in drawings for box in drawn.boxes]
    assert {box.label for box in boxes} == set(example.labels), "every Label turns up in 30 pictures"
    assert any(not drawn.boxes for drawn in drawings), "some are Background images"
    for drawn in drawings:
        assert drawn.image.mode == "RGB"
    for box in boxes:
        assert box.w > 0 and box.h > 0
        assert box.cx - box.w / 2 >= 0 and box.cx + box.w / 2 <= 1
        assert box.cy - box.h / 2 >= 0 and box.cy + box.h / 2 <= 1


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_every_example_draws_the_same_picture_from_the_same_seed(name):
    a, b = EXAMPLES[name].draw(random.Random(7)), EXAMPLES[name].draw(random.Random(7))
    assert a.image.tobytes() == b.image.tobytes() and a.boxes == b.boxes
