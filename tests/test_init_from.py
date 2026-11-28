"""`jdas init PROJECT --from FOLDER`: a Project from a dataset annotated elsewhere (ADR 0040)."""

import json

import pytest
from conftest import make_image
from PIL import Image

from jdas.box import Box
from jdas.cli import main
from jdas.dataset_import import read_dataset, yolo_label_path
from jdas.errors import JdasError
from jdas.manifest import read_manifest
from jdas.pool import Pool
from jdas.project import init_from_dataset
from jdas.project_log import read_events

DATA_YAML = "names:\n  0: cat\n  1: dog\n"


def image_with_labels(root, image, lines=None):
    """An image, and its label file by Ultralytics' rule: None leaves it out, [] makes it empty."""
    path = make_image(root, image)
    if lines is not None:
        label = yolo_label_path(path)
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("".join(f"{line}\n" for line in lines))
    return path


def ultralytics_dataset(root):
    """images/<split>/ and labels/<split>/, with a data.yaml: what Ultralytics and jdas write."""
    (root / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(DATA_YAML)
    image_with_labels(root, "images/train/a.jpg", ["0 0.5 0.5 0.2 0.2"])
    image_with_labels(root, "images/train/b.jpg", ["1 0.3 0.3 0.1 0.1", "0 0.7 0.7 0.2 0.2"])
    image_with_labels(root, "images/train/empty.jpg", [])  # a Background image
    image_with_labels(root, "images/train/new.jpg")  # no label file: Unannotated
    image_with_labels(root, "images/val/c.jpg", ["0 0.5 0.5 0.4 0.4"])
    image_with_labels(root, "images/test/t1.jpg", ["1 0.5 0.5 0.2 0.2"])
    image_with_labels(root, "images/test/t2.png", [])
    return root


def pool_of(project):
    return Pool.open(project / "pool")


def by_source(project):
    """Each Pool image's name by its source's file name, from the Manifest."""
    return {source.rsplit("/", 1)[1]: name for name, source in read_manifest(project / "pool").items()}


# --- reading ----------------------------------------------------------------------------------


def test_an_ultralytics_dataset_is_read_with_its_splits_boxes_backgrounds_and_unannotated_images(tmp_path):
    dataset = read_dataset(ultralytics_dataset(tmp_path / "data"))

    assert (dataset.format, dataset.labels) == ("yolo", ["cat", "dog"])
    found = {image.source.name: (image.boxes, image.split) for image in dataset.images}
    assert found["a.jpg"] == ([Box("cat", 0.5, 0.5, 0.2, 0.2)], "train")
    assert found["empty.jpg"] == ([], "train")
    assert found["new.jpg"] == (None, "train")
    assert found["c.jpg"][1] == "val" and found["t2.png"] == ([], "test")


def test_a_roboflow_dataset_with_splits_as_top_folders_is_read(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "data.yaml").write_text("names: ['cat', 'dog']\n")
    image_with_labels(root, "train/images/a.jpg", ["0 0.5 0.5 0.2 0.2"])
    image_with_labels(root, "valid/images/b.jpg", ["1 0.5 0.5 0.2 0.2"])
    image_with_labels(root, "test/images/c.jpg", [])

    found = {image.source.name: (image.boxes, image.split) for image in read_dataset(root).images}

    assert found == {"a.jpg": ([Box("cat", 0.5, 0.5, 0.2, 0.2)], "train"),
                     "b.jpg": ([Box("dog", 0.5, 0.5, 0.2, 0.2)], "val"), "c.jpg": ([], "test")}


def test_a_darknet_dataset_with_labels_beside_the_images_and_a_classes_file_is_read(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "classes.txt").write_text("cat\ndog\n")
    image_with_labels(root, "a.jpg", ["1 0.5 0.5 0.2 0.2"])

    [image] = read_dataset(root).images

    assert (image.boxes, image.split) == ([Box("dog", 0.5, 0.5, 0.2, 0.2)], None)


def test_a_polygon_becomes_the_box_around_it(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "data.yaml").write_text(DATA_YAML)
    image_with_labels(root, "images/train/a.jpg", ["0 0.2 0.3 0.6 0.3 0.6 0.7 0.4 0.9"])

    [box] = read_dataset(root).images[0].boxes

    assert box.label == "cat"
    assert (box.cx, box.cy, box.w, box.h) == pytest.approx((0.4, 0.6, 0.4, 0.6))


def test_boxes_past_the_image_are_cut_and_empty_ones_left_out_with_one_warning_each(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "data.yaml").write_text(DATA_YAML)
    image_with_labels(root, "images/train/a.jpg", ["0 0.9 0.5 0.4 0.2", "0 0.95 0.5 0.1 0.2", "0 1.5 0.5 0.2 0.2"])

    dataset = read_dataset(root)

    [cut, inside] = dataset.images[0].boxes
    assert (cut.cx, cut.w) == pytest.approx((0.85, 0.3)) and inside.cx == pytest.approx(0.95)
    assert len(dataset.warnings) == 2
    assert "1 Box reaching past its image was cut" in dataset.warnings[0] and "a.txt:1" in dataset.warnings[0]
    assert "1 Box with no area inside its image was left out" in dataset.warnings[1]


@pytest.mark.parametrize(("line", "said"), [
    ("2 0.5 0.5 0.2 0.2", "class 2 has no name"),
    ("0 0.5 0.5 0.2", "got 3 numbers"),
    ("cat 0.5 0.5 0.2 0.2", "not a YOLO label line"),
])
def test_a_label_line_it_cannot_read_stops_the_import_and_names_the_file_and_line(tmp_path, line, said):
    root = tmp_path / "data"
    root.mkdir()
    (root / "data.yaml").write_text(DATA_YAML)
    image_with_labels(root, "images/train/a.jpg", ["0 0.5 0.5 0.2 0.2", line])

    with pytest.raises(JdasError, match=said) as refused:
        read_dataset(root)
    assert "a.txt:2" in str(refused.value)


def test_without_class_names_labels_names_the_class_ids(tmp_path):
    root = tmp_path / "data"
    image_with_labels(root, "images/train/a.jpg", ["1 0.5 0.5 0.2 0.2"])

    with pytest.raises(JdasError, match="pass --labels"):
        read_dataset(root)
    [image] = read_dataset(root, labels=["cat", "dog"]).images

    assert image.boxes == [Box("dog", 0.5, 0.5, 0.2, 0.2)]


# --- the Project ------------------------------------------------------------------------------


def test_init_from_copies_the_images_into_a_new_pool_with_their_annotations(tmp_path):
    source = ultralytics_dataset(tmp_path / "data")
    before = sorted((p.relative_to(source), p.read_bytes()) for p in source.rglob("*") if p.is_file())

    report = init_from_dataset(tmp_path / "cats", source)

    pool, names = pool_of(tmp_path / "cats"), by_source(tmp_path / "cats")
    assert sorted(name[:4] for name in pool.images()) == [f"{n:04d}" for n in range(1, 8)]  # numbered, flat
    assert names["t2.png"].endswith(".png")  # in the dataset's own format
    assert pool.labels == ["cat", "dog"]
    assert pool.annotation(names["b.jpg"]) == [Box("dog", 0.3, 0.3, 0.1, 0.1), Box("cat", 0.7, 0.7, 0.2, 0.2)]
    assert pool.annotation(names["empty.jpg"]) == []
    assert pool.annotation(names["new.jpg"]) is None
    assert (report.annotated, report.background, report.unannotated, report.linked) == (4, 2, 1, 0)
    assert (tmp_path / "cats" / "jdas_project.json").is_file() and (tmp_path / "cats" / "runs").is_dir()
    assert sorted((p.relative_to(source), p.read_bytes()) for p in source.rglob("*") if p.is_file()) == before


def test_the_test_split_becomes_the_test_reserve_with_its_own_share(tmp_path):
    report = init_from_dataset(tmp_path / "cats", ultralytics_dataset(tmp_path / "data"))

    pool, names = pool_of(tmp_path / "cats"), by_source(tmp_path / "cats")
    assert report.reserve_from_test_split
    assert pool.reserved() == {names["t1.jpg"], names["t2.png"]}
    assert pool.undecided() == []  # every annotated image decided; the Unannotated one waits for annotate
    assert pool.reserve_fraction == 0.25  # 1 of the 4 images with Boxes


def test_draw_reserve_draws_a_new_test_reserve_instead(tmp_path):
    report = init_from_dataset(tmp_path / "cats", ultralytics_dataset(tmp_path / "data"), fraction=0.5,
                               draw_reserve=True)

    pool = pool_of(tmp_path / "cats")
    assert not report.reserve_from_test_split
    assert pool.undecided() == [] and pool.reserve_fraction == 0.5
    # Half of the 4 with Boxes, give or take the one image a draw may run ahead (ADR 0008).
    assert 1 <= len([name for name in pool.reserved() if pool.annotation(name)]) <= 3


def test_labels_picks_some_of_the_datasets_labels_and_leaves_the_other_boxes_out(tmp_path):
    init_from_dataset(tmp_path / "cats", ultralytics_dataset(tmp_path / "data"), labels=["dog"])

    pool, names = pool_of(tmp_path / "cats"), by_source(tmp_path / "cats")
    assert pool.labels == ["dog"]
    assert pool.annotation(names["b.jpg"]) == [Box("dog", 0.3, 0.3, 0.1, 0.1)]
    assert pool.annotation(names["a.jpg"]) == []  # only a cat: a Background image for dog


def test_a_label_the_dataset_does_not_have_is_refused_before_anything_is_written(tmp_path):
    with pytest.raises(JdasError, match="--labels bird: not in the dataset"):
        init_from_dataset(tmp_path / "cats", ultralytics_dataset(tmp_path / "data"), labels=["cat", "bird"])

    assert not (tmp_path / "cats").exists()


def test_the_manifest_and_the_project_log_record_the_import(tmp_path):
    source = ultralytics_dataset(tmp_path / "data")

    init_from_dataset(tmp_path / "cats", source, command="jdas init cats --from data")

    manifest = (tmp_path / "cats" / "pool" / "manifest.txt").read_text()
    assert f"# import: yolo from {source.resolve()}" in manifest
    assert str(source.resolve() / "images" / "train" / "a.jpg") in read_manifest(tmp_path / "cats" / "pool").values()
    [event] = read_events(tmp_path / "cats")
    assert (event["event"], event["format"], event["images"], event["unannotated"]) == ("init", "yolo", 7, 1)


def test_hardlink_links_the_images_instead_of_copying_them(tmp_path):
    source = ultralytics_dataset(tmp_path / "data")

    report = init_from_dataset(tmp_path / "cats", source, hardlink=True)

    names = by_source(tmp_path / "cats")
    assert report.linked == 7
    pooled = tmp_path / "cats" / "pool" / names["a.jpg"]
    assert pooled.stat().st_ino == (source / "images" / "train" / "a.jpg").stat().st_ino


def test_a_rotated_image_is_made_upright_without_touching_the_datasets_file_even_when_linked(tmp_path):
    source = ultralytics_dataset(tmp_path / "data")
    rotated = source / "images" / "train" / "a.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to display
    Image.new("RGB", (40, 30), "white").save(rotated, exif=exif.tobytes())
    before = rotated.read_bytes()

    init_from_dataset(tmp_path / "cats", source, hardlink=True)

    pooled = tmp_path / "cats" / "pool" / by_source(tmp_path / "cats")["a.jpg"]
    with Image.open(pooled) as image:
        assert image.size == (30, 40) and 0x0112 not in image.getexif()
    assert rotated.read_bytes() == before
    assert pooled.stat().st_ino != rotated.stat().st_ino


def test_a_project_folder_that_is_not_new_or_empty_is_refused(tmp_path):
    (tmp_path / "cats").mkdir()
    (tmp_path / "cats" / "notes.txt").write_text("mine")

    with pytest.raises(JdasError, match="new or empty PROJECT"):
        init_from_dataset(tmp_path / "cats", ultralytics_dataset(tmp_path / "data"))


def test_a_project_inside_the_dataset_is_refused(tmp_path):
    source = ultralytics_dataset(tmp_path / "data")

    with pytest.raises(JdasError, match="is inside"):
        init_from_dataset(source / "project", source)


# --- the command ------------------------------------------------------------------------------


def test_the_command_says_what_it_imported(tmp_path, capsys):
    source = ultralytics_dataset(tmp_path / "data")

    assert main(["init", str(tmp_path / "cats"), "--from", str(source)]) == 0

    out = capsys.readouterr().out
    assert "from a YOLO dataset: 7 images, copied" in out
    assert "4 with Boxes, 2 Background images, 1 Unannotated" in out
    assert "2 images, the dataset's test Split" in out
    assert f"Next: jdas annotate {tmp_path / 'cats'}" in out


def test_the_import_flags_need_from(tmp_path, capsys):
    assert main(["init", str(tmp_path / "cats"), "--labels", "cat", "--hardlink"]) == 1
    assert "go with --from" in capsys.readouterr().err


def test_a_yolo_dataset_read_as_coco_says_it_has_no_coco_file(tmp_path, capsys):
    source = ultralytics_dataset(tmp_path / "data")

    assert main(["init", str(tmp_path / "cats"), "--from", str(source), "--format", "coco"]) == 1
    assert "holds no COCO annotation file" in capsys.readouterr().err


def test_a_pool_made_from_a_dataset_trains_like_any_other(tmp_path):
    from helpers import run

    init_from_dataset(tmp_path / "cats", ultralytics_dataset(tmp_path / "data"))

    code, trainer, _ = run(["yolo", str(tmp_path / "cats"), "--seed", "1", "-y"])

    assert code == 0
    record = json.loads((tmp_path / "cats" / "runs" / "001-yolo26m" / "jdas_train.json").read_text())
    assert record["labels"] == ["cat", "dog"]
