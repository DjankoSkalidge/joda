import json

import pytest
from conftest import make_image

from jdas.pool import Box, JdasError, Pool
from jdas.structure import plan_training_set, write_yolo


@pytest.fixture
def plan(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    pool = Pool.open(folder, labels=["cat", "dog"])
    make_image(folder, "a.jpg")
    pool.save_annotation("a.jpg", [Box("dog", 0.5, 0.25, 0.2, 0.1), Box("cat", 0.1, 0.9, 0.05, 0.05)])
    make_image(folder, "b.png")
    pool.save_annotation("b.png", [])
    for i in range(8):
        make_image(folder, f"c{i}.jpg")
        pool.save_annotation(f"c{i}.jpg", [Box("cat", 0.5, 0.5, 0.5, 0.5)])
    return plan_training_set(pool, val=0.2, seed=7)  # default ratio: one negative, kept


def split_of(plan, name):
    return next(s for s, names in plan.splits.items() if name in names)


def test_images_are_copied_into_their_split_folder(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    for name in ["a.jpg", "b.png", "c0.jpg"]:
        copy = out / "images" / split_of(plan, name) / name
        assert copy.is_file() and not copy.is_symlink()
        assert copy.read_bytes() == (tmp_path / "images" / name).read_bytes()


def test_label_file_has_one_yolo_line_per_box(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    lines = (out / "labels" / split_of(plan, "a.jpg") / "a.txt").read_text().splitlines()
    assert lines == [
        "1 0.500000 0.250000 0.200000 0.100000",
        "0 0.100000 0.900000 0.050000 0.050000",
    ]


def test_negative_sample_gets_an_empty_label_file(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    assert (out / "labels" / split_of(plan, "b.png") / "b.txt").read_text() == ""


def test_data_yaml_names_every_label_in_stored_order_and_no_path(plan, tmp_path):
    # Without 'path:', Ultralytics uses the folder holding data.yaml, so the
    # Training set keeps working after it is moved or renamed.
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    assert (out / "data.yaml").read_text() == (
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        '  0: "cat"\n'
        '  1: "dog"\n'
    )


def test_data_yaml_lists_test_only_when_the_test_split_has_images(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    pool = Pool.open(folder, labels=["cat"])
    for i in range(4):  # too few for anything to be reserved for Test
        make_image(folder, f"c{i}.jpg")
        pool.save_annotation(f"c{i}.jpg", [Box("cat", 0.5, 0.5, 0.5, 0.5)])
    out = tmp_path / "training_set"

    write_yolo(plan_training_set(pool, val=0.25, negatives=0.0, seed=1), out)

    assert "test:" not in (out / "data.yaml").read_text()


def test_record_file_holds_seed_options_and_counts(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    record = json.loads((out / "jdas_structure.json").read_text())
    assert record["seed"] == 7
    assert record["options"] == {
        "val": 0.2, "negatives": 0.1, "count": None, "reserve_fraction": 0.1, "format": "yolo",
    }
    assert record["source"] == str((tmp_path / "images").resolve())
    assert record["counts"] == {split: len(names) for split, names in plan.splits.items()}
    assert sum(record["counts"].values()) == 10


def test_existing_non_empty_output_folder_is_refused_and_left_alone(plan, tmp_path):
    out = tmp_path / "training_set"
    out.mkdir()
    (out / "old.txt").write_text("keep me")

    with pytest.raises(JdasError, match="not empty"):
        write_yolo(plan, out)

    assert sorted(p.name for p in out.iterdir()) == ["old.txt"]


def test_existing_empty_output_folder_is_used(plan, tmp_path):
    out = tmp_path / "training_set"
    out.mkdir()

    write_yolo(plan, out)

    assert (out / "data.yaml").is_file()


def test_the_test_split_fingerprint_changes_only_with_the_test_split(plan, tmp_path):
    write_yolo(plan, tmp_path / "one")
    pool = plan.pool
    pool.record_decisions(plan.new_reserved, plan.new_not_reserved)
    write_yolo(plan_training_set(pool, val=0.5, seed=99), tmp_path / "other_train_and_val")
    reserved = plan.splits["test"][0]
    pool.save_annotation(reserved, [Box("dog", 0.4, 0.4, 0.1, 0.1)])
    write_yolo(plan_training_set(pool, val=0.2, seed=7), tmp_path / "fixed_test_boxes")

    def fingerprint(name):
        return json.loads((tmp_path / name / "jdas_structure.json").read_text())["test_fingerprint"]

    assert len(fingerprint("one")) == 16
    assert fingerprint("other_train_and_val") == fingerprint("one")
    assert fingerprint("fixed_test_boxes") != fingerprint("one")


def test_without_a_test_split_there_is_no_fingerprint(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    pool = Pool.open(folder, labels=["cat"])
    for i in range(4):
        make_image(folder, f"c{i}.jpg")
        pool.save_annotation(f"c{i}.jpg", [Box("cat", 0.5, 0.5, 0.5, 0.5)])

    write_yolo(plan_training_set(pool, val=0.25, negatives=0.0, seed=1), tmp_path / "out")

    assert json.loads((tmp_path / "out" / "jdas_structure.json").read_text())["test_fingerprint"] is None
