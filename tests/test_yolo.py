import errno
import json
import os
import shutil

import pytest
from conftest import make_image

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool, TestReserve
from jdas.structure import plan_training_set, write_yolo


@pytest.fixture
def plan(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    annotations = {"a.jpg": [Box("dog", 0.5, 0.25, 0.2, 0.1), Box("cat", 0.1, 0.9, 0.05, 0.05)], "b.png": []}
    annotations |= {f"c{i}.jpg": [Box("cat", 0.5, 0.5, 0.5, 0.5)] for i in range(8)}
    for name in annotations:
        make_image(folder, name)
    reserve = TestReserve(reserved={"c7.jpg"}, not_reserved=set(annotations) - {"c7.jpg"})
    pool = Pool.create(folder, ["cat", "dog"], annotations, reserve=reserve)
    return plan_training_set(pool, val=0.2, seed=7)  # default ratio: one negative, kept


def pool_with_nothing_reserved(folder, count):
    annotations = {f"c{i}.jpg": [Box("cat", 0.5, 0.5, 0.5, 0.5)] for i in range(count)}
    for name in annotations:
        make_image(folder, name)
    return Pool.create(folder, ["cat"], annotations, reserve=TestReserve(not_reserved=set(annotations)))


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
        "nc: 2\n"  # rfdetr's documented form has it (ADR 0031)
        "names:\n"
        '  0: "cat"\n'
        '  1: "dog"\n'
    )


def test_data_yaml_lists_test_only_when_the_test_split_has_images(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    pool = pool_with_nothing_reserved(folder, 4)
    out = tmp_path / "training_set"

    write_yolo(plan_training_set(pool, val=0.25, negatives=0.0, seed=1), out)

    assert "test:" not in (out / "data.yaml").read_text()


def test_record_file_holds_seed_options_and_counts(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    record = json.loads((out / "jdas_structure.json").read_text())
    assert record["seed"] == 7
    assert record["options"] == {
        "val": 0.2, "negatives": 0.1, "count": None, "reserve_fraction": 0.1, "reserve_negative_ratio": 0.1,
        "format": "yolo",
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
    pool = pool_with_nothing_reserved(folder, 4)

    write_yolo(plan_training_set(pool, val=0.25, negatives=0.0, seed=1), tmp_path / "out")

    assert json.loads((tmp_path / "out" / "jdas_structure.json").read_text())["test_fingerprint"] is None


def test_images_are_hard_links_to_the_pool(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    linked = out / "images" / "test" / "c7.jpg"
    assert linked.stat().st_ino == (plan.pool.folder / "c7.jpg").stat().st_ino


def test_images_are_copied_where_they_cannot_be_linked(plan, tmp_path, monkeypatch):
    def refuse(source, target):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr("jdas.structure.os.link", refuse)
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    copied = out / "images" / "test" / "c7.jpg"
    assert copied.read_bytes() == (plan.pool.folder / "c7.jpg").read_bytes()
    assert copied.stat().st_ino != (plan.pool.folder / "c7.jpg").stat().st_ino


def test_images_are_copied_when_they_cannot_be_hard_linked(plan, tmp_path, monkeypatch):
    def other_filesystem(source, target):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", other_filesystem)
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    copy = out / "images" / split_of(plan, "a.jpg") / "a.jpg"
    assert copy.read_bytes() == (tmp_path / "images" / "a.jpg").read_bytes()


def test_a_missing_pool_image_is_reported_not_hidden_behind_a_copy(plan, tmp_path, monkeypatch):
    def missing(source, target):
        raise FileNotFoundError(errno.ENOENT, "No such file", str(source))

    copies = []
    monkeypatch.setattr(os, "link", missing)
    monkeypatch.setattr(shutil, "copy2", lambda *args: copies.append(args))

    with pytest.raises(FileNotFoundError):
        write_yolo(plan, tmp_path / "training_set")
    assert copies == []
