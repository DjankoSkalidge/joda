"""Dividing a Pool into Splits and writing it as a YOLO Training set (structure.py)."""

import errno
import json
import os
import shutil

import pytest
from conftest import make_image

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool, TestReserve
from jdas.classes import Classes
from jdas.structure import current_test_fingerprint, plan_training_set, write_yolo

CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)


def pool_with(tmp_path, positives=0, backgrounds=0, labels=("cat", "dog"), reserved=None,
              background_ratio="proportional"):
    """A Pool with `positives` images holding one cat Box, and `backgrounds` Background images.

    Every image is decided for the Test reserve. Unless `reserved` names them,
    every tenth image with Boxes is reserved (p009, p019, ...), plus one Background
    image per nine of those (n000, ...): the share annotate aims for.
    """
    annotations = {f"p{i:03d}.jpg": [CAT] for i in range(positives)}
    annotations |= {f"n{i:03d}.jpg": [] for i in range(backgrounds)}
    for name in annotations:
        make_image(tmp_path, name)
    if reserved is None:
        reserved = [f"p{i:03d}.jpg" for i in range(9, positives, 10)]
        reserved += [f"n{i:03d}.jpg" for i in range(min(backgrounds, round(len(reserved) / 9)))]
    reserve = TestReserve(background_ratio=background_ratio, reserved=set(reserved),
                          not_reserved=set(annotations) - set(reserved))
    return Pool.create(tmp_path, list(labels), annotations, reserve=reserve)


def all_names(plan):
    return sorted(n for split in plan.splits.values() for n in split)


# --- planning the Splits --------------------------------------------------------------


def test_images_are_divided_by_the_split_fractions(tmp_path):
    pool = pool_with(tmp_path, positives=10)

    plan = plan_training_set(pool, val=0.2, backgrounds=0.0, seed=1)

    # One in ten is reserved for Test; val is a fifth of the other nine.
    sizes = {split: len(names) for split, names in plan.splits.items()}
    assert sizes == {"train": 7, "val": 2, "test": 1}
    assert all_names(plan) == [f"p{i:03d}.jpg" for i in range(10)]


def test_planning_changes_nothing_in_the_pool(tmp_path):
    pool = pool_with(tmp_path, positives=30)
    before = (tmp_path / "jdas_metadata.json").read_text()

    plan_training_set(pool, seed=1)

    assert (tmp_path / "jdas_metadata.json").read_text() == before


def test_the_test_split_is_exactly_the_usable_images_reserved_for_test(tmp_path):
    pool = pool_with(tmp_path, positives=20, backgrounds=5, reserved=["p003.jpg", "p004.jpg", "n001.jpg", "gone.jpg"])

    plan = plan_training_set(pool, backgrounds=0.0, seed=1)

    assert plan.splits["test"] == ["n001.jpg", "p003.jpg", "p004.jpg"]  # never trimmed, even at --backgrounds 0
    assert not set(plan.splits["test"]) & set(plan.splits["train"] + plan.splits["val"])


def test_annotated_images_not_yet_decided_are_refused_with_a_pointer_to_annotate(tmp_path):
    pool = pool_with(tmp_path, positives=20, backgrounds=2)
    reserved = pool.reserved()
    annotations = {n: pool.annotation(n) for n in pool.images()}
    undecided = TestReserve(reserved=reserved, not_reserved=set(annotations) - reserved - {"n000.jpg", "n001.jpg"})
    Pool.create(tmp_path, pool.labels, annotations, reserve=undecided)  # nothing decided yet

    with pytest.raises(JdasError, match=r"2 annotated images are not decided.*jdas annotate"):
        plan_training_set(Pool.open(tmp_path), seed=1)


def test_a_test_reserve_short_of_its_enforced_background_ratio_is_warned_about(tmp_path):
    pool = pool_with(tmp_path, positives=300, backgrounds=30, reserved=[f"p{i:03d}.jpg" for i in range(30)],
                     background_ratio=0.1)

    plan = plan_training_set(pool, seed=1)

    assert any("Test reserve has 0% Background images, below its 10%" in w for w in plan.warnings)


def test_a_proportional_test_reserve_is_never_warned_about_its_background_images(tmp_path):
    pool = pool_with(tmp_path, positives=300, backgrounds=30, reserved=[f"p{i:03d}.jpg" for i in range(30)])
    pool.reshuffle(pool.plan_reshuffle(background_ratio="proportional"), "2026-11-28T10:00:00")

    plan = plan_training_set(Pool.open(tmp_path), seed=1)

    assert not any("Test reserve has" in w for w in plan.warnings)


def test_count_never_shrinks_the_test_split(tmp_path):
    pool = pool_with(tmp_path, positives=100)

    full = plan_training_set(pool, backgrounds=0.0, seed=1)
    small = plan_training_set(pool, backgrounds=0.0, seed=1, count=20)

    assert small.splits["test"] == full.splits["test"]
    assert len(small.splits["train"]) + len(small.splits["val"]) == 20


def test_a_discarded_image_reserved_for_test_leaves_the_test_split_but_stays_reserved(tmp_path):
    pool = pool_with(tmp_path, positives=30)
    pool.discard("p009.jpg")

    plan = plan_training_set(pool, seed=2)

    assert "p009.jpg" not in all_names(plan)
    assert plan.splits["test"] == ["p019.jpg", "p029.jpg"]


def test_nothing_reserved_yet_gives_an_empty_test_split_with_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=4)  # too few: nothing reserved

    plan = plan_training_set(pool, val=0.25, backgrounds=0.0, seed=1)

    assert plan.splits["test"] == []
    assert any("reserved for Test" in w for w in plan.warnings)


def test_same_seed_gives_the_same_plan_and_a_seed_is_always_recorded(tmp_path):
    pool = pool_with(tmp_path, positives=30)

    first = plan_training_set(pool, backgrounds=0.0, seed=42)
    again = plan_training_set(pool, backgrounds=0.0, seed=42)
    other = plan_training_set(pool, backgrounds=0.0, seed=43)
    unseeded = plan_training_set(pool, backgrounds=0.0)

    assert first.splits == again.splits
    assert first.splits != other.splits
    assert isinstance(unseeded.seed, int)
    assert plan_training_set(pool, backgrounds=0.0, seed=unseeded.seed).splits == unseeded.splits


@pytest.mark.parametrize("val", [-0.1, 1.0])
def test_impossible_val_fractions_are_refused(tmp_path, val):
    pool = pool_with(tmp_path, positives=10)
    with pytest.raises(JdasError, match="--val"):
        plan_training_set(pool, val=val, backgrounds=0.0, seed=1)


def backgrounds_in(plan, split):
    return [n for n in plan.splits[split] if n.startswith("n")]


def test_surplus_background_images_are_left_out_to_reach_the_ratio_in_every_split(tmp_path):
    pool = pool_with(tmp_path, positives=90, backgrounds=60)

    plan = plan_training_set(pool, val=0.2, backgrounds=0.25, seed=5)

    for split in ("train", "val"):
        share = len(backgrounds_in(plan, split)) / len(plan.splits[split])
        assert share == pytest.approx(0.25, abs=0.03), split
    positives = [n for n in all_names(plan) if n.startswith("p")]
    assert len(positives) == 90  # images with Boxes are never left out


def test_background_ratio_defaults_to_one_in_ten(tmp_path):
    pool = pool_with(tmp_path, positives=90, backgrounds=60)

    plan = plan_training_set(pool, val=0.2, seed=5)

    backgrounds = [n for n in all_names(plan) if n.startswith("n")]
    assert len(backgrounds) == pytest.approx(10, abs=1)


def test_zero_background_ratio_leaves_out_all_background_images(tmp_path):
    pool = pool_with(tmp_path, positives=20, backgrounds=10)

    plan = plan_training_set(pool, backgrounds=0.0, seed=1)

    assert all(n.startswith("p") for n in all_names(plan))
    assert len(all_names(plan)) == 20


def test_too_few_background_images_for_an_explicit_ratio_is_refused_with_the_maximum(tmp_path):
    pool = pool_with(tmp_path, positives=95, backgrounds=5)

    with pytest.raises(JdasError, match=r"5 Background images.*at most 0\.0\d"):
        plan_training_set(pool, backgrounds=0.2, seed=1)


def test_too_few_background_images_for_the_default_ratio_warns_and_uses_them_all(tmp_path):
    pool = pool_with(tmp_path, positives=95, backgrounds=5)

    plan = plan_training_set(pool, seed=1)

    assert len([n for n in all_names(plan) if n.startswith("n")]) == 5
    assert any("Background images" in w for w in plan.warnings)


@pytest.mark.parametrize("ratio", [-0.1, 1.0])
def test_impossible_background_ratio_is_refused(tmp_path, ratio):
    pool = pool_with(tmp_path, positives=10, backgrounds=10)
    with pytest.raises(JdasError, match="--backgrounds"):
        plan_training_set(pool, backgrounds=ratio, seed=1)


def test_discarded_images_are_left_out_without_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    make_image(tmp_path, "blurry.jpg")
    pool.discard("blurry.jpg")

    plan = plan_training_set(pool, backgrounds=0.0, seed=1)

    assert "blurry.jpg" not in all_names(plan)
    assert plan.warnings == []


def test_unannotated_images_are_counted_in_a_warning_and_left_out(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    make_image(tmp_path, "todo1.jpg")
    make_image(tmp_path, "todo2.jpg")

    plan = plan_training_set(pool, backgrounds=0.0, seed=1)

    assert len(all_names(plan)) == 10
    assert any("2 Unannotated" in w for w in plan.warnings)


def test_annotation_without_its_image_file_is_warned_about_and_left_out(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    (tmp_path / "p003.jpg").unlink()

    plan = plan_training_set(pool, backgrounds=0.0, seed=1)

    assert "p003.jpg" not in all_names(plan)
    assert any("p003.jpg" in w for w in plan.warnings)


def test_images_sharing_a_name_keep_only_the_first_with_a_one_line_note(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    make_image(tmp_path, "p004.png")
    pool.save_annotation("p004.png", [CAT])

    plan = plan_training_set(pool, backgrounds=0.0, seed=1)

    assert "p004.jpg" in all_names(plan)
    assert "p004.png" not in all_names(plan)
    assert [w for w in plan.warnings if "p004.png" in w] == ["skipped p004.png (same name as p004.jpg)"]


@pytest.mark.parametrize("positives", [1, 0], ids=["val-empty", "nothing-annotated"])
def test_a_split_that_ends_up_empty_is_refused(tmp_path, positives):
    pool = pool_with(tmp_path, positives=positives)
    with pytest.raises(JdasError, match="empty"):
        plan_training_set(pool, val=0.2, backgrounds=0.0, seed=1)


def test_labels_without_boxes_in_val_or_test_are_named_in_short_warnings(tmp_path):
    # Every image holds a cat; "dog" and "bird" never appear anywhere.
    pool = pool_with(tmp_path, positives=20, labels=("cat", "dog", "bird"))

    plan = plan_training_set(pool, val=0.2, backgrounds=0.0, seed=1)

    assert plan.label_gaps() == ["val: no dog", "val: no bird", "test: no dog", "test: no bird"]


def test_no_label_gaps_when_every_label_has_boxes(tmp_path):
    pool = pool_with(tmp_path, positives=20, labels=("cat",))

    plan = plan_training_set(pool, val=0.2, backgrounds=0.0, seed=1)

    assert plan.label_gaps() == []


def test_split_fractions_still_hold_after_surplus_background_images_are_left_out(tmp_path):
    pool = pool_with(tmp_path, positives=90, backgrounds=90)

    for seed in range(10):
        plan = plan_training_set(pool, val=0.2, backgrounds=0.1, seed=seed)

        learned_from = len(plan.splits["train"]) + len(plan.splits["val"])
        assert len(plan.splits["val"]) / learned_from == pytest.approx(0.2, abs=0.03), seed
        assert len(plan.splits["test"]) == 10, seed  # 9 with Boxes and 1 Background image


def test_incomplete_images_are_counted_in_a_warning_and_left_out(tmp_path):
    pool_with(tmp_path, positives=10, labels=("cat",))
    widened = Pool.open(tmp_path, labels=["cat", "dog"])
    for name in ["p000.jpg", "p001.jpg", "p002.jpg"]:
        widened.save_annotation(name, [CAT])  # checked for cat and dog again

    plan = plan_training_set(Pool.open(tmp_path), val=0.2, backgrounds=0.0, seed=1)

    assert all_names(plan) == ["p000.jpg", "p001.jpg", "p002.jpg"]
    assert any("7 Incomplete" in w for w in plan.warnings)
    assert not any("Unannotated" in w for w in plan.warnings)


def test_count_caps_the_total_with_the_background_ratio_inside_it(tmp_path):
    pool = pool_with(tmp_path, positives=200, backgrounds=100)

    plan = plan_training_set(pool, val=0.2, backgrounds=0.1, count=100, seed=1)

    names = plan.splits["train"] + plan.splits["val"]
    assert len(names) == 100
    assert len([n for n in names if n.startswith("n")]) == 10
    assert len(plan.splits["val"]) == 20


def test_same_seed_and_count_select_the_same_images(tmp_path):
    pool = pool_with(tmp_path, positives=50, backgrounds=20)

    first = plan_training_set(pool, count=30, seed=9)
    again = plan_training_set(pool, count=30, seed=9)

    assert first.splits == again.splits


def test_count_above_the_usable_images_uses_them_all_with_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=20)

    plan = plan_training_set(pool, backgrounds=0.0, count=500, seed=1)

    assert len(all_names(plan)) == 20
    assert any("--count 500" in w and "18 usable images not reserved" in w for w in plan.warnings)


def test_count_below_one_is_refused(tmp_path):
    pool = pool_with(tmp_path, positives=20)
    with pytest.raises(JdasError, match="--count"):
        plan_training_set(pool, count=0, seed=1)


# --- writing a YOLO Training set ------------------------------------------------------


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
    return plan_training_set(pool, val=0.2, seed=7)  # default ratio: one background, kept


def split_of(plan, name):
    return next(s for s, names in plan.splits.items() if name in names)


def test_images_land_in_their_split_folder(plan, tmp_path):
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


def test_background_image_gets_an_empty_label_file(plan, tmp_path):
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


def test_record_file_holds_seed_options_and_counts(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    record = json.loads((out / "jdas_structure.json").read_text())
    assert record["seed"] == 7
    assert record["options"] == {
        "val": 0.2, "backgrounds": 0.1, "count": None, "reserve_fraction": 0.1,
        "reserve_background_ratio": "proportional", "format": "yolo",
    }
    assert record["source"] == str((tmp_path / "images").resolve())
    assert record["counts"] == {split: len(names) for split, names in plan.splits.items()}
    assert sum(record["counts"].values()) == 10


def test_record_file_holds_the_reserve_draw_the_test_split_was_drawn_in(plan, tmp_path):
    write_yolo(plan, tmp_path / "first")
    plan.pool.reshuffle(plan.pool.plan_reshuffle(fraction=0.2), "2026-11-27T10:00:00")
    write_yolo(plan_training_set(plan.pool, val=0.2, seed=7), tmp_path / "second")

    def draw(name):
        return json.loads((tmp_path / name / "jdas_structure.json").read_text())["reserve_draw"]

    assert (draw("first"), draw("second")) == (1, 2)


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


def test_images_are_hard_links_to_the_pool(plan, tmp_path):
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    linked = out / "images" / "test" / "c7.jpg"
    assert linked.stat().st_ino == (plan.pool.folder / "c7.jpg").stat().st_ino


def test_a_missing_pool_image_is_reported_not_hidden_behind_a_copy(plan, tmp_path, monkeypatch):
    def missing(source, target):
        raise FileNotFoundError(errno.ENOENT, "No such file", str(source))

    copies = []
    monkeypatch.setattr(os, "link", missing)
    monkeypatch.setattr(shutil, "copy2", lambda *args: copies.append(args))

    with pytest.raises(FileNotFoundError):
        write_yolo(plan, tmp_path / "training_set")
    assert copies == []


@pytest.mark.parametrize("error", [errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP],
                         ids=["EXDEV", "EPERM", "EMLINK", "ENOTSUP"])
def test_images_are_copied_where_they_cannot_be_hard_linked(plan, tmp_path, monkeypatch, error):
    def cannot_link(source, target):
        raise OSError(error, os.strerror(error))

    monkeypatch.setattr(os, "link", cannot_link)
    out = tmp_path / "training_set"

    write_yolo(plan, out)

    copied = out / "images" / "test" / "c7.jpg"
    assert copied.read_bytes() == (plan.pool.folder / "c7.jpg").read_bytes()
    assert copied.stat().st_ino != (plan.pool.folder / "c7.jpg").stat().st_ino


# --- training on a subset of the Label set (ADR 0017) ---------------------------------

DOG = Box("dog", 0.3, 0.3, 0.1, 0.1)
BIRD = Box("bird", 0.7, 0.7, 0.1, 0.1)


def mixed_pool(tmp_path):
    """Cats, dogs and birds: p images hold a cat and a dog, d images only a dog, n images nothing."""
    annotations = {f"p{i:03d}.jpg": [CAT, DOG] for i in range(20)}
    annotations |= {f"d{i:03d}.jpg": [DOG] for i in range(10)}
    annotations |= {f"n{i:03d}.jpg": [] for i in range(5)}
    for name in annotations:
        make_image(tmp_path, name)
    reserved = {"p000.jpg", "p001.jpg", "d000.jpg"}
    reserve = TestReserve(reserved=reserved, not_reserved=set(annotations) - reserved)
    return Pool.create(tmp_path, ["bird", "cat", "dog"], annotations, reserve=reserve)


def test_only_labels_leaves_out_boxes_of_other_labels(tmp_path):
    plan = plan_training_set(mixed_pool(tmp_path), backgrounds=0.3, seed=1, only_labels=["cat"])

    assert plan.labels == ["cat"]
    assert plan.boxes("p003.jpg") == [CAT]
    assert plan.boxes("d003.jpg") == []
    assert plan.options["only_labels"] == ["cat"]


def test_an_image_with_only_other_labels_is_a_background_image_also_in_test(tmp_path):
    plan = plan_training_set(mixed_pool(tmp_path), backgrounds=0.3, seed=1, only_labels=["cat"])

    assert "d000.jpg" in plan.splits["test"]  # reserved, and now a Background image there
    used = set(plan.splits["train"] + plan.splits["val"])
    assert {n for n in used if n.startswith("d")}  # dog-only images train as Background images


def test_class_ids_follow_the_label_set_not_the_order_typed(tmp_path):
    pool = mixed_pool(tmp_path)
    plan = plan_training_set(pool, seed=1, only_labels=["dog", "cat"])

    write_yolo(plan, tmp_path / "set")

    assert plan.labels == ["cat", "dog"]
    assert (tmp_path / "set" / "data.yaml").read_text().endswith('names:\n  0: "cat"\n  1: "dog"\n')
    p = next((tmp_path / "set" / "labels").rglob("p003.txt"))
    assert [line.split()[0] for line in p.read_text().splitlines()] == ["0", "1"]


def test_images_need_only_be_checked_for_the_labels_trained_on(tmp_path):
    pool = mixed_pool(tmp_path)
    pool = Pool.open(tmp_path, labels=["bird", "cat", "dog", "fox"])  # every image is Incomplete now

    with pytest.raises(JdasError):
        plan_training_set(pool, seed=1)  # nothing is checked for fox
    plan = plan_training_set(pool, seed=1, only_labels=["cat", "dog"])

    assert {n for n in all_names(plan) if not n.startswith("n")} == {f"p{i:03d}.jpg" for i in range(20)} | {
        f"d{i:03d}.jpg" for i in range(10)}  # every image with Boxes is used
    assert not any("Incomplete" in warning for warning in plan.warnings)


@pytest.mark.parametrize("only, message", [(["cat", "wolf"], "wolf not in the Label set"), ([], "at least one")])
def test_only_labels_must_be_labels_of_the_pool(tmp_path, only, message):
    with pytest.raises(JdasError, match=message):
        plan_training_set(mixed_pool(tmp_path), seed=1, only_labels=only)


# --- leaving out Source folders (ADR 0028) --------------------------------------------


def with_sources(pool, folder_of):
    """Write a Manifest giving each image of `pool` the source folder `folder_of(name)`."""
    from jdas.manifest import MANIFEST_FILENAME, MANIFEST_MARKER
    lines = [f"{MANIFEST_MARKER} run 2026-11-25"]
    lines += [f"{n}\t{folder_of(n)}/{n}" for n in pool.images() if folder_of(n)]
    (pool.folder / MANIFEST_FILENAME).write_text("\n".join(lines) + "\n")
    return pool


def test_left_out_folders_leave_train_and_val_but_not_test(tmp_path):
    pool = with_sources(pool_with(tmp_path, positives=40, backgrounds=5),
                        lambda n: "/media/a" if n < "p020" else "/media/b")
    whole = plan_training_set(pool, seed=1)

    plan = plan_training_set(pool, seed=1, without_folders=["/media/a/"])

    used = set(plan.splits["train"] + plan.splits["val"])
    assert used and not any(n < "p020" for n in used)
    assert plan.splits["test"] == whole.splits["test"]
    assert "p009.jpg" in plan.splits["test"]
    assert plan.options["without_folders"] == ["/media/a"]
    assert "without_folders" not in whole.options
    assert any("left-out Source folders" in w for w in plan.warnings)
    assert written_fingerprint(plan, tmp_path / "part") == written_fingerprint(whole, tmp_path / "whole")


def test_by_hand_names_the_images_without_a_manifest_line(tmp_path):
    pool = with_sources(pool_with(tmp_path, positives=30), lambda n: "/media/a" if n < "p020" else None)

    plan = plan_training_set(pool, seed=1, without_folders=["by-hand"])

    assert not any(n >= "p020" for n in plan.splits["train"] + plan.splits["val"])


def test_a_folder_without_pictures_of_the_pool_is_refused(tmp_path):
    pool = with_sources(pool_with(tmp_path, positives=10), lambda n: "/media/a")

    with pytest.raises(JdasError, match="no picture of the Pool comes from /media/ab"):
        plan_training_set(pool, seed=1, without_folders=["/media/ab"])


# --- the Test fingerprint -------------------------------------------------------------


def written_fingerprint(plan, out):
    """The Test fingerprint a Training set written from `plan` into `out` records."""
    write_yolo(plan, out)
    return json.loads((out / "jdas_structure.json").read_text())["test_fingerprint"]


@pytest.mark.parametrize("only", [None, ["cat"]])
def test_the_test_fingerprint_follows_the_test_split_and_nothing_else(tmp_path, only):
    pool = pool_with(tmp_path / "pool", positives=30, backgrounds=5)
    first = written_fingerprint(plan_training_set(pool, count=10, backgrounds=0.0, seed=1, only_labels=only),
                                tmp_path / "first")
    other = written_fingerprint(plan_training_set(pool, val=0.5, backgrounds=0.0, seed=99, only_labels=only),
                                tmp_path / "other")

    assert len(first) == 16
    assert other == first  # other train and val Splits, the same Test split
    assert current_test_fingerprint(pool, only and Classes.plain(only)) == first
    pool.save_annotation("p009.jpg", [CAT, CAT])  # a reserved image's Boxes change
    assert current_test_fingerprint(pool, only and Classes.plain(only)) != first


def test_the_test_fingerprint_differs_from_a_run_on_the_whole_label_set(tmp_path):
    pool = mixed_pool(tmp_path)
    whole = plan_training_set(pool, seed=1)
    subset = plan_training_set(pool, seed=1, only_labels=["cat"])

    assert written_fingerprint(whole, tmp_path / "whole") != written_fingerprint(subset, tmp_path / "subset")
    assert "only_labels" not in whole.options


def test_without_a_test_split_data_yaml_names_no_test_folder_and_there_is_no_fingerprint(tmp_path):
    pool = pool_with(tmp_path / "pool", positives=4)  # too few: nothing reserved

    assert written_fingerprint(plan_training_set(pool, val=0.25, backgrounds=0.0, seed=1), tmp_path / "set") is None
    assert "test:" not in (tmp_path / "set" / "data.yaml").read_text()
