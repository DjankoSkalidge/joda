import pytest
from conftest import make_image

from jdas.pool import Box, JdasError, Pool
from jdas.structure import plan_training_set

CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)


def pool_with(tmp_path, positives=0, negatives=0, labels=("cat", "dog")):
    """A Pool with `positives` images holding one cat Box, and `negatives` Negative samples."""
    pool = Pool.open(tmp_path, labels=list(labels))
    for i in range(positives):
        make_image(tmp_path, f"p{i:03d}.jpg")
        pool.save_annotation(f"p{i:03d}.jpg", [CAT])
    for i in range(negatives):
        make_image(tmp_path, f"n{i:03d}.jpg")
        pool.save_annotation(f"n{i:03d}.jpg", [])
    return pool


def all_names(plan):
    return sorted(n for split in plan.splits.values() for n in split)


def test_images_are_divided_by_the_split_fractions(tmp_path):
    pool = pool_with(tmp_path, positives=10)

    plan = plan_training_set(pool, val=0.2, negatives=0.0, seed=1)

    # One in ten is reserved for Test; val is a fifth of the other nine.
    sizes = {split: len(names) for split, names in plan.splits.items()}
    assert sizes == {"train": 7, "val": 2, "test": 1}
    assert all_names(plan) == [f"p{i:03d}.jpg" for i in range(10)]


def record(pool, plan):
    """What `jdas structure` does once the Training set is written."""
    pool.record_decisions(plan.new_reserved, plan.new_not_reserved)


def test_a_tenth_of_the_images_with_boxes_is_reserved_with_the_negative_ratio(tmp_path):
    pool = pool_with(tmp_path, positives=100, negatives=50)

    plan = plan_training_set(pool, negatives=0.2, seed=1)

    test = plan.splits["test"]
    assert len([n for n in test if n.startswith("p")]) == 10
    assert len([n for n in test if n.startswith("n")]) == 2  # 2 of 12 is about 0.2
    assert sorted(plan.new_reserved) == test
    assert sorted(plan.new_reserved + plan.new_not_reserved) == sorted(pool.images())


def test_planning_changes_nothing_in_the_pool(tmp_path):
    pool = pool_with(tmp_path, positives=30)
    before = (tmp_path / "jdas_metadata.json").read_text()

    plan_training_set(pool, seed=1)

    assert (tmp_path / "jdas_metadata.json").read_text() == before
    assert not any(pool.is_decided(n) for n in pool.images())


def test_decided_images_keep_their_split_after_the_pool_grows(tmp_path):
    pool = pool_with(tmp_path, positives=50, negatives=10)
    first = plan_training_set(pool, seed=1)
    record(pool, first)
    for i in range(50, 100):
        make_image(tmp_path, f"p{i:03d}.jpg")
        pool.save_annotation(f"p{i:03d}.jpg", [CAT])

    second = plan_training_set(pool, seed=2)

    assert set(first.splits["test"]) <= set(second.splits["test"])
    assert not set(first.new_not_reserved) & set(second.splits["test"])
    assert len([n for n in second.splits["test"] if n.startswith("p")]) == 10
    assert all(n >= "p050" for n in second.new_reserved + second.new_not_reserved)


def test_a_pool_that_grows_a_few_images_at_a_time_still_reaches_the_fraction(tmp_path):
    pool = pool_with(tmp_path, positives=0)
    for i in range(30):
        make_image(tmp_path, f"p{i:03d}.jpg")
        pool.save_annotation(f"p{i:03d}.jpg", [CAT])
        if i % 3 == 2:  # a Training set after every third image
            record(pool, plan_training_set(pool, val=0.0, negatives=0.0, seed=i))

    assert len(pool.reserved()) == 3


def test_count_never_shrinks_the_test_split(tmp_path):
    pool = pool_with(tmp_path, positives=100)

    full = plan_training_set(pool, negatives=0.0, seed=1)
    small = plan_training_set(pool, negatives=0.0, seed=1, count=20)

    assert small.splits["test"] == full.splits["test"]
    assert len(small.splits["train"]) + len(small.splits["val"]) == 20
    assert sorted(small.new_reserved) == sorted(full.new_reserved)  # every image is still decided


def test_a_lost_image_reserved_for_test_leaves_the_test_split_but_stays_reserved(tmp_path):
    pool = pool_with(tmp_path, positives=30)
    record(pool, plan_training_set(pool, seed=1))
    gone = sorted(pool.reserved())[0]
    pool.lose(gone)

    plan = plan_training_set(pool, seed=2)

    assert gone not in all_names(plan)
    assert pool.is_reserved(gone)
    assert plan.new_reserved == []  # the reserve is not topped up for it


def test_nothing_reserved_yet_gives_an_empty_test_split_with_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=4)

    plan = plan_training_set(pool, val=0.25, negatives=0.0, seed=1)

    assert plan.splits["test"] == []
    assert any("reserved for Test" in w for w in plan.warnings)


def test_same_seed_gives_the_same_plan_and_a_seed_is_always_recorded(tmp_path):
    pool = pool_with(tmp_path, positives=30)

    first = plan_training_set(pool, negatives=0.0, seed=42)
    again = plan_training_set(pool, negatives=0.0, seed=42)
    other = plan_training_set(pool, negatives=0.0, seed=43)
    unseeded = plan_training_set(pool, negatives=0.0)

    assert first.splits == again.splits
    assert first.splits != other.splits
    assert isinstance(unseeded.seed, int)
    assert plan_training_set(pool, negatives=0.0, seed=unseeded.seed).splits == unseeded.splits


@pytest.mark.parametrize("val", [-0.1, 1.0])
def test_impossible_val_fractions_are_refused(tmp_path, val):
    pool = pool_with(tmp_path, positives=10)
    with pytest.raises(JdasError, match="--val"):
        plan_training_set(pool, val=val, negatives=0.0, seed=1)


def negatives_in(plan, split):
    return [n for n in plan.splits[split] if n.startswith("n")]


def test_surplus_negative_samples_are_left_out_to_reach_the_ratio_in_every_split(tmp_path):
    pool = pool_with(tmp_path, positives=90, negatives=60)

    plan = plan_training_set(pool, val=0.2, negatives=0.25, seed=5)

    for split in ("train", "val"):
        share = len(negatives_in(plan, split)) / len(plan.splits[split])
        assert share == pytest.approx(0.25, abs=0.03), split
    positives = [n for n in all_names(plan) if n.startswith("p")]
    assert len(positives) == 90  # images with Boxes are never left out


def test_negative_ratio_defaults_to_one_in_ten(tmp_path):
    pool = pool_with(tmp_path, positives=90, negatives=60)

    plan = plan_training_set(pool, val=0.2, seed=5)

    negatives = [n for n in all_names(plan) if n.startswith("n")]
    assert len(negatives) == pytest.approx(10, abs=1)


def test_zero_negative_ratio_leaves_out_all_negative_samples(tmp_path):
    pool = pool_with(tmp_path, positives=20, negatives=10)

    plan = plan_training_set(pool, negatives=0.0, seed=1)

    assert all(n.startswith("p") for n in all_names(plan))
    assert len(all_names(plan)) == 20


def test_too_few_negative_samples_for_an_explicit_ratio_is_refused_with_the_maximum(tmp_path):
    pool = pool_with(tmp_path, positives=95, negatives=5)

    with pytest.raises(JdasError, match=r"5 Negative samples.*at most 0\.0\d"):
        plan_training_set(pool, negatives=0.2, seed=1)


def test_too_few_negative_samples_for_the_default_ratio_warns_and_uses_them_all(tmp_path):
    pool = pool_with(tmp_path, positives=95, negatives=5)

    plan = plan_training_set(pool, seed=1)

    assert len([n for n in all_names(plan) if n.startswith("n")]) == 5
    assert any("Negative samples" in w for w in plan.warnings)


@pytest.mark.parametrize("ratio", [-0.1, 1.0])
def test_impossible_negative_ratio_is_refused(tmp_path, ratio):
    pool = pool_with(tmp_path, positives=10, negatives=10)
    with pytest.raises(JdasError, match="--negatives"):
        plan_training_set(pool, negatives=ratio, seed=1)


def test_lost_images_are_left_out_without_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    make_image(tmp_path, "blurry.jpg")
    pool.lose("blurry.jpg")

    plan = plan_training_set(pool, negatives=0.0, seed=1)

    assert "blurry.jpg" not in all_names(plan)
    assert plan.warnings == []


def test_unannotated_images_are_counted_in_a_warning_and_left_out(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    make_image(tmp_path, "todo1.jpg")
    make_image(tmp_path, "todo2.jpg")

    plan = plan_training_set(pool, negatives=0.0, seed=1)

    assert len(all_names(plan)) == 10
    assert any("2 Unannotated" in w for w in plan.warnings)


def test_annotation_without_its_image_file_is_warned_about_and_left_out(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    (tmp_path / "p003.jpg").unlink()

    plan = plan_training_set(pool, negatives=0.0, seed=1)

    assert "p003.jpg" not in all_names(plan)
    assert any("p003.jpg" in w for w in plan.warnings)


def test_images_sharing_a_name_keep_only_the_first_with_a_one_line_note(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    make_image(tmp_path, "p004.png")
    pool.save_annotation("p004.png", [CAT])

    plan = plan_training_set(pool, negatives=0.0, seed=1)

    assert "p004.jpg" in all_names(plan)
    assert "p004.png" not in all_names(plan)
    assert [w for w in plan.warnings if "p004.png" in w] == ["skipped p004.png (same name as p004.jpg)"]


@pytest.mark.parametrize("positives", [1, 0], ids=["val-empty", "nothing-annotated"])
def test_a_split_that_ends_up_empty_is_refused(tmp_path, positives):
    pool = pool_with(tmp_path, positives=positives)
    with pytest.raises(JdasError, match="empty"):
        plan_training_set(pool, val=0.2, negatives=0.0, seed=1)


def test_labels_without_boxes_in_val_or_test_are_named_in_short_warnings(tmp_path):
    # Every image holds a cat; "dog" and "bird" never appear anywhere.
    pool = pool_with(tmp_path, positives=20, labels=("cat", "dog", "bird"))

    plan = plan_training_set(pool, val=0.2, negatives=0.0, seed=1)

    assert plan.label_gaps() == ["val: no dog", "val: no bird", "test: no dog", "test: no bird"]


def test_no_label_gaps_when_every_label_has_boxes(tmp_path):
    pool = pool_with(tmp_path, positives=20, labels=("cat",))

    plan = plan_training_set(pool, val=0.2, negatives=0.0, seed=1)

    assert plan.label_gaps() == []


def test_split_fractions_still_hold_after_surplus_negative_samples_are_left_out(tmp_path):
    pool = pool_with(tmp_path, positives=90, negatives=90)

    for seed in range(10):
        plan = plan_training_set(pool, val=0.2, negatives=0.1, seed=seed)

        learned_from = len(plan.splits["train"]) + len(plan.splits["val"])
        assert len(plan.splits["val"]) / learned_from == pytest.approx(0.2, abs=0.03), seed
        assert len(plan.splits["test"]) == 10, seed  # 9 with Boxes and 1 Negative sample


def test_incomplete_images_are_counted_in_a_warning_and_left_out(tmp_path):
    pool_with(tmp_path, positives=10, labels=("cat",))
    widened = Pool.open(tmp_path, labels=["cat", "dog"])
    for name in ["p000.jpg", "p001.jpg", "p002.jpg"]:
        widened.save_annotation(name, [CAT])  # checked for cat and dog again

    plan = plan_training_set(Pool.open(tmp_path), val=0.2, negatives=0.0, seed=1)

    assert all_names(plan) == ["p000.jpg", "p001.jpg", "p002.jpg"]
    assert any("7 Incomplete" in w for w in plan.warnings)
    assert not any("Unannotated" in w for w in plan.warnings)


def test_count_caps_the_total_with_the_negative_ratio_inside_it(tmp_path):
    pool = pool_with(tmp_path, positives=200, negatives=100)

    plan = plan_training_set(pool, val=0.2, negatives=0.1, count=100, seed=1)

    names = plan.splits["train"] + plan.splits["val"]
    assert len(names) == 100
    assert len([n for n in names if n.startswith("n")]) == 10
    assert len(plan.splits["val"]) == 20


def test_same_seed_and_count_select_the_same_images(tmp_path):
    pool = pool_with(tmp_path, positives=50, negatives=20)

    first = plan_training_set(pool, count=30, seed=9)
    again = plan_training_set(pool, count=30, seed=9)

    assert first.splits == again.splits


def test_count_above_the_usable_images_uses_them_all_with_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=20)

    plan = plan_training_set(pool, negatives=0.0, count=500, seed=1)

    assert len(all_names(plan)) == 20
    assert any("--count 500" in w and "18 usable images not reserved" in w for w in plan.warnings)


def test_count_below_one_is_refused(tmp_path):
    pool = pool_with(tmp_path, positives=20)
    with pytest.raises(JdasError, match="--count"):
        plan_training_set(pool, count=0, seed=1)
