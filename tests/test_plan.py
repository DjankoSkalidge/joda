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

    plan = plan_training_set(pool, val=0.2, test=0.0, negatives=0.0, seed=1)

    assert len(plan.splits["train"]) == 8
    assert len(plan.splits["val"]) == 2
    assert plan.splits["test"] == []
    assert all_names(plan) == [f"p{i:03d}.jpg" for i in range(10)]


def test_test_split_is_filled_when_asked_for(tmp_path):
    pool = pool_with(tmp_path, positives=20)

    plan = plan_training_set(pool, val=0.2, test=0.1, negatives=0.0, seed=1)

    sizes = {split: len(names) for split, names in plan.splits.items()}
    assert sizes == {"train": 14, "val": 4, "test": 2}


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


@pytest.mark.parametrize(
    "val, test",
    [(-0.1, 0.0), (0.0, 1.0), (0.6, 0.5), (1.0, 0.0)],
)
def test_impossible_fractions_are_refused(tmp_path, val, test):
    pool = pool_with(tmp_path, positives=10)
    with pytest.raises(JdasError):
        plan_training_set(pool, val=val, test=test, negatives=0.0, seed=1)


def write_manifest(folder, entries, marker="# dataset-picker run 2026-11-18"):
    lines = [marker, "# seed: 1"] + [f"{name}\t{source}" for name, source in entries]
    (folder / "manifest.txt").write_text("\n".join(lines) + "\n")


def split_of(plan, name):
    return next(split for split, names in plan.splits.items() if name in names)


def test_frames_from_one_video_never_end_up_in_different_splits(tmp_path):
    pool = pool_with(tmp_path, positives=60)
    # p000-p049: ten videos of five frames each; p050-p059: still photos.
    entries = [(f"p{i:03d}.jpg", f"/media/clip{i // 5}.mp4@{i % 5}.000") for i in range(50)]
    entries += [(f"p{i:03d}.jpg", f"/media/photos/IMG_{i}.jpg") for i in range(50, 60)]
    write_manifest(tmp_path, entries)

    for seed in range(20):
        plan = plan_training_set(pool, val=0.2, test=0.1, negatives=0.0, seed=seed)
        for clip in range(10):
            frames = {split_of(plan, f"p{clip * 5 + k:03d}.jpg") for k in range(5)}
            assert len(frames) == 1, f"seed {seed}: clip{clip} divided over {frames}"
        assert all_names(plan) == [f"p{i:03d}.jpg" for i in range(60)]


def test_split_sizes_stay_close_to_the_fractions_with_source_groups(tmp_path):
    pool = pool_with(tmp_path, positives=100)
    write_manifest(tmp_path, [(f"p{i:03d}.jpg", f"/v/clip{i // 4}.mp4@{i % 4}.000") for i in range(100)])

    plan = plan_training_set(pool, val=0.2, test=0.0, negatives=0.0, seed=3)

    assert 16 <= len(plan.splits["val"]) <= 24


def test_without_a_manifest_every_image_stands_alone(tmp_path):
    pool = pool_with(tmp_path, positives=10)

    plan = plan_training_set(pool, val=0.5, test=0.0, negatives=0.0, seed=1)

    assert len(plan.splits["val"]) == 5
    assert plan.warnings == []


def test_a_foreign_manifest_txt_is_ignored_with_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    write_manifest(tmp_path, [(f"p{i:03d}.jpg", "/v/one.mp4@1.000") for i in range(10)], marker="# shopping list")

    plan = plan_training_set(pool, val=0.5, test=0.0, negatives=0.0, seed=1)

    assert len(plan.splits["val"]) == 5  # not grouped
    assert any("manifest.txt" in w for w in plan.warnings)


def test_manifest_lines_for_files_no_longer_in_the_folder_are_ignored(tmp_path):
    pool = pool_with(tmp_path, positives=4)
    write_manifest(tmp_path, [("gone.jpg", "/v/a.mp4@1.000"), ("p000.jpg", "/v/a.mp4@2.000")])

    plan = plan_training_set(pool, val=0.25, test=0.0, negatives=0.0, seed=1)

    assert all_names(plan) == ["p000.jpg", "p001.jpg", "p002.jpg", "p003.jpg"]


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


@pytest.mark.parametrize(
    "positives, val, test",
    [(1, 0.2, 0.0), (3, 0.0, 0.1), (0, 0.2, 0.0)],
    ids=["val-empty", "test-empty", "nothing-annotated"],
)
def test_a_split_that_ends_up_empty_is_refused(tmp_path, positives, val, test):
    pool = pool_with(tmp_path, positives=positives)
    with pytest.raises(JdasError, match="empty"):
        plan_training_set(pool, val=val, test=test, negatives=0.0, seed=1)


def test_one_video_covering_the_whole_folder_cannot_be_split(tmp_path):
    pool = pool_with(tmp_path, positives=10)
    write_manifest(tmp_path, [(f"p{i:03d}.jpg", f"/v/only.mp4@{i}.000") for i in range(10)])

    with pytest.raises(JdasError, match="empty"):
        plan_training_set(pool, val=0.2, negatives=0.0, seed=1)


def test_labels_without_boxes_in_val_or_test_are_named_in_short_warnings(tmp_path):
    # Every image holds a cat; "dog" and "bird" never appear anywhere.
    pool = pool_with(tmp_path, positives=20, labels=("cat", "dog", "bird"))

    plan = plan_training_set(pool, val=0.2, test=0.1, negatives=0.0, seed=1)

    assert plan.label_gaps() == ["val: no dog", "val: no bird", "test: no dog", "test: no bird"]


def test_no_label_gaps_for_a_test_split_that_was_not_asked_for(tmp_path):
    pool = pool_with(tmp_path, positives=20, labels=("cat",))

    plan = plan_training_set(pool, val=0.2, negatives=0.0, seed=1)

    assert plan.label_gaps() == []


def test_split_fractions_still_hold_after_surplus_negative_samples_are_left_out(tmp_path):
    pool = pool_with(tmp_path, positives=90, negatives=90)

    for seed in range(10):
        plan = plan_training_set(pool, val=0.2, test=0.1, negatives=0.1, seed=seed)

        total = len(all_names(plan))
        assert len(plan.splits["val"]) / total == pytest.approx(0.2, abs=0.03), seed
        assert len(plan.splits["test"]) / total == pytest.approx(0.1, abs=0.03), seed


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

    names = all_names(plan)
    assert len(names) == 100
    assert len([n for n in names if n.startswith("n")]) == 10
    assert len(plan.splits["val"]) == 20


def test_count_keeps_or_drops_whole_source_groups(tmp_path):
    pool = pool_with(tmp_path, positives=100)
    write_manifest(tmp_path, [(f"p{i:03d}.jpg", f"/v/clip{i // 5}.mp4@{i % 5}.000") for i in range(100)])

    plan = plan_training_set(pool, negatives=0.0, count=52, seed=4)

    kept = set(all_names(plan))
    assert 48 <= len(kept) <= 56
    for clip in range(20):
        frames = {f"p{clip * 5 + k:03d}.jpg" for k in range(5)}
        assert frames <= kept or not (frames & kept), f"clip{clip} was cut in two"


def test_same_seed_and_count_select_the_same_images(tmp_path):
    pool = pool_with(tmp_path, positives=50, negatives=20)

    first = plan_training_set(pool, count=30, seed=9)
    again = plan_training_set(pool, count=30, seed=9)

    assert first.splits == again.splits


def test_count_above_the_usable_images_uses_them_all_with_a_warning(tmp_path):
    pool = pool_with(tmp_path, positives=20)

    plan = plan_training_set(pool, negatives=0.0, count=500, seed=1)

    assert len(all_names(plan)) == 20
    assert any("--count 500" in w and "20 usable" in w for w in plan.warnings)


def test_count_below_one_is_refused(tmp_path):
    pool = pool_with(tmp_path, positives=20)
    with pytest.raises(JdasError, match="--count"):
        plan_training_set(pool, count=0, seed=1)
