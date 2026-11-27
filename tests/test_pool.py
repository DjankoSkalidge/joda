import json
import os
import random
import stat

import pytest
from conftest import make_image

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import Pool, TestReserve


def test_queue_lists_top_level_images_sorted_by_filename(tmp_path):
    for name in ["b.png", "a.jpg", "c.JPEG", "d.webp", "e.bmp", "sub/f.jpg"]:
        make_image(tmp_path, name)
    (tmp_path / "notes.txt").write_text("not an image")

    pool = Pool.open(tmp_path, labels=["cat"])

    assert pool.queue() == ["a.jpg", "b.png", "c.JPEG", "d.webp", "e.bmp"]


def test_gifs_are_not_pool_images_because_ultralytics_cannot_train_on_them(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.gif")

    assert Pool.open(tmp_path, labels=["cat"]).queue() == ["a.jpg"]


def test_saved_annotation_survives_reopen_and_leaves_queue(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    box = Box("cat", 0.5, 0.25, 0.2, 0.1)

    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [box])

    reopened = Pool.open(tmp_path)
    assert reopened.annotation("a.jpg") == [box]
    assert reopened.queue() == ["b.jpg"]


def test_empty_annotation_is_a_negative_sample_not_unannotated(tmp_path):
    make_image(tmp_path, "a.jpg")

    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])

    reopened = Pool.open(tmp_path)
    assert reopened.annotation("a.jpg") == []
    assert reopened.queue() == []


def test_unannotated_image_has_no_annotation(tmp_path):
    make_image(tmp_path, "a.jpg")
    assert Pool.open(tmp_path, labels=["cat"]).annotation("a.jpg") is None


def test_discarded_image_leaves_queue_for_good(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")

    Pool.open(tmp_path, labels=["cat"]).discard("a.jpg")

    reopened = Pool.open(tmp_path)
    assert reopened.is_discarded("a.jpg")
    assert reopened.queue() == ["b.jpg"]


def test_discarding_an_annotated_image_drops_its_boxes(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [Box("cat", 0.5, 0.5, 0.1, 0.1)])

    pool.discard("a.jpg")

    reopened = Pool.open(tmp_path)
    assert reopened.annotation("a.jpg") is None
    assert reopened.is_discarded("a.jpg")


def test_annotating_a_discarded_image_recovers_it(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.discard("a.jpg")

    pool.save_annotation("a.jpg", [])

    reopened = Pool.open(tmp_path)
    assert not reopened.is_discarded("a.jpg")
    assert reopened.annotation("a.jpg") == []


def test_first_run_requires_labels(tmp_path):
    make_image(tmp_path, "a.jpg")
    with pytest.raises(JdasError, match="--labels"):
        Pool.open(tmp_path)


def test_stored_labels_are_used_when_none_given(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    assert Pool.open(tmp_path).labels == ["cat", "dog"]


def test_new_labels_are_appended_and_stored_order_wins(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    Pool.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    pool = Pool.open(tmp_path, labels=["bird", "dog", "cat"])
    assert pool.labels == ["cat", "dog", "bird"]
    pool.save_annotation("b.jpg", [])

    assert Pool.open(tmp_path).labels == ["cat", "dog", "bird"]


def test_leaving_out_a_stored_label_is_an_error(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    with pytest.raises(JdasError, match="dog"):
        Pool.open(tmp_path, labels=["cat"])


def test_duplicate_or_blank_labels_are_rejected(tmp_path):
    with pytest.raises(JdasError):
        Pool.open(tmp_path, labels=["cat", "cat"])
    with pytest.raises(JdasError):
        Pool.open(tmp_path, labels=["cat", " "])


V2 = '{"version": 2, "labels": ["cat"], "annotations": {}, "discarded": [], "test_reserve": %s}'
R = '"fraction": 0.1, "negative_ratio": 0.1'


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"version": 1, "labels": ["cat"]}',
        '{"version": 99, "labels": ["cat"], "annotations": {}, "discarded": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": [{"label": "cat"}]}}, "discarded": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": [{"label": "dog", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]}}, "discarded": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": []}}, "discarded": ["a.jpg"]}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": []}, "discarded": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["dog"], "boxes": []}}, "discarded": []}',
        V2 % ('{' + R + ', "reserved": ["a.jpg"], "not_reserved": ["a.jpg"]}'),
        V2 % ('{' + R + ', "reserved": "a.jpg", "not_reserved": []}'),
        V2 % '{"fraction": 1.0, "negative_ratio": 0.1, "reserved": [], "not_reserved": []}',
        V2 % '{"fraction": 0.1, "negative_ratio": -0.5, "reserved": [], "not_reserved": []}',
        V2 % '{"fraction": 0.1, "reserved": [], "not_reserved": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {}, "discarded": [], "test_reserve": {' + R + ', "reserved": [], "not_reserved": []}}',
    ],
    ids=["bad-json", "not-object", "missing-keys", "future-version", "incomplete-box",
         "unknown-label", "annotated-and-discarded", "old-layout", "unknown-checked-label",
         "reserved-and-not", "reserved-not-a-list", "fraction-too-big", "negative-ratio-below-zero",
         "no-negative-ratio", "reserve-in-version-1"],
)
def test_damaged_metadata_is_refused_and_left_untouched(tmp_path, content):
    path = tmp_path / "jdas_metadata.json"
    path.write_text(content)

    with pytest.raises(JdasError, match="jdas_metadata.json"):
        Pool.open(tmp_path, labels=["cat"])

    assert path.read_text() == content


def test_redo_queue_holds_exactly_the_named_images_whatever_their_status(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]:
        make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [])
    pool.discard("c.jpg")

    assert pool.queue(redo=["c.jpg", "a.jpg", "b.jpg"]) == ["c.jpg", "a.jpg", "b.jpg"]


def test_redo_of_an_image_not_in_the_folder_is_an_error(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])

    with pytest.raises(JdasError, match="nope.jpg"):
        pool.queue(redo=["a.jpg", "nope.jpg"])


def test_missing_images_lists_recorded_images_whose_file_is_gone(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [])
    pool.save_annotation("b.jpg", [])
    pool.discard("c.jpg")
    (tmp_path / "a.jpg").unlink()
    (tmp_path / "c.jpg").unlink()

    reopened = Pool.open(tmp_path)
    assert reopened.missing_images() == ["a.jpg", "c.jpg"]
    assert reopened.annotation("a.jpg") == []  # kept, never silently dropped


def test_metadata_file_layout(tmp_path):
    """The structuring tool reads this file, so its layout is a contract."""
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    make_image(tmp_path, "c.jpg")
    pool = Pool.open(tmp_path, labels=["cat", "dog"])
    pool.save_annotation("b.jpg", [Box("dog", 0.5, 0.25, 0.2, 0.1)])
    pool.save_annotation("a.jpg", [])
    pool.discard("c.jpg")
    reserve = json.loads((tmp_path / "jdas_metadata.json").read_text())["test_reserve"]
    assert sorted(reserve["reserved"] + reserve["not_reserved"]) == ["a.jpg", "b.jpg"]

    assert json.loads((tmp_path / "jdas_metadata.json").read_text()) == {
        "version": 2,
        "labels": ["cat", "dog"],
        "annotations": {
            "a.jpg": {"checked": ["cat", "dog"], "boxes": []},
            "b.jpg": {
                "checked": ["cat", "dog"],
                "boxes": [{"label": "dog", "cx": 0.5, "cy": 0.25, "w": 0.2, "h": 0.1}],
            },
        },
        "discarded": ["c.jpg"],
        "test_reserve": {"fraction": 0.1, "negative_ratio": 0.1, **{k: reserve[k] for k in ("reserved", "not_reserved")}},
    }


@pytest.mark.parametrize("old_key", ["lost", "excluded"])
def test_metadata_written_before_the_rename_to_discarded_is_still_read(tmp_path, old_key):
    """Discarded images used to be stored under "lost", and before that "excluded"; they are rewritten as "discarded"."""
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    (tmp_path / "jdas_metadata.json").write_text(
        '{"version": 1, "labels": ["cat"], "annotations": {}, "%s": ["a.jpg"]}' % old_key
    )

    pool = Pool.open(tmp_path)
    assert pool.is_discarded("a.jpg")
    pool.save_annotation("b.jpg", [])

    data = json.loads((tmp_path / "jdas_metadata.json").read_text())
    assert data["discarded"] == ["a.jpg"]
    assert old_key not in data


def test_saved_annotation_is_checked_for_the_whole_label_set(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [Box("cat", 0.5, 0.5, 0.1, 0.1)])

    reopened = Pool.open(tmp_path)
    assert reopened.checked_labels("a.jpg") == ["cat", "dog"]
    assert not reopened.is_incomplete("a.jpg")


def test_adding_a_label_makes_annotated_images_incomplete_and_queues_them_in_filename_order(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]:
        make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [Box("cat", 0.5, 0.5, 0.1, 0.1)])
    pool.save_annotation("c.jpg", [])  # a Negative sample was only checked for cat
    pool.discard("d.jpg")

    widened = Pool.open(tmp_path, labels=["cat", "dog"])

    assert widened.is_incomplete("a.jpg") and widened.is_incomplete("c.jpg")
    assert widened.checked_labels("c.jpg") == ["cat"]
    assert widened.queue() == ["a.jpg", "b.jpg", "c.jpg"]  # b is Unannotated, d is Discarded


def test_saving_an_incomplete_image_completes_it(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])
    widened = Pool.open(tmp_path, labels=["cat", "dog"])

    widened.save_annotation("a.jpg", [Box("dog", 0.5, 0.5, 0.1, 0.1)])

    assert Pool.open(tmp_path).queue() == []


def test_metadata_of_version_1_has_no_test_reserve_decisions_and_is_rewritten_as_version_2(tmp_path):
    make_image(tmp_path, "a.jpg")
    (tmp_path / "jdas_metadata.json").write_text(
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": []}}, "discarded": []}'
    )

    pool = Pool.open(tmp_path)
    assert pool.undecided() == ["a.jpg"]
    assert (pool.reserve_fraction, pool.reserve_negative_ratio) == (0.1, 0.1)
    assert pool.decide_undecided()[0] == 1

    data = json.loads((tmp_path / "jdas_metadata.json").read_text())
    assert data["version"] == 2
    assert Pool.open(tmp_path).undecided() == []


def annotated_pool(tmp_path, positives, negatives, seed=1, **reserve):
    """A Pool whose annotated images are all still undecided, with a seeded decider."""
    annotations = {f"p{i:03d}.jpg": [CAT] for i in range(positives)}
    annotations |= {f"n{i:03d}.jpg": [] for i in range(negatives)}
    return Pool.create(tmp_path, ["cat"], annotations, reserve=TestReserve(**reserve), rng=random.Random(seed))


CAT = Box("cat", 0.5, 0.5, 0.1, 0.1)


def test_the_first_save_decides_an_image_and_later_changes_never_do(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])

    pool.save_annotation("a.jpg", [])
    assert Pool.open(tmp_path).is_decided("a.jpg")
    reserved = pool.is_reserved("a.jpg")

    for change in (lambda: pool.save_annotation("a.jpg", [CAT]), lambda: pool.discard("a.jpg"),
                   lambda: pool.save_annotation("a.jpg", [])):
        change()
        assert Pool.open(tmp_path).is_reserved("a.jpg") == reserved
        assert Pool.open(tmp_path).is_decided("a.jpg")


def test_an_image_discarded_without_being_annotated_is_never_decided(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])

    pool.discard("a.jpg")

    assert not Pool.open(tmp_path).is_decided("a.jpg")


@pytest.mark.parametrize("seed", range(5))
def test_about_a_tenth_of_the_images_with_boxes_is_reserved_with_a_tenth_negative_samples(tmp_path, seed):
    pool = annotated_pool(tmp_path, positives=300, negatives=50, seed=seed)

    decided, reserved = pool.decide_undecided()

    assert decided == 350
    with_boxes = len([n for n in pool.reserved() if n.startswith("p")])
    negatives = len([n for n in pool.reserved() if n.startswith("n")])
    assert 28 < with_boxes <= 31  # within 2 behind and 1 ahead of 30
    assert 1 < negatives <= 5  # about a ninth of the images with Boxes: 1 in 10 of the reserve
    assert reserved == with_boxes + negatives


def test_the_reserve_follows_its_target_one_save_at_a_time(tmp_path):
    pool = Pool.open(tmp_path, labels=["cat"], rng=random.Random(3))
    for i in range(100):
        make_image(tmp_path, f"p{i:03d}.jpg")
        pool.save_annotation(f"p{i:03d}.jpg", [CAT])
        assert -2 < len(pool.reserved()) - 0.1 * (i + 1) <= 1


def test_negative_samples_annotated_before_any_image_with_boxes_can_still_be_reserved(tmp_path):
    for seed in range(5):
        (tmp_path / str(seed)).mkdir()
        pool = annotated_pool(tmp_path / str(seed), positives=0, negatives=50, seed=seed)
        pool.decide_undecided()
        assert len(pool.reserved()) in (1, 2), seed  # the target is at least 1


def test_no_negative_samples_are_reserved_at_a_zero_negative_ratio(tmp_path):
    pool = annotated_pool(tmp_path, positives=100, negatives=100, negative_ratio=0.0)

    pool.decide_undecided()

    assert not any(n.startswith("n") for n in pool.reserved())


def test_a_discarded_image_reserved_for_test_stays_reserved(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.create(tmp_path, ["cat"], {"a.jpg": [CAT]}, reserve=TestReserve(reserved={"a.jpg"}))

    pool.discard("a.jpg")
    assert Pool.open(tmp_path).is_reserved("a.jpg")
    pool.save_annotation("a.jpg", [])
    assert Pool.open(tmp_path).is_reserved("a.jpg")


def test_the_metadata_file_is_group_readable_like_any_other_new_file(tmp_path):
    # tempfile.mkstemp alone would leave the Metadata file 0600.
    old = os.umask(0o002)
    try:
        pool = Pool.create(tmp_path, ["cat"], {})
    finally:
        os.umask(old)

    assert stat.S_IMODE(pool.metadata_path.stat().st_mode) == 0o664


# --- checking an image for some Labels only (ADR 0034) ------------------------------------


def three_labels(tmp_path, *names):
    for name in names:
        make_image(tmp_path, name)
    return Pool.open(tmp_path, labels=["cat", "dog", "bird"])


def test_saving_for_some_labels_checks_only_those_and_leaves_the_image_incomplete(tmp_path):
    pool = three_labels(tmp_path, "a.jpg")

    pool.save_annotation("a.jpg", [Box("dog", 0.5, 0.5, 0.2, 0.2)], checked=["dog"])

    assert pool.checked_labels("a.jpg") == ["dog"]
    assert pool.is_incomplete("a.jpg")
    assert Pool.open(tmp_path).checked_labels("a.jpg") == ["dog"]  # kept in the Metadata file


def test_saving_for_some_labels_adds_them_to_the_labels_checked_before(tmp_path):
    pool = three_labels(tmp_path, "a.jpg")
    pool.save_annotation("a.jpg", [], checked=["bird"])

    pool.save_annotation("a.jpg", [], checked=["cat", "dog"])

    assert pool.checked_labels("a.jpg") == ["cat", "dog", "bird"]
    assert not pool.is_incomplete("a.jpg")


def test_checked_labels_must_be_in_the_label_set(tmp_path):
    pool = three_labels(tmp_path, "a.jpg")

    with pytest.raises(ValueError, match="fish"):
        pool.save_annotation("a.jpg", [], checked=["fish"])


def test_the_first_save_for_some_labels_decides_the_test_reserve(tmp_path):
    pool = three_labels(tmp_path, "a.jpg")

    pool.save_annotation("a.jpg", [], checked=["dog"])

    assert pool.is_decided("a.jpg")


def test_a_queue_for_some_labels_holds_the_images_not_yet_checked_for_one_of_them(tmp_path):
    pool = three_labels(tmp_path, "a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg")
    pool.save_annotation("a.jpg", [])  # every Label
    pool.save_annotation("b.jpg", [], checked=["dog"])
    pool.save_annotation("c.jpg", [], checked=["cat"])
    pool.discard("d.jpg")

    assert pool.queue(only=["dog"]) == ["c.jpg", "e.jpg"]
    assert pool.queue(only=["cat", "dog"]) == ["b.jpg", "c.jpg", "e.jpg"]
    assert pool.queue() == ["b.jpg", "c.jpg", "e.jpg"]  # Incomplete and Unannotated, as before


def test_a_redo_queue_for_some_labels_is_still_exactly_the_named_images(tmp_path):
    pool = three_labels(tmp_path, "a.jpg", "b.jpg")
    pool.save_annotation("a.jpg", [])

    assert pool.queue(redo=["a.jpg"], only=["dog"]) == ["a.jpg"]

