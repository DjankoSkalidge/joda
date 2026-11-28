import json
import os
import random
import stat

import pytest
from conftest import make_image

from jdas.box import Box
from jdas.errors import JdasError
from jdas.pool import PROPORTIONAL, Pool, TestReserve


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


def test_empty_annotation_is_a_background_image_not_unannotated(tmp_path):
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
        '{"version": 1, "labels": ["cat"], '
        '"annotations": {"a.jpg": {"checked": ["cat"], "boxes": [{"label": "cat"}]}}, "discarded": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], '
        '"boxes": [{"label": "dog", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]}}, "discarded": []}',
        '{"version": 1, "labels": ["cat"], '
        '"annotations": {"a.jpg": {"checked": ["cat"], "boxes": []}}, "discarded": ["a.jpg"]}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": []}, "discarded": []}',
        '{"version": 1, "labels": ["cat"], '
        '"annotations": {"a.jpg": {"checked": ["dog"], "boxes": []}}, "discarded": []}',
        V2 % ('{' + R + ', "reserved": ["a.jpg"], "not_reserved": ["a.jpg"]}'),
        V2 % ('{' + R + ', "reserved": "a.jpg", "not_reserved": []}'),
        V2 % '{"fraction": 1.0, "negative_ratio": 0.1, "reserved": [], "not_reserved": []}',
        V2 % '{"fraction": 0.1, "negative_ratio": -0.5, "reserved": [], "not_reserved": []}',
        V2 % '{"fraction": 0.1, "reserved": [], "not_reserved": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {}, "discarded": [], '
        '"test_reserve": {' + R + ', "reserved": [], "not_reserved": []}}',
    ],
    ids=["bad-json", "not-object", "missing-keys", "future-version", "incomplete-box",
         "unknown-label", "annotated-and-discarded", "old-layout", "unknown-checked-label",
         "reserved-and-not", "reserved-not-a-list", "fraction-too-big", "background-ratio-below-zero",
         "no-background-ratio", "reserve-in-version-1"],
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
        "version": 5,
        "labels": ["cat", "dog"],
        "annotations": {
            "a.jpg": {"checked": ["cat", "dog"], "boxes": []},
            "b.jpg": {
                "checked": ["cat", "dog"],
                "boxes": [{"label": "dog", "cx": 0.5, "cy": 0.25, "w": 0.2, "h": 0.1}],
            },
        },
        "discarded": ["c.jpg"],
        "test_reserve": {"fraction": 0.1, "background_ratio": "proportional", "draw": 1, "drawn": None,
                         "earlier_draws": [], **{k: reserve[k] for k in ("reserved", "not_reserved")}},
    }


@pytest.mark.parametrize("old_key", ["lost", "excluded"])
def test_metadata_written_before_the_rename_to_discarded_is_still_read(tmp_path, old_key):
    """Discarded images used to be stored under "lost", and before that "excluded".

    They are rewritten as "discarded".
    """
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
    pool.save_annotation("c.jpg", [])  # a Background image was only checked for cat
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


def test_metadata_of_version_1_has_no_test_reserve_decisions_and_takes_the_default_settings(tmp_path):
    make_image(tmp_path, "a.jpg")
    (tmp_path / "jdas_metadata.json").write_text(
        '{"version": 1, "labels": ["cat"], '
        '"annotations": {"a.jpg": {"checked": ["cat"], "boxes": []}}, "discarded": []}'
    )

    pool = Pool.open(tmp_path)
    assert pool.undecided() == ["a.jpg"]
    assert (pool.reserve_fraction, pool.reserve_background_ratio) == (0.1, PROPORTIONAL)
    assert pool.decide_undecided()[0] == 1

    data = json.loads((tmp_path / "jdas_metadata.json").read_text())
    assert data["version"] == 5
    assert Pool.open(tmp_path).undecided() == []


def annotated_pool(tmp_path, positives, backgrounds, seed=1, **reserve):
    """A Pool whose annotated images are all still undecided, with a seeded decider."""
    annotations = {f"p{i:03d}.jpg": [CAT] for i in range(positives)}
    annotations |= {f"n{i:03d}.jpg": [] for i in range(backgrounds)}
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
def test_about_a_tenth_of_the_images_with_boxes_is_reserved_with_a_tenth_background_images(tmp_path, seed):
    pool = annotated_pool(tmp_path, positives=300, backgrounds=50, seed=seed, background_ratio=0.1)

    decided, reserved = pool.decide_undecided()

    assert decided == 350
    with_boxes = len([n for n in pool.reserved() if n.startswith("p")])
    backgrounds = len([n for n in pool.reserved() if n.startswith("n")])
    assert 28 < with_boxes <= 31  # within 2 behind and 1 ahead of 30
    assert 1 < backgrounds <= 5  # about a ninth of the images with Boxes: 1 in 10 of the reserve
    assert reserved == with_boxes + backgrounds


def test_the_reserve_follows_its_target_one_save_at_a_time(tmp_path):
    pool = Pool.open(tmp_path, labels=["cat"], rng=random.Random(3))
    for i in range(100):
        make_image(tmp_path, f"p{i:03d}.jpg")
        pool.save_annotation(f"p{i:03d}.jpg", [CAT])
        assert -2 < len(pool.reserved()) - 0.1 * (i + 1) <= 1


def test_background_images_annotated_before_any_image_with_boxes_can_still_be_reserved(tmp_path):
    for seed in range(5):
        (tmp_path / str(seed)).mkdir()
        pool = annotated_pool(tmp_path / str(seed), positives=0, backgrounds=50, seed=seed, background_ratio=0.1)
        pool.decide_undecided()
        assert len(pool.reserved()) in (1, 2), seed  # the target is at least 1


def test_no_background_images_are_reserved_at_a_zero_background_ratio(tmp_path):
    pool = annotated_pool(tmp_path, positives=100, backgrounds=100, background_ratio=0.0)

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



# --- reshuffling the Test reserve (ADR 0035) ----------------------------------------------


def decided_pool(tmp_path, positives=100, backgrounds=20, reserved=None, seed=1, labels=("cat",), background_ratio=0.1,
                 **reserve):
    """Every image decided: p000-p009 and n000 reserved unless `reserved` says otherwise.

    The reserve has an enforced Background ratio of 0.1, so the Reshuffle tests can count against it.
    """
    annotations = {f"p{i:03d}.jpg": [CAT] for i in range(positives)}
    annotations |= {f"n{i:03d}.jpg": [] for i in range(backgrounds)}
    reserved = {f"p{i:03d}.jpg" for i in range(10)} | {"n000.jpg"} if reserved is None else set(reserved)
    reserved &= set(annotations)
    return Pool.create(tmp_path, list(labels), annotations, rng=random.Random(seed),
                       reserve=TestReserve(background_ratio=background_ratio, reserved=reserved,
                                           not_reserved=set(annotations) - reserved, **reserve))


def test_a_reshuffle_draws_exact_counts_from_the_images_not_reserved_now(tmp_path):
    pool = decided_pool(tmp_path)
    old = pool.reserved()

    plan = pool.plan_reshuffle()
    pool.reshuffle(plan, "2026-11-27T10:00:00")

    reopened = Pool.open(tmp_path)
    new = reopened.reserved()
    assert new == plan.reserved and not new & old
    assert len([n for n in new if n.startswith("p")]) == 10  # 10% of the 100 images with Boxes
    assert len([n for n in new if n.startswith("n")]) == 1  # a tenth of the reserve: 10 × 0.1 / 0.9, rounded
    assert all(reopened.is_decided(n) and not reopened.is_reserved(n) for n in old)  # back to train and val
    assert reopened.reserve_draw == 2
    assert (plan.draw, plan.moved_in, plan.moved_out) == (2, 11, 11)


def test_a_pool_never_reshuffled_is_on_draw_1(tmp_path):
    pool = decided_pool(tmp_path)

    assert pool.reserve_draw == 1
    assert json.loads(pool.metadata_path.read_text())["test_reserve"]["draw"] == 1


def test_a_reshuffle_keeps_the_earlier_draws_in_the_metadata_file(tmp_path):
    pool = decided_pool(tmp_path)
    first = pool.reserved()
    pool.reshuffle(pool.plan_reshuffle(), "2026-11-27T10:00:00")
    second = pool.reserved()
    pool.reshuffle(pool.plan_reshuffle(fraction=0.2), "2026-11-28T10:00:00")

    reserve = json.loads(pool.metadata_path.read_text())["test_reserve"]
    assert (reserve["draw"], reserve["drawn"], reserve["fraction"]) == (3, "2026-11-28T10:00:00", 0.2)
    assert reserve["earlier_draws"] == [
        {"draw": 1, "drawn": None, "fraction": 0.1, "background_ratio": 0.1, "reserved": sorted(first)},
        {"draw": 2, "drawn": "2026-11-27T10:00:00", "fraction": 0.1, "background_ratio": 0.1,
         "reserved": sorted(second)},
    ]
    assert Pool.open(tmp_path).reserve_draw == 3


def test_images_reserved_in_an_earlier_draw_can_be_drawn_again(tmp_path):
    pool = decided_pool(tmp_path, positives=20, backgrounds=0)  # half of them reserved
    first = pool.reserved()
    pool.reshuffle(pool.plan_reshuffle(fraction=0.5), "2026-11-27T10:00:00")  # the other half

    plan = pool.plan_reshuffle(fraction=0.5)

    assert plan.reserved == first  # nothing else is left to draw from


def test_a_reshuffle_takes_a_new_fraction_and_background_ratio(tmp_path):
    pool = decided_pool(tmp_path)

    pool.reshuffle(pool.plan_reshuffle(fraction=0.2, background_ratio=0.2), "2026-11-27T10:00:00")

    reopened = Pool.open(tmp_path)
    assert (reopened.reserve_fraction, reopened.reserve_background_ratio) == (0.2, 0.2)
    assert len([n for n in reopened.reserved() if n.startswith("p")]) == 20
    assert len([n for n in reopened.reserved() if n.startswith("n")]) == 5  # 20 × 0.2 / 0.8


@pytest.mark.parametrize(("settings", "message"), [
    ({"fraction": 0.95}, r"--reserve 0\.95 needs 95 images with Boxes .* 90 are not reserved now; at most 0\.9\b"),
    ({"background_ratio": 0.7},
     r"--reserve-backgrounds 0\.7 needs 23 Background images .* 19 are not reserved now; at most 0\.66\b"),
    ({"fraction": 1.0}, "--reserve must be at least 0 and below 1"),
])
def test_a_reshuffle_it_cannot_draw_is_refused_with_the_highest_setting_it_could(tmp_path, settings, message):
    pool = decided_pool(tmp_path)
    before = pool.metadata_path.read_text()

    with pytest.raises(JdasError, match=message):
        pool.plan_reshuffle(**settings)

    assert pool.metadata_path.read_text() == before


def test_the_highest_background_ratio_named_is_one_it_can_draw(tmp_path):
    pool = decided_pool(tmp_path, backgrounds=4)  # 3 not reserved

    with pytest.raises(JdasError, match=r"at most 0\.25\b"):
        pool.plan_reshuffle(background_ratio=0.5)

    assert len([n for n in pool.plan_reshuffle(background_ratio=0.25).reserved if n.startswith("n")]) == 3
    with pytest.raises(JdasError):
        pool.plan_reshuffle(background_ratio=0.26)


def test_too_few_background_images_for_the_pools_own_ratio_are_all_taken_with_a_warning(tmp_path):
    pool = decided_pool(tmp_path, backgrounds=1)  # n000, the only one, is reserved now

    plan = pool.plan_reshuffle()

    assert not any(n.startswith("n") for n in plan.reserved)
    assert plan.warnings == ["the Test reserve's Background ratio of 0.1 asks for 1 Background images, "
                             "but only 0 are not reserved now; it takes those"]


def test_a_pool_without_images_with_boxes_has_nothing_to_reshuffle(tmp_path):
    pool = decided_pool(tmp_path, positives=0, backgrounds=5, reserved=["n000.jpg"])

    with pytest.raises(JdasError, match="no annotated images with Boxes"):
        pool.plan_reshuffle()


def test_discarded_images_are_not_drawn_and_one_of_the_old_reserve_leaves_it(tmp_path):
    pool = decided_pool(tmp_path, positives=20, backgrounds=0)  # half reserved
    pool.discard("p000.jpg")  # reserved
    pool.discard("p015.jpg")  # not reserved

    plan = pool.plan_reshuffle(fraction=0.5)  # 9 of the 18 images with Boxes left: every one not reserved now
    pool.reshuffle(plan, "2026-11-27T10:00:00")

    assert plan.reserved == {f"p{i:03d}.jpg" for i in range(10, 20)} - {"p015.jpg"}
    assert not pool.is_reserved("p000.jpg") and pool.is_decided("p000.jpg")


def test_annotated_images_not_decided_yet_are_decided_by_the_reshuffle(tmp_path):
    pool = annotated_pool(tmp_path, positives=50, backgrounds=0)  # nothing decided

    pool.reshuffle(pool.plan_reshuffle(), "2026-11-27T10:00:00")

    assert pool.undecided() == []
    assert len(pool.reserved()) == 5


def test_images_annotated_after_a_reshuffle_are_decided_against_the_new_reserve(tmp_path):
    pool = decided_pool(tmp_path, backgrounds=0)
    pool.reshuffle(pool.plan_reshuffle(), "2026-11-27T10:00:00")

    for i in range(100, 200):
        pool.save_annotation(f"p{i:03d}.jpg", [CAT])

    assert 18 < len(pool.reserved()) <= 21  # on its target of 20, as one save at a time keeps it
    assert pool.reserve_draw == 2


def test_a_reshuffle_names_the_labels_without_a_box_in_the_new_reserve(tmp_path):
    dog = Box("dog", 0.5, 0.5, 0.1, 0.1)
    pool = decided_pool(tmp_path, labels=("cat", "dog"))
    pool.save_annotation("p000.jpg", [dog])  # the only dog: reserved now, so not drawn

    assert pool.plan_reshuffle().label_gaps == ["dog"]


def test_a_plan_from_before_the_pool_changed_draw_is_refused(tmp_path):
    pool = decided_pool(tmp_path)
    stale = pool.plan_reshuffle()
    pool.reshuffle(pool.plan_reshuffle(), "2026-11-27T10:00:00")

    with pytest.raises(ValueError, match="draw"):
        pool.reshuffle(stale, "2026-11-27T11:00:00")


V3 = '{"version": 3, "labels": ["cat"], "annotations": {}, "discarded": [], "test_reserve": %s}'
EMPTY = R + ', "reserved": [], "not_reserved": []'


@pytest.mark.parametrize("reserve", [
    '{' + EMPTY + '}',
    '{' + EMPTY + ', "draw": 0, "drawn": null, "earlier_draws": []}',
    '{' + EMPTY + ', "draw": 2, "drawn": 7, "earlier_draws": []}',
    '{' + EMPTY + ', "draw": 2, "drawn": null, "earlier_draws": [{"draw": 1}]}',
], ids=["no-draw", "draw-0", "drawn-not-a-date", "earlier-draw-incomplete"])
def test_a_damaged_reserve_draw_is_refused(tmp_path, reserve):
    (tmp_path / "jdas_metadata.json").write_text(V3 % reserve)

    with pytest.raises(JdasError, match="jdas_metadata.json"):
        Pool.open(tmp_path)


# --- a proportional Background ratio (ADR 0037) ---------------------------------------------


def test_a_proportional_reshuffle_takes_the_same_share_of_the_background_images(tmp_path):
    pool = decided_pool(tmp_path, positives=100, backgrounds=40)

    plan = pool.plan_reshuffle(background_ratio=PROPORTIONAL)
    pool.reshuffle(plan, "2026-11-28T10:00:00")

    reopened = Pool.open(tmp_path)
    assert reopened.reserve_background_ratio == PROPORTIONAL
    assert len([n for n in reopened.reserved() if n.startswith("p")]) == 10  # 10% of the 100
    assert len([n for n in reopened.reserved() if n.startswith("n")]) == 4  # and 10% of the 40, not 1
    assert plan.warnings == []


def test_a_proportional_ratio_is_kept_by_the_next_reshuffle_until_a_share_replaces_it(tmp_path):
    pool = decided_pool(tmp_path, positives=100, backgrounds=40)
    pool.reshuffle(pool.plan_reshuffle(background_ratio=PROPORTIONAL), "2026-11-27T10:00:00")

    assert pool.plan_reshuffle().background_ratio == PROPORTIONAL
    pool.reshuffle(pool.plan_reshuffle(background_ratio=0.1), "2026-11-28T10:00:00")

    data = json.loads(pool.metadata_path.read_text())
    assert data["test_reserve"]["background_ratio"] == 0.1
    assert [e["background_ratio"] for e in data["test_reserve"]["earlier_draws"]] == [0.1, PROPORTIONAL]
    assert Pool.open(tmp_path).reserve_background_ratio == 0.1


def test_too_few_background_images_for_a_proportional_reshuffle_are_all_taken_with_a_warning(tmp_path):
    reserved = {f"p{i:03d}.jpg" for i in range(10)} | {f"n{i:03d}.jpg" for i in range(18)}
    pool = decided_pool(tmp_path, positives=100, backgrounds=20, reserved=reserved)  # 2 not reserved

    plan = pool.plan_reshuffle(fraction=0.5, background_ratio=PROPORTIONAL)  # asks for 10

    assert len([n for n in plan.reserved if n.startswith("n")]) == 2
    assert plan.warnings == ["the Pool's own share of Background images asks for 10 of them, but only 2 "
                             "are not reserved now; it takes those"]


def test_with_a_proportional_ratio_annotate_reserves_background_images_like_images_with_boxes(tmp_path):
    pool = decided_pool(tmp_path, backgrounds=0)
    pool.reshuffle(pool.plan_reshuffle(background_ratio=PROPORTIONAL), "2026-11-28T10:00:00")

    for i in range(100):
        pool.save_annotation(f"n{i:03d}.jpg", [])
        reserved = len([n for n in pool.reserved() if n.startswith("n")])
        assert -2 < reserved - 0.1 * (i + 1) <= 1  # a tenth of them, however few images with Boxes there are


def test_undecided_background_images_are_decided_proportionally(tmp_path):
    pool = annotated_pool(tmp_path, positives=10, backgrounds=200, background_ratio=PROPORTIONAL)

    pool.decide_undecided()

    assert 18 < len([n for n in pool.reserved() if n.startswith("n")]) <= 21  # a tenth of 200, not of 10


def test_a_pool_started_proportional_writes_its_reserve_draw(tmp_path):
    pool = annotated_pool(tmp_path, positives=10, backgrounds=10, background_ratio=PROPORTIONAL)

    data = json.loads(pool.metadata_path.read_text())

    assert (data["test_reserve"]["background_ratio"], data["test_reserve"]["draw"]) == (PROPORTIONAL, 1)
    assert Pool.open(tmp_path).reserve_background_ratio == PROPORTIONAL


@pytest.mark.parametrize(("version", "ratio"), [(3, '"proportional"'), (4, '"half"'), (4, "1.0")])
def test_a_background_ratio_its_version_cannot_hold_is_refused(tmp_path, version, ratio):
    reserve = ('{"fraction": 0.1, "negative_ratio": %s, "reserved": [], "not_reserved": [], '
               '"draw": 1, "drawn": null, "earlier_draws": []}' % ratio)
    (tmp_path / "jdas_metadata.json").write_text(V3.replace('"version": 3', f'"version": {version}') % reserve)

    with pytest.raises(JdasError, match="negative_ratio"):
        Pool.open(tmp_path)


def test_a_reshuffle_refuses_a_background_ratio_that_is_neither_a_share_nor_proportional(tmp_path):
    with pytest.raises(JdasError, match="--reserve-backgrounds must be at least 0 and below 1, or proportional"):
        decided_pool(tmp_path).plan_reshuffle(background_ratio="half")


# --- the Background ratio's key (ADR 0042) ---------------------------------------------------


@pytest.mark.parametrize(("version", "ratio"), [(2, "0.2"), (3, "0.2"), (4, '"proportional"')])
def test_a_metadata_file_from_before_version_5_is_read_and_rewritten_with_background_ratio(tmp_path, version, ratio):
    make_image(tmp_path, "a.jpg")
    draws = ', "draw": 1, "drawn": null, "earlier_draws": []' if version >= 3 else ""
    reserve = '{"fraction": 0.1, "negative_ratio": %s, "reserved": [], "not_reserved": []%s}' % (ratio, draws)
    (tmp_path / "jdas_metadata.json").write_text(V2.replace('"version": 2', f'"version": {version}') % reserve)

    pool = Pool.open(tmp_path)
    assert pool.reserve_background_ratio == json.loads(ratio)
    pool.save_annotation("a.jpg", [])

    data = json.loads(pool.metadata_path.read_text())
    assert data["version"] == 5
    assert data["test_reserve"]["background_ratio"] == json.loads(ratio)
    assert "negative_ratio" not in data["test_reserve"]


def test_version_5_needs_background_ratio_not_negative_ratio(tmp_path):
    reserve = ('{"fraction": 0.1, "negative_ratio": 0.1, "reserved": [], "not_reserved": [], '
               '"draw": 1, "drawn": null, "earlier_draws": []}')
    (tmp_path / "jdas_metadata.json").write_text(V2.replace('"version": 2', '"version": 5') % reserve)

    with pytest.raises(JdasError, match="background_ratio"):
        Pool.open(tmp_path)
