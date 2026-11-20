import json

import pytest
from conftest import make_image

from jdas.pool import Box, JdasError, Pool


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


def test_lost_image_leaves_queue_for_good(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")

    Pool.open(tmp_path, labels=["cat"]).lose("a.jpg")

    reopened = Pool.open(tmp_path)
    assert reopened.is_lost("a.jpg")
    assert reopened.queue() == ["b.jpg"]


def test_losing_an_annotated_image_discards_its_boxes(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [Box("cat", 0.5, 0.5, 0.1, 0.1)])

    pool.lose("a.jpg")

    reopened = Pool.open(tmp_path)
    assert reopened.annotation("a.jpg") is None
    assert reopened.is_lost("a.jpg")


def test_annotating_a_lost_image_recovers_it(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.lose("a.jpg")

    pool.save_annotation("a.jpg", [])

    reopened = Pool.open(tmp_path)
    assert not reopened.is_lost("a.jpg")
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


V2 = '{"version": 2, "labels": ["cat"], "annotations": {}, "lost": [], "test_reserve": %s}'


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"version": 1, "labels": ["cat"]}',
        '{"version": 99, "labels": ["cat"], "annotations": {}, "lost": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": [{"label": "cat"}]}}, "lost": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": [{"label": "dog", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]}}, "lost": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": []}}, "lost": ["a.jpg"]}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": []}, "lost": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["dog"], "boxes": []}}, "lost": []}',
        V2 % '{"fraction": 0.1, "reserved": ["a.jpg"], "not_reserved": ["a.jpg"]}',
        V2 % '{"fraction": 0.1, "reserved": "a.jpg", "not_reserved": []}',
        V2 % '{"fraction": 1.0, "reserved": [], "not_reserved": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {}, "lost": [], "test_reserve": {"fraction": 0.1, "reserved": [], "not_reserved": []}}',
    ],
    ids=["bad-json", "not-object", "missing-keys", "future-version", "incomplete-box",
         "unknown-label", "annotated-and-lost", "old-layout", "unknown-checked-label",
         "reserved-and-not", "reserved-not-a-list", "fraction-too-big", "reserve-in-version-1"],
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
    pool.lose("c.jpg")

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
    pool.lose("c.jpg")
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
    pool.lose("c.jpg")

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
        "lost": ["c.jpg"],
        "test_reserve": {"fraction": 0.1, "reserved": [], "not_reserved": []},
    }


def test_metadata_written_before_the_rename_to_lost_is_still_read(tmp_path):
    """Lost images used to be stored under "excluded"; they are rewritten as "lost"."""
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    (tmp_path / "jdas_metadata.json").write_text(
        '{"version": 1, "labels": ["cat"], "annotations": {}, "excluded": ["a.jpg"]}'
    )

    pool = Pool.open(tmp_path)
    assert pool.is_lost("a.jpg")
    pool.save_annotation("b.jpg", [])

    data = json.loads((tmp_path / "jdas_metadata.json").read_text())
    assert data["lost"] == ["a.jpg"]
    assert "excluded" not in data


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
    pool.lose("d.jpg")

    widened = Pool.open(tmp_path, labels=["cat", "dog"])

    assert widened.is_incomplete("a.jpg") and widened.is_incomplete("c.jpg")
    assert widened.checked_labels("c.jpg") == ["cat"]
    assert widened.queue() == ["a.jpg", "b.jpg", "c.jpg"]  # b is Unannotated, d is Lost


def test_saving_an_incomplete_image_completes_it(tmp_path):
    make_image(tmp_path, "a.jpg")
    Pool.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])
    widened = Pool.open(tmp_path, labels=["cat", "dog"])

    widened.save_annotation("a.jpg", [Box("dog", 0.5, 0.5, 0.1, 0.1)])

    assert Pool.open(tmp_path).queue() == []


def test_metadata_of_version_1_has_no_test_reserve_decisions_and_is_rewritten_as_version_2(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    (tmp_path / "jdas_metadata.json").write_text(
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": {"checked": ["cat"], "boxes": []}}, "lost": []}'
    )

    pool = Pool.open(tmp_path)
    assert not pool.is_decided("a.jpg")
    assert pool.reserve_fraction == 0.1
    pool.save_annotation("b.jpg", [])

    data = json.loads((tmp_path / "jdas_metadata.json").read_text())
    assert data["version"] == 2
    assert data["test_reserve"] == {"fraction": 0.1, "reserved": [], "not_reserved": []}


def test_test_reserve_decisions_survive_reopen(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)
    pool = Pool.open(tmp_path, labels=["cat"])
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        pool.save_annotation(name, [])

    pool.record_decisions(reserved=["b.jpg"], not_reserved=["c.jpg", "a.jpg"])

    reopened = Pool.open(tmp_path)
    assert reopened.is_reserved("b.jpg") and reopened.is_decided("b.jpg")
    assert not reopened.is_reserved("a.jpg") and reopened.is_decided("a.jpg")
    data = json.loads((tmp_path / "jdas_metadata.json").read_text())
    assert data["test_reserve"] == {"fraction": 0.1, "reserved": ["b.jpg"], "not_reserved": ["a.jpg", "c.jpg"]}


def test_a_decision_is_never_changed(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [])
    pool.record_decisions(reserved=["a.jpg"], not_reserved=[])

    with pytest.raises(JdasError, match="a.jpg"):
        pool.record_decisions(reserved=[], not_reserved=["a.jpg"])
    assert Pool.open(tmp_path).is_reserved("a.jpg")


def test_lost_and_reannotated_images_stay_reserved_for_test(tmp_path):
    make_image(tmp_path, "a.jpg")
    pool = Pool.open(tmp_path, labels=["cat"])
    pool.save_annotation("a.jpg", [])
    pool.record_decisions(reserved=["a.jpg"], not_reserved=[])

    pool.lose("a.jpg")
    assert Pool.open(tmp_path).is_reserved("a.jpg")
    pool.save_annotation("a.jpg", [Box("cat", 0.5, 0.5, 0.1, 0.1)])
    assert Pool.open(tmp_path).is_reserved("a.jpg")
