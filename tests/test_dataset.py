import json
from pathlib import Path

import pytest
from conftest import make_image
from jdas.dataset import Box, Dataset, JdasError


def test_queue_lists_top_level_images_sorted_by_filename(tmp_path):
    for name in ["b.png", "a.jpg", "c.JPEG", "d.webp", "e.bmp", "sub/f.jpg"]:
        make_image(tmp_path, name)
    (tmp_path / "notes.txt").write_text("not an image")

    dataset = Dataset.open(tmp_path, labels=["cat"])

    assert dataset.queue() == ["a.jpg", "b.png", "c.JPEG", "d.webp", "e.bmp"]


def test_saved_annotation_survives_reopen_and_leaves_queue(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    box = Box("cat", 0.5, 0.25, 0.2, 0.1)

    Dataset.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [box])

    reopened = Dataset.open(tmp_path)
    assert reopened.annotation("a.jpg") == [box]
    assert reopened.queue() == ["b.jpg"]


def test_empty_annotation_is_a_negative_sample_not_unannotated(tmp_path):
    make_image(tmp_path, "a.jpg")

    Dataset.open(tmp_path, labels=["cat"]).save_annotation("a.jpg", [])

    reopened = Dataset.open(tmp_path)
    assert reopened.annotation("a.jpg") == []
    assert reopened.queue() == []


def test_unannotated_image_has_no_annotation(tmp_path):
    make_image(tmp_path, "a.jpg")
    assert Dataset.open(tmp_path, labels=["cat"]).annotation("a.jpg") is None


def test_lost_image_leaves_queue_for_good(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")

    Dataset.open(tmp_path, labels=["cat"]).lose("a.jpg")

    reopened = Dataset.open(tmp_path)
    assert reopened.is_lost("a.jpg")
    assert reopened.queue() == ["b.jpg"]


def test_losing_an_annotated_image_discards_its_boxes(tmp_path):
    make_image(tmp_path, "a.jpg")
    dataset = Dataset.open(tmp_path, labels=["cat"])
    dataset.save_annotation("a.jpg", [Box("cat", 0.5, 0.5, 0.1, 0.1)])

    dataset.lose("a.jpg")

    reopened = Dataset.open(tmp_path)
    assert reopened.annotation("a.jpg") is None
    assert reopened.is_lost("a.jpg")


def test_annotating_a_lost_image_recovers_it(tmp_path):
    make_image(tmp_path, "a.jpg")
    dataset = Dataset.open(tmp_path, labels=["cat"])
    dataset.lose("a.jpg")

    dataset.save_annotation("a.jpg", [])

    reopened = Dataset.open(tmp_path)
    assert not reopened.is_lost("a.jpg")
    assert reopened.annotation("a.jpg") == []


def test_first_run_requires_labels(tmp_path):
    make_image(tmp_path, "a.jpg")
    with pytest.raises(JdasError, match="--labels"):
        Dataset.open(tmp_path)


def test_stored_labels_are_used_when_none_given(tmp_path):
    make_image(tmp_path, "a.jpg")
    Dataset.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    assert Dataset.open(tmp_path).labels == ["cat", "dog"]


def test_new_labels_are_appended_and_stored_order_wins(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    Dataset.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    dataset = Dataset.open(tmp_path, labels=["bird", "dog", "cat"])
    assert dataset.labels == ["cat", "dog", "bird"]
    dataset.save_annotation("b.jpg", [])

    assert Dataset.open(tmp_path).labels == ["cat", "dog", "bird"]


def test_leaving_out_a_stored_label_is_an_error(tmp_path):
    make_image(tmp_path, "a.jpg")
    Dataset.open(tmp_path, labels=["cat", "dog"]).save_annotation("a.jpg", [])

    with pytest.raises(JdasError, match="dog"):
        Dataset.open(tmp_path, labels=["cat"])


def test_duplicate_or_blank_labels_are_rejected(tmp_path):
    with pytest.raises(JdasError):
        Dataset.open(tmp_path, labels=["cat", "cat"])
    with pytest.raises(JdasError):
        Dataset.open(tmp_path, labels=["cat", " "])


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"version": 1, "labels": ["cat"]}',
        '{"version": 99, "labels": ["cat"], "annotations": {}, "lost": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": [{"label": "cat"}]}, "lost": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": [{"label": "dog", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]}, "lost": []}',
        '{"version": 1, "labels": ["cat"], "annotations": {"a.jpg": []}, "lost": ["a.jpg"]}',
    ],
    ids=["bad-json", "not-object", "missing-keys", "future-version", "incomplete-box",
         "unknown-label", "annotated-and-lost"],
)
def test_damaged_metadata_is_refused_and_left_untouched(tmp_path, content):
    path = tmp_path / "jdas_metadata.json"
    path.write_text(content)

    with pytest.raises(JdasError, match="jdas_metadata.json"):
        Dataset.open(tmp_path, labels=["cat"])

    assert path.read_text() == content


def test_redo_queue_holds_exactly_the_named_images_whatever_their_status(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]:
        make_image(tmp_path, name)
    dataset = Dataset.open(tmp_path, labels=["cat"])
    dataset.save_annotation("a.jpg", [])
    dataset.lose("c.jpg")

    assert dataset.queue(redo=["c.jpg", "a.jpg", "b.jpg"]) == ["c.jpg", "a.jpg", "b.jpg"]


def test_redo_of_an_image_not_in_the_folder_is_an_error(tmp_path):
    make_image(tmp_path, "a.jpg")
    dataset = Dataset.open(tmp_path, labels=["cat"])

    with pytest.raises(JdasError, match="nope.jpg"):
        dataset.queue(redo=["a.jpg", "nope.jpg"])


def test_missing_images_lists_recorded_images_whose_file_is_gone(tmp_path):
    for name in ["a.jpg", "b.jpg", "c.jpg"]:
        make_image(tmp_path, name)
    dataset = Dataset.open(tmp_path, labels=["cat"])
    dataset.save_annotation("a.jpg", [])
    dataset.save_annotation("b.jpg", [])
    dataset.lose("c.jpg")
    (tmp_path / "a.jpg").unlink()
    (tmp_path / "c.jpg").unlink()

    reopened = Dataset.open(tmp_path)
    assert reopened.missing_images() == ["a.jpg", "c.jpg"]
    assert reopened.annotation("a.jpg") == []  # kept, never silently dropped


def test_metadata_file_layout(tmp_path):
    """The structuring tool reads this file, so its layout is a contract."""
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    make_image(tmp_path, "c.jpg")
    dataset = Dataset.open(tmp_path, labels=["cat", "dog"])
    dataset.save_annotation("b.jpg", [Box("dog", 0.5, 0.25, 0.2, 0.1)])
    dataset.save_annotation("a.jpg", [])
    dataset.lose("c.jpg")

    assert json.loads((tmp_path / "jdas_metadata.json").read_text()) == {
        "version": 1,
        "labels": ["cat", "dog"],
        "annotations": {
            "a.jpg": [],
            "b.jpg": [{"label": "dog", "cx": 0.5, "cy": 0.25, "w": 0.2, "h": 0.1}],
        },
        "lost": ["c.jpg"],
    }


def test_metadata_written_before_the_rename_to_lost_is_still_read(tmp_path):
    """Lost images used to be stored under "excluded"; they are rewritten as "lost"."""
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    (tmp_path / "jdas_metadata.json").write_text(
        '{"version": 1, "labels": ["cat"], "annotations": {}, "excluded": ["a.jpg"]}'
    )

    dataset = Dataset.open(tmp_path)
    assert dataset.is_lost("a.jpg")
    dataset.save_annotation("b.jpg", [])

    data = json.loads((tmp_path / "jdas_metadata.json").read_text())
    assert data["lost"] == ["a.jpg"]
    assert "excluded" not in data
