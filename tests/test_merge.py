import itertools

import pytest
from PIL import Image

from jdas.merge import merge_pools
from jdas.pool import Box, JdasError, Pool, TestReserve

_distinct = itertools.count(1)  # every made image gets unique pixels
CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)
DOG = Box("dog", 0.3, 0.3, 0.1, 0.1)


def pool_folder(path, images, labels=("cat", "dog")):
    """Make a Pool. `images` maps name -> list of Boxes, None (Unannotated) or "lost".

    Every image gets distinct pixels, so no two are byte-identical unless asked.
    """
    path.mkdir(parents=True)
    pool = Pool.create(path, list(labels), {})
    for name, record in images.items():
        n = next(_distinct)
        colour = (n * 53 % 256, n * 97 % 256, n * 151 % 256)  # far apart, survives JPEG
        Image.new("RGB", (16, 12), colour).save(path / name)
        if record == "lost":
            pool.lose(name)
        elif record is not None:
            pool.save_annotation(name, record)
    return path


def test_images_are_renumbered_in_input_order_then_filename_order(tmp_path):
    a = pool_folder(tmp_path / "a", {f"{i:04d}.jpg": [CAT] for i in range(1, 6)})
    b = pool_folder(tmp_path / "b", {"0001.jpg": [DOG], "0002.jpg": [], "0003.jpg": [CAT, DOG]})
    out = tmp_path / "merged"

    merge_pools([a, b], out)

    merged = Pool.open(out)
    assert merged.images() == [f"{i:04d}.jpg" for i in range(1, 9)]
    assert merged.annotation("0005.jpg") == [CAT]
    assert merged.annotation("0006.jpg") == [DOG]  # B's 0001.jpg
    assert merged.annotation("0007.jpg") == []  # B's Negative sample
    assert merged.annotation("0008.jpg") == [CAT, DOG]
    assert (out / "0006.jpg").read_bytes() == (b / "0001.jpg").read_bytes()


def test_lost_images_are_left_out_and_numbering_has_no_gaps(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": [CAT], "0002.jpg": "lost", "0003.jpg": [DOG]})
    b = pool_folder(tmp_path / "b", {"0001.jpg": "lost", "0002.jpg": []})
    out = tmp_path / "merged"

    report = merge_pools([a, b], out)

    merged = Pool.open(out)
    assert merged.images() == ["0001.jpg", "0002.jpg", "0003.jpg"]
    assert [merged.annotation(n) for n in merged.images()] == [[CAT], [DOG], []]
    assert [(r.copied, r.lost) for r in report.inputs] == [(2, 1), (1, 1)]


def test_unannotated_images_stay_unannotated_and_extensions_are_kept(tmp_path):
    a = pool_folder(tmp_path / "a", {"x.png": None, "y.jpg": [CAT]})
    b = pool_folder(tmp_path / "b", {"z.webp": None})
    out = tmp_path / "merged"

    merge_pools([a, b], out)

    merged = Pool.open(out)
    assert merged.images() == ["0001.png", "0002.jpg", "0003.webp"]
    assert merged.queue() == ["0001.png", "0003.webp"]


def test_label_sets_in_a_different_order_merge_in_the_first_inputs_order(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]}, labels=("cat", "dog"))
    b = pool_folder(tmp_path / "b", {"1.jpg": [DOG]}, labels=("dog", "cat"))
    out = tmp_path / "merged"

    merge_pools([a, b], out)

    assert Pool.open(out).labels == ["cat", "dog"]


def test_different_label_sets_are_refused_with_the_difference_and_nothing_written(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]}, labels=("cat", "dog"))
    b = pool_folder(tmp_path / "b", {"1.jpg": []}, labels=("cat", "guitar"))
    out = tmp_path / "merged"

    with pytest.raises(JdasError) as error:
        merge_pools([a, b], out)

    message = str(error.value)
    assert "guitar" in message and "dog" in message and str(b) in message
    assert not out.exists()


def test_input_without_metadata_is_refused(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]})
    raw = tmp_path / "raw"
    raw.mkdir()
    Image.new("RGB", (4, 4)).save(raw / "1.jpg")

    with pytest.raises(JdasError, match="jdas annotate"):
        merge_pools([a, raw], tmp_path / "merged")


def test_the_same_input_twice_is_refused(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]})

    with pytest.raises(JdasError, match="more than once"):
        merge_pools([a, tmp_path / "x" / ".." / "a"], tmp_path / "merged")


def test_non_empty_output_is_refused_and_left_alone(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]})
    b = pool_folder(tmp_path / "b", {"1.jpg": [DOG]})
    out = tmp_path / "merged"
    out.mkdir()
    (out / "keep.txt").write_text("keep")

    with pytest.raises(JdasError, match="not empty"):
        merge_pools([a, b], out)

    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def same_picture(source, name, target, new_name, record):
    """Put a byte-identical copy of source/name into target as new_name, with `record`."""
    (target / new_name).write_bytes((source / name).read_bytes())
    pool = Pool.open(target)
    if record == "lost":
        pool.lose(new_name)
    elif record is not None:
        pool.save_annotation(new_name, record)


def test_identical_picture_in_two_inputs_is_kept_once(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": [CAT], "0002.jpg": []})
    b = pool_folder(tmp_path / "b", {"0002.jpg": [DOG]})
    same_picture(a, "0001.jpg", b, "0001.jpg", [CAT])

    report = merge_pools([a, b], tmp_path / "merged")

    merged = Pool.open(tmp_path / "merged")
    assert merged.images() == ["0001.jpg", "0002.jpg", "0003.jpg"]
    assert merged.annotation("0003.jpg") == [DOG]
    assert [(r.copied, r.duplicates) for r in report.inputs] == [(2, 0), (1, 1)]
    assert report.warnings == []


def test_identical_picture_lost_in_either_input_is_left_out_entirely(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": [CAT], "0002.jpg": []})
    b = pool_folder(tmp_path / "b", {"0002.jpg": [DOG]})
    same_picture(a, "0001.jpg", b, "0001.jpg", "lost")

    merge_pools([a, b], tmp_path / "merged")

    merged = Pool.open(tmp_path / "merged")
    assert [merged.annotation(n) for n in merged.images()] == [[], [DOG]]


def test_annotation_beats_unannotated_for_an_identical_picture(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": None})
    b = pool_folder(tmp_path / "b", {})
    same_picture(a, "0001.jpg", b, "0009.jpg", [DOG])

    merge_pools([a, b], tmp_path / "merged")

    merged = Pool.open(tmp_path / "merged")
    assert merged.images() == ["0001.jpg"]
    assert merged.annotation("0001.jpg") == [DOG]


def test_differing_annotations_of_an_identical_picture_keep_the_first_with_a_warning(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": [CAT]})
    b = pool_folder(tmp_path / "b", {})
    same_picture(a, "0001.jpg", b, "0005.jpg", [DOG])

    report = merge_pools([a, b], tmp_path / "merged")

    assert Pool.open(tmp_path / "merged").annotation("0001.jpg") == [CAT]
    assert len(report.warnings) == 1
    assert "0005.jpg" in report.warnings[0] and "0001.jpg" in report.warnings[0]


def write_manifest(folder, entries, marker="# dataset-picker run 2026-11-18"):
    lines = [marker] + [f"{name}\t{source}" for name, source in entries]
    (folder / "manifest.txt").write_text("\n".join(lines) + "\n")


def manifest_entries(folder):
    lines = (folder / "manifest.txt").read_text().splitlines()
    assert lines[0].startswith("# dataset-picker")
    return [tuple(line.split("\t")) for line in lines if line and not line.startswith("#")]


def test_manifests_are_merged_under_the_new_names(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": [CAT], "0002.jpg": "lost", "0003.jpg": []})
    write_manifest(a, [("0001.jpg", "/v/clip.mp4@1.000"), ("0002.jpg", "/p/blurry.jpg"),
                       ("0003.jpg", "/p/IMG_1.jpg")])
    b = pool_folder(tmp_path / "b", {"0001.jpg": [DOG], "0002.jpg": None})
    write_manifest(b, [("0001.jpg", "/v/clip.mp4@9.000"), ("0002.jpg", "/p/IMG_2.jpg")])
    out = tmp_path / "merged"

    merge_pools([a, b], out)

    assert manifest_entries(out) == [
        ("0001.jpg", "/v/clip.mp4@1.000"),
        ("0002.jpg", "/p/IMG_1.jpg"),
        ("0003.jpg", "/v/clip.mp4@9.000"),
        ("0004.jpg", "/p/IMG_2.jpg"),
    ]


def test_inputs_without_a_manifest_give_no_manifest(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]})
    b = pool_folder(tmp_path / "b", {"1.jpg": [DOG]})

    merge_pools([a, b], tmp_path / "merged")

    assert not (tmp_path / "merged" / "manifest.txt").exists()


def test_images_from_an_input_without_a_manifest_have_no_manifest_line(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]})
    b = pool_folder(tmp_path / "b", {"1.jpg": [DOG]})
    write_manifest(b, [("1.jpg", "/p/IMG_9.jpg")])

    merge_pools([a, b], tmp_path / "merged")

    assert manifest_entries(tmp_path / "merged") == [("0002.jpg", "/p/IMG_9.jpg")]


def test_a_foreign_manifest_txt_is_ignored_with_a_warning(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT]})
    b = pool_folder(tmp_path / "b", {"1.jpg": [DOG]})
    write_manifest(b, [("1.jpg", "/p/x.jpg")], marker="# my notes")

    report = merge_pools([a, b], tmp_path / "merged")

    assert not (tmp_path / "merged" / "manifest.txt").exists()
    assert any("manifest.txt" in w for w in report.warnings)


def test_annotation_without_its_image_file_is_warned_about_and_left_out(tmp_path):
    a = pool_folder(tmp_path / "a", {"1.jpg": [CAT], "2.jpg": [DOG]})
    b = pool_folder(tmp_path / "b", {"1.jpg": []})
    (a / "2.jpg").unlink()

    report = merge_pools([a, b], tmp_path / "merged")

    assert Pool.open(tmp_path / "merged").images() == ["0001.jpg", "0002.jpg"]
    assert any("2.jpg" in w and str(a) in w for w in report.warnings)


def incomplete_pool(path, name, boxes, checked, labels=("cat", "dog")):
    """A Pool with one image whose Annotation was checked only for `checked`."""
    path.mkdir(parents=True)
    n = next(_distinct)
    Image.new("RGB", (16, 12), (n * 53 % 256, n * 97 % 256, n * 151 % 256)).save(path / name)
    Pool.create(path, list(labels), {name: boxes}, checked={name: checked})
    return path


def test_checked_labels_are_carried_over(tmp_path):
    a = incomplete_pool(tmp_path / "a", "1.jpg", [CAT], ["cat"])
    b = pool_folder(tmp_path / "b", {"1.jpg": [DOG]})

    merge_pools([a, b], tmp_path / "merged")

    merged = Pool.open(tmp_path / "merged")
    assert merged.checked_labels("0001.jpg") == ["cat"]
    assert merged.is_incomplete("0001.jpg")
    assert merged.checked_labels("0002.jpg") == ["cat", "dog"]


def test_identical_picture_keeps_the_copy_checked_for_more_labels(tmp_path):
    a = incomplete_pool(tmp_path / "a", "1.jpg", [CAT], ["cat"])
    b = pool_folder(tmp_path / "b", {})
    same_picture(a, "1.jpg", b, "1.jpg", [CAT, DOG])  # checked for cat and dog

    report = merge_pools([a, b], tmp_path / "merged")

    merged = Pool.open(tmp_path / "merged")
    assert merged.annotation("0001.jpg") == [CAT, DOG]
    assert not merged.is_incomplete("0001.jpg")
    assert report.warnings == []


def set_reserve(folder, reserved, not_reserved):
    """Rewrite a Pool's Metadata file with exactly these Test reserve decisions."""
    pool = Pool.open(folder)
    annotations = {n: pool.annotation(n) for n in pool.images() if pool.annotation(n) is not None}
    Pool.create(folder, pool.labels, annotations, reserve=TestReserve(reserved=reserved, not_reserved=not_reserved))


def test_test_reserve_decisions_are_carried_over_under_the_new_names(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": [CAT], "0002.jpg": [], "0003.jpg": [DOG]})
    set_reserve(a, reserved={"0001.jpg"}, not_reserved={"0002.jpg"})
    b = pool_folder(tmp_path / "b", {"0001.jpg": [DOG]})
    set_reserve(b, reserved={"0001.jpg"}, not_reserved=set())

    merge_pools([a, b], tmp_path / "merged")

    merged = Pool.open(tmp_path / "merged")
    assert merged.reserved() == {"0001.jpg", "0004.jpg"}
    assert merged.is_decided("0002.jpg") and not merged.is_reserved("0002.jpg")
    assert not merged.is_decided("0003.jpg")


def test_an_identical_picture_reserved_in_either_input_stays_reserved(tmp_path):
    a = pool_folder(tmp_path / "a", {"0001.jpg": [CAT]})
    b = pool_folder(tmp_path / "b", {})
    same_picture(a, "0001.jpg", b, "0001.jpg", [CAT])
    set_reserve(a, reserved=set(), not_reserved={"0001.jpg"})
    set_reserve(b, reserved={"0001.jpg"}, not_reserved=set())

    merge_pools([a, b], tmp_path / "merged")

    assert Pool.open(tmp_path / "merged").reserved() == {"0001.jpg"}
