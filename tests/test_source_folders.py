import pytest
from conftest import make_image

from jdas.box import Box
from jdas.errors import JdasError
from jdas.manifest import MANIFEST_FILENAME, MANIFEST_MARKER
from jdas.pool import Pool
from jdas.source_folders import BY_HAND, covers, folder_list, left_out_images, normalize, source_folders

CAT = Box("cat", 0.5, 0.5, 0.2, 0.2)


def pool_from(tmp_path, sources: dict[str, str | None], annotated=()):
    """A Pool whose images were picked from `sources` (image -> source; None: added by hand)."""
    lines = [f"{MANIFEST_MARKER} run 2026-11-25"]
    lines += [f"{name}\t{source}" for name, source in sources.items() if source is not None]
    for name in sources:
        make_image(tmp_path, name)
    (tmp_path / MANIFEST_FILENAME).write_text("\n".join(lines) + "\n")
    return Pool.create(tmp_path, ["cat"], {name: [CAT] for name in annotated}, reserve=None)


def many(folder_counts: dict[str, int]) -> dict[str, str]:
    """Image name -> source, `count` pictures from each folder."""
    sources, number = {}, 0
    for folder, count in folder_counts.items():
        for _ in range(count):
            sources[f"{number:04d}.jpg"] = f"{folder}/IMG_{number}.jpg"
            number += 1
    return sources


def test_a_picture_is_in_the_folder_of_its_source(tmp_path):
    pool = pool_from(tmp_path, {
        "0001.jpg": "/photos/a/IMG_1.jpg",
        "0002.jpg": "/photos/b/clip.mp4@12.400",
        "0003.jpg": "upload:IMG_2041.jpg",
        "0004.jpg": None,
    })

    assert source_folders(pool) == {
        "0001.jpg": "/photos/a", "0002.jpg": "/photos/b", "0003.jpg": BY_HAND, "0004.jpg": BY_HAND}


def test_a_pool_without_a_manifest_is_all_added_by_hand(tmp_path):
    make_image(tmp_path, "x.jpg")
    pool = Pool.create(tmp_path, ["cat"], {}, reserve=None)

    assert source_folders(pool) == {"x.jpg": BY_HAND}


def test_a_folder_covers_its_subfolders_but_not_its_siblings():
    assert covers("/a", "/a")
    assert covers("/a", "/a/b/c")
    assert not covers("/a", "/ab")
    assert covers("/", "/a")
    assert not covers("/a", BY_HAND)
    assert covers(BY_HAND, BY_HAND)
    assert normalize("/a/b/") == "/a/b"


def test_left_out_images_and_unknown_folders():
    folder_of = {"1.jpg": "/a/x", "2.jpg": "/ab", "3.jpg": BY_HAND}

    assert left_out_images(folder_of, ["/a"]) == {"1.jpg"}
    assert left_out_images(folder_of, [BY_HAND, "/ab"]) == {"2.jpg", "3.jpg"}
    with pytest.raises(JdasError, match="no picture of the Pool comes from /c"):
        left_out_images(folder_of, ["/c"])


def test_the_list_splits_the_biggest_folder_first(tmp_path):
    pool = pool_from(tmp_path, many({"/p/big/x": 5, "/p/big/y": 5, "/p/small/u": 1, "/p/small/v": 1}))

    entries = folder_list(pool, length=3)

    assert [(e.path, e.images) for e in entries] == [("/p/big/x", 5), ("/p/big/y", 5), ("/p/small", 2)]
    assert [e.name for e in entries] == ["p/big/x", "p/big/y", "p/small"]


def test_the_list_stays_short(tmp_path):
    pool = pool_from(tmp_path, many({f"/p/{i:02d}/{j}": 1 for i in range(10) for j in range(3)}))

    entries = folder_list(pool, length=15)

    assert 10 <= len(entries) <= 15
    assert sum(e.images for e in entries) == 30


def test_a_folder_holding_pictures_itself_keeps_its_own_entry(tmp_path):
    pool = pool_from(tmp_path, many({"/p": 2, "/p/sub": 3}), annotated=["0000.jpg"])

    entries = folder_list(pool)

    assert [(e.path, e.parent, e.images, e.annotated) for e in entries] == [
        ("/p", None, 2, 1), ("/p/sub", "/p", 3, 0)]
    assert entries[1].name == "sub"


def test_left_out_folders_are_always_listed(tmp_path):
    pool = pool_from(tmp_path, {**many({"/p/a/deep": 3, "/p/b": 3}), "x.jpg": None})

    entries = folder_list(pool, left_out=["/p/a/deep/", BY_HAND], length=1)

    assert [(e.path, e.parent, e.images, e.left_out) for e in entries] == [
        ("/p", None, 3, False), ("/p/a/deep", "/p", 3, True), (BY_HAND, None, 1, True)]
    assert next(e for e in entries if e.path == BY_HAND).name == "Added by hand"


def test_an_entry_under_a_left_out_folder_is_left_out(tmp_path):
    pool = pool_from(tmp_path, many({"/p/a/x": 3, "/p/a/y": 3, "/p/b": 1}))

    entries = folder_list(pool, left_out=["/p/a"])

    assert {e.path: e.left_out for e in entries} == {"/p/a/x": True, "/p/a/y": True, "/p/b": False}
