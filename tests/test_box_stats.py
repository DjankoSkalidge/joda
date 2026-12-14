"""Box statistics: one Label's Boxes in the image's own pixels, and the outliers among them."""

import pytest
from conftest import make_image

from joda.box import Box
from joda.box_stats import ImageSizes, SizedBox, find_outliers, label_box_stats, size_spreads, stats_of
from joda.pool import Pool


def sized(image, w, h, cx=0.5, cy=0.5, image_w=100, image_h=100, index=0):
    return SizedBox(image, index, Box("cat", cx, cy, w / image_w, h / image_h), image_w, image_h)


def test_sizes_are_in_the_images_own_pixels(tmp_path):
    make_image(tmp_path, "wide.jpg", size=(200, 100))
    make_image(tmp_path, "small.jpg", size=(40, 30))
    pool = Pool.create(tmp_path, ["cat", "dog"], {
        "wide.jpg": [Box("cat", 0.5, 0.5, 0.5, 0.5), Box("dog", 0.5, 0.5, 0.1, 0.1)],
        "small.jpg": [Box("cat", 0.25, 0.75, 0.5, 0.5)],
    })

    stats = label_box_stats(pool, "cat", ImageSizes())

    assert stats.boxes == 2
    assert sorted((b.w, b.h) for b in stats.points) == [(20, 15), (100, 50)]
    assert stats.centres[8][8] == 1 and stats.centres[12][4] == 1
    assert sum(map(sum, stats.centres)) == 2


def test_discarded_and_unreadable_images_are_left_out(tmp_path):
    make_image(tmp_path, "a.jpg")
    make_image(tmp_path, "b.jpg")
    box = Box("cat", .5, .5, .2, .2)
    pool = Pool.create(tmp_path, ["cat"], {"a.jpg": [box], "b.jpg": [box]})
    pool.discard("b.jpg")
    (tmp_path / "a.jpg").write_bytes(b"not an image")

    stats = label_box_stats(Pool.open(tmp_path), "cat", ImageSizes())

    assert stats.boxes == 0
    assert stats.images_unread == 1


def test_image_sizes_are_read_again_only_when_the_file_changes(tmp_path):
    path = make_image(tmp_path, "a.jpg", size=(40, 30))
    sizes = ImageSizes()
    assert sizes.of([path]) == {path: (40, 30)}

    make_image(tmp_path, "a.jpg", size=(80, 60))

    assert sizes.of([path]) == {path: (80, 60)}


def test_a_box_far_from_the_usual_size_is_an_outlier_and_its_image_to_redo():
    usual = [sized(f"{i}.jpg", 20 + i % 3, 20) for i in range(20)]
    huge = sized("huge.jpg", 95, 90)

    stats = stats_of("cat", usual + [huge])

    assert [(o.box.image, o.why.split(" ")[0]) for o in stats.outliers] == [("huge.jpg", "large")]
    assert stats.images_to_redo == ["huge.jpg"]


def test_a_tiny_box_and_a_box_drawn_twice_are_outliers():
    boxes = [sized("a.jpg", 20, 20, index=0), sized("a.jpg", 20, 20, index=1), sized("b.jpg", 2, 20)]

    whys = [o.why for o in find_outliers(boxes)]

    assert whys[0].startswith("under 3 px")
    assert whys[1] == "near-duplicate of Box 0 (IoU 1.00)"


def test_size_spreads_cover_every_label_and_say_none_for_one_without_boxes(tmp_path):
    make_image(tmp_path, "a.jpg", size=(100, 100))
    pool = Pool.create(tmp_path, ["cat", "dog"], {"a.jpg": [Box("cat", .5, .5, .2, .2), Box("cat", .5, .5, .4, .4)]})

    spreads = size_spreads(pool, ImageSizes())

    assert spreads["dog"] == (0, None)
    count, (p5, p25, median, p75, p95) = spreads["cat"]
    assert count == 2 and (p5, median, p95) == (pytest.approx(21), pytest.approx(30), pytest.approx(39))
