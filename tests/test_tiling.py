import pytest
from PIL import Image

from jdas.detector import Prediction
from jdas.pool import Box
from jdas.tiling import ios, merge, predict_tiles, tile_starts, tiles


def at(cx, cy, w, h, confidence=0.9, label="cat"):
    return Prediction(Box(label, cx, cy, w, h), confidence)


# --- where the tiles go ------------------------------------------------------------


@pytest.mark.parametrize("length, tile, overlap, starts", [
    (640, 640, 0.2, [0]),  # fits: one tile
    (500, 640, 0.2, [0]),  # smaller than a tile: one, as long as the side
    (1000, 640, 0.2, [0, 360]),  # the last is flush with the end, overlapping more
    (1792, 640, 0.2, [0, 512, 1024, 1152]),
    (1664, 640, 0.2, [0, 512, 1024]),  # ends exactly on a stride
])
def test_tiles_start_a_stride_apart_and_the_last_ends_flush(length, tile, overlap, starts):
    assert tile_starts(length, tile, overlap) == starts


def test_an_image_that_fits_in_one_tile_has_no_tiles():
    assert tiles(640, 480, (640, 640), 0.2) == []


def test_tiles_cover_the_image_row_by_row():
    assert tiles(1000, 500, (640, 640), 0.2) == [(0, 0, 640, 500), (360, 0, 1000, 500)]


def test_every_pixel_is_in_some_tile():
    width, height = 4000, 3000
    areas = tiles(width, height, (640, 640), 0.2)
    assert len(areas) == 8 * 6
    assert max(right for _, _, right, _ in areas) == width
    assert max(bottom for _, _, _, bottom in areas) == height
    assert all(right - left == 640 and bottom - top == 640 for left, top, right, bottom in areas)


# --- running the model on them ---------------------------------------------------------


class ModelOnTiles:
    """Gives the listed Predictions to each tile in turn, and records the tiles' sizes."""

    def __init__(self, predictions):
        self.predictions = predictions
        self.sizes = []

    def __call__(self, image):
        self.sizes.append(image.size)
        return list(self.predictions.pop(0)) if self.predictions else []


def test_tile_predictions_are_moved_into_the_whole_image():
    image = Image.new("RGB", (1000, 500))
    # tiles: (0, 0, 640, 500) and (360, 0, 1000, 500)
    model = ModelOnTiles([[at(0.5, 0.5, 0.1, 0.1)], [at(0.25, 0.25, 0.05, 0.1)]])

    found = predict_tiles(model, image, (640, 640), 0.2)

    assert model.sizes == [(640, 500), (640, 500)]
    assert [p.box for p in found] == [
        Box("cat", 0.32, 0.5, 0.064, 0.1),  # (0 + 0.5 * 640) / 1000
        Box("cat", 0.52, 0.25, 0.032, 0.1),  # (360 + 0.25 * 640) / 1000
    ]


def test_a_prediction_cut_by_an_inner_tile_edge_is_dropped_but_not_one_on_the_images_edge():
    image = Image.new("RGB", (1000, 500))
    on_right_inner_edge = at(0.95, 0.5, 0.1, 0.2)  # reaches 640 px: the first tile's inner edge
    on_left_image_edge = at(0.05, 0.5, 0.1, 0.2)  # reaches 0 px: the image's edge
    model = ModelOnTiles([[on_right_inner_edge, on_left_image_edge], []])

    found = predict_tiles(model, image, (640, 640), 0.2)

    assert [p.box.cx for p in found] == [pytest.approx(0.032)]


def test_an_image_that_fits_runs_no_tiles():
    model = ModelOnTiles([[at(0.5, 0.5, 0.1, 0.1)]])
    assert predict_tiles(model, Image.new("RGB", (640, 480)), (640, 640)) == []
    assert model.sizes == []


# --- merging -----------------------------------------------------------------------------


def test_ios_is_one_for_a_box_inside_another_and_zero_apart():
    whole = Box("cat", 0.5, 0.5, 0.4, 0.4)
    assert ios(whole, Box("cat", 0.5, 0.5, 0.1, 0.1)) == pytest.approx(1)
    assert ios(whole, Box("cat", 0.9, 0.9, 0.1, 0.1)) == 0


def test_a_tile_prediction_of_an_object_the_whole_image_found_is_dropped_even_when_more_confident():
    whole = [at(0.5, 0.5, 0.4, 0.4, confidence=0.4)]
    part = at(0.4, 0.4, 0.1, 0.1, confidence=0.9)  # inside it: a part of the same cat
    assert merge(whole, [part]) == []


def test_a_tile_prediction_of_another_label_or_elsewhere_is_added():
    whole = [at(0.5, 0.5, 0.4, 0.4)]
    dog_inside = at(0.5, 0.5, 0.1, 0.1, label="dog")
    cat_elsewhere = at(0.9, 0.9, 0.05, 0.05)
    assert merge(whole, [dog_inside, cat_elsewhere]) == [dog_inside, cat_elsewhere]


def test_of_two_tiles_seeing_one_object_the_more_confident_is_kept():
    from_left_tile = at(0.5, 0.5, 0.1, 0.1, confidence=0.6)
    from_right_tile = at(0.505, 0.5, 0.1, 0.1, confidence=0.8)
    assert merge([], [from_left_tile, from_right_tile]) == [from_right_tile]
