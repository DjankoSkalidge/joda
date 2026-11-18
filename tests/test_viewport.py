from jdas.dataset import Box
from jdas.viewport import Viewport

# A 200x100 image on a 400x400 canvas: scaled x2 to 400x200, centred
# vertically, so it occupies canvas y 100..300.
VIEW = Viewport.fit(image_size=(200, 100), canvas_size=(400, 400))


def test_image_is_scaled_to_fit_and_centred():
    assert VIEW.image_rect == (0, 100, 400, 200)


def test_large_image_is_scaled_down_to_fit():
    view = Viewport.fit(image_size=(4000, 3000), canvas_size=(800, 800))
    assert view.image_rect == (0, 100, 800, 600)


def test_canvas_points_map_to_normalised_image_coordinates():
    assert VIEW.to_normalized(0, 100) == (0.0, 0.0)
    assert VIEW.to_normalized(200, 200) == (0.5, 0.5)
    assert VIEW.to_normalized(400, 300) == (1.0, 1.0)


def test_points_outside_the_image_are_clamped_to_its_edge():
    assert VIEW.to_normalized(-50, 50) == (0.0, 0.0)
    assert VIEW.to_normalized(500, 350) == (1.0, 1.0)


def test_drag_gives_normalised_corners():
    assert VIEW.drag_to_corners((100, 150), (300, 250)) == (0.25, 0.25, 0.75, 0.75)


def test_tiny_drag_is_ignored_as_a_click():
    assert VIEW.drag_to_corners((100, 150), (102, 300)) is None  # 2 px wide
    assert VIEW.drag_to_corners((100, 150), (300, 153)) is None  # 3 px tall


def test_drag_outside_the_image_is_ignored_when_nothing_is_left_after_clamping():
    assert VIEW.drag_to_corners((10, 10), (300, 90)) is None  # entirely above the image


def test_box_is_placed_on_the_canvas():
    assert VIEW.box_on_canvas(Box("cat", 0.5, 0.5, 0.5, 0.5)) == (100, 150, 300, 250)
