"""Tiled Predictions: running a model on overlapping tiles of an image at full resolution (ADR 0029).

A model sees an image letterboxed to its input size, so in a large photo a small
object shrinks to a few pixels and is missed. Cut into tiles of the model's input
size, the image is seen at full resolution, one tile at a time. The Predictions
from the tiles add to those from the whole image:

- a tile's Prediction that touches one of the tile's inner edges is dropped: the
  object is cut there, and the overlap lets the neighbouring tile see all of it;
- a tile's Prediction lying mostly inside a Prediction of the same Label from the
  whole image is that one again, or a part of it, and is dropped: the whole image's
  Prediction is kept, its confidence is the one the run's threshold was measured on;
- of two tile Predictions of one Label lying mostly inside one another, from the
  overlap of two tiles, the more confident is kept.

"Mostly inside" is intersection over the smaller box (IoS), not IoU: a part of an
object has a low IoU with the whole, but an IoS near 1.

Tiles run through a Detector's public `predict`, and are its `input_size`, so
`detector.py` stays the copy of the other tool's that it is (ADR 0006).
"""

from __future__ import annotations

from collections.abc import Callable

from PIL import Image

from jdas.detector import Prediction
from jdas.pool import Box

DEFAULT_OVERLAP = 0.2  # of a tile's width and height shared with the next tile
MIN_OVERLAP = 0.05
MAX_OVERLAP = 0.75
MATCH_IOS = 0.5  # intersection over the smaller box from which two Predictions are one object
EDGE_PIXELS = 2  # a Prediction this close to an inner tile edge is cut by it
_PRECISION = 6  # decimals of normalised coordinates, as for drawn Boxes


def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Where the tiles along one side start: `tile` apart less the overlap, the last flush with the end."""
    if length <= tile:
        return [0]
    stride = max(1, round(tile * (1 - overlap)))
    starts = list(range(0, length - tile, stride))
    return [*starts, length - tile]


def tiles(width: int, height: int, tile: tuple[int, int], overlap: float) -> list[tuple[int, int, int, int]]:
    """The tiles of a width x height image as (left, top, right, bottom) pixels, row by row.

    Empty when the whole image fits in one tile: the model then sees it at full resolution already.
    """
    tile_width, tile_height = tile
    if width <= tile_width and height <= tile_height:
        return []
    return [
        (left, top, min(left + tile_width, width), min(top + tile_height, height))
        for top in tile_starts(height, tile_height, overlap)
        for left in tile_starts(width, tile_width, overlap)
    ]


def _cut_by_an_inner_edge(box: Box, area: tuple[int, int, int, int], width: int, height: int) -> bool:
    """Whether a Box, normalised to the tile `area`, touches an edge of the tile inside the image."""
    left, top, right, bottom = area
    tile_width, tile_height = right - left, bottom - top
    x0, x1 = (box.cx - box.w / 2) * tile_width, (box.cx + box.w / 2) * tile_width
    y0, y1 = (box.cy - box.h / 2) * tile_height, (box.cy + box.h / 2) * tile_height
    return (
        (left > 0 and x0 <= EDGE_PIXELS)
        or (top > 0 and y0 <= EDGE_PIXELS)
        or (right < width and x1 >= tile_width - EDGE_PIXELS)
        or (bottom < height and y1 >= tile_height - EDGE_PIXELS)
    )


def _to_image(box: Box, area: tuple[int, int, int, int], width: int, height: int) -> Box:
    """A Box normalised to the tile `area` -> the same Box normalised to the whole image."""
    left, top, right, bottom = area
    tile_width, tile_height = right - left, bottom - top
    return Box(
        box.label,
        round((left + box.cx * tile_width) / width, _PRECISION),
        round((top + box.cy * tile_height) / height, _PRECISION),
        round(box.w * tile_width / width, _PRECISION),
        round(box.h * tile_height / height, _PRECISION),
    )


def predict_tiles(
    predict: Callable[[Image.Image], list[Prediction]],
    image: Image.Image,
    tile: tuple[int, int],
    overlap: float = DEFAULT_OVERLAP,
) -> list[Prediction]:
    """Every tile's Predictions, normalised to the whole image, but those cut by an inner tile edge.

    Not yet merged with each other or with the whole image's: that depends on the
    Confidence threshold, see `merge`. Empty when the image fits in one tile.
    """
    width, height = image.size
    found = []
    for area in tiles(width, height, tile, overlap):
        for prediction in predict(image.crop(area)):
            if not _cut_by_an_inner_edge(prediction.box, area, width, height):
                found.append(Prediction(_to_image(prediction.box, area, width, height), prediction.confidence))
    return found


def ios(a: Box, b: Box) -> float:
    """Intersection over the smaller of two Boxes: 1 when one lies inside the other."""
    w = min(a.cx + a.w / 2, b.cx + b.w / 2) - max(a.cx - a.w / 2, b.cx - b.w / 2)
    h = min(a.cy + a.h / 2, b.cy + b.h / 2) - max(a.cy - a.h / 2, b.cy - b.h / 2)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(min(a.w * a.h, b.w * b.h), 1e-12)


def merge(whole: list[Prediction], from_tiles: list[Prediction]) -> list[Prediction]:
    """The tile Predictions that add to the whole image's, most confident first.

    Meant for the Predictions at one Confidence threshold: a Prediction below it
    should not take away one above it.
    """
    kept: list[Prediction] = []
    for prediction in sorted(from_tiles, key=lambda p: p.confidence, reverse=True):
        box = prediction.box
        if not any(
            other.box.label == box.label and ios(other.box, box) >= MATCH_IOS for other in (*whole, *kept)
        ):
            kept.append(prediction)
    return kept
