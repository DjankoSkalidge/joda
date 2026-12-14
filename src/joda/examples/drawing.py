"""Helpers any Example draws with: a table to lay things on, and placing objects with their exact Box.

An object is drawn on a layer of its own (RGBA, transparent around it), turned, and pasted onto
the picture. Its Box is read from the layer's opaque pixels where it lands, so it is exact
whatever the object's shape or angle.
"""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from joda.box import Box

Rect = tuple[int, int, int, int]  # left, top, right, bottom, in pixels; right and bottom exclusive

SUPERSAMPLE = 2  # objects are drawn this many times larger and shrunk, for smooth edges
OPAQUE = 128  # a layer's pixel at least this opaque is part of the object, for its Box

TABLES = [  # base colours: wood, a pale tablecloth, slate, a red cloth, a light counter
    (150, 105, 70), (225, 220, 205), (90, 95, 100), (170, 60, 55), (200, 190, 170), (120, 85, 60),
]


def jitter(rng: random.Random, colour: tuple[int, int, int], amount: int = 18) -> tuple[int, int, int]:
    """`colour` with each channel moved by up to `amount`."""
    return tuple(max(0, min(255, c + rng.randint(-amount, amount))) for c in colour)  # type: ignore[return-value]


def table(rng: random.Random, size: tuple[int, int]) -> Image.Image:
    """A surface to lay objects on: a jittered colour, a soft light from one side, some grain,
    and sometimes a checked cloth or wood stripes."""
    width, height = size
    base = np.array(jitter(rng, rng.choice(TABLES), 25), dtype=np.float32)
    nrng = np.random.default_rng(rng.getrandbits(32))
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    light = (np.cos(angle) * xs / width + np.sin(angle) * ys / height)
    light = 1.0 + rng.uniform(0.08, 0.25) * (light - light.mean())
    pixels = base[None, None, :] * light[..., None]
    pattern = rng.random()
    if pattern < 0.25:  # a checked cloth
        cell = rng.randint(24, 60)
        checks = ((xs // cell + ys // cell) % 2)[..., None]
        pixels = pixels * (1 - 0.25 * checks)
    elif pattern < 0.5:  # wood: stripes along one axis, wavering
        along = xs if rng.random() < 0.5 else ys
        across = ys if along is xs else xs
        grain = np.sin(across / rng.uniform(5, 14) + 2.5 * np.sin(along / rng.uniform(40, 120)))
        pixels = pixels * (1 + 0.07 * grain[..., None])
    pixels += nrng.normal(0, rng.uniform(2, 7), pixels.shape)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), "RGB")


def canvas(size: tuple[int, int]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """A transparent layer of `size`, drawn SUPERSAMPLE times larger; finish it with `finish`."""
    layer = Image.new("RGBA", (size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE), (0, 0, 0, 0))
    return layer, ImageDraw.Draw(layer)


def finish(layer: Image.Image, angle: float) -> Image.Image:
    """A layer from `canvas` shrunk to its size, turned by `angle` degrees, and cut to its object."""
    small = layer.resize((layer.width // SUPERSAMPLE, layer.height // SUPERSAMPLE), Image.Resampling.LANCZOS)
    turned = small.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    return turned.crop(turned.getchannel("A").getbbox())


def opaque_rect(layer: Image.Image) -> Rect:
    """Where `layer`'s object is: the Rect of its pixels at least OPAQUE, as its Box is read."""
    rect = layer.getchannel("A").point(lambda a: 255 if a >= OPAQUE else 0).getbbox()
    return rect if rect else (0, 0, 0, 0)


def covered(a: Rect, b: Rect) -> float:
    """How much of the smaller of `a` and `b` the other covers (IoS, as tiles are merged, ADR 0029)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if smaller else 1.0


def place(picture: Image.Image, layer: Image.Image, rng: random.Random, taken: list[Rect],
          max_overlap: float = 0.25, shadow: bool = True, tries: int = 30) -> Rect | None:
    """Paste `layer` whole somewhere on `picture`, covering no more than `max_overlap` of any
    Rect in `taken`, nor covered more than that by one (`covered`).

    Returns where its opaque pixels landed, also added to `taken`; None when no place was
    found in `tries`, and the picture is then unchanged.
    """
    if layer.width > picture.width or layer.height > picture.height:
        return None
    inner = opaque_rect(layer)
    for _ in range(tries):
        x = rng.randint(0, picture.width - layer.width)
        y = rng.randint(0, picture.height - layer.height)
        rect = (x + inner[0], y + inner[1], x + inner[2], y + inner[3])
        if all(covered(rect, other) <= max_overlap for other in taken):
            if shadow:
                _shadow(picture, layer, x, y, rng)
            picture.paste(layer, (x, y), layer)
            taken.append(rect)
            return rect
    return None


def _shadow(picture: Image.Image, layer: Image.Image, x: int, y: int, rng: random.Random) -> None:
    """A soft dark copy of the layer's outline, a little below and to one side."""
    reach = max(2, min(layer.size) // 25)
    alpha = layer.getchannel("A").point(lambda a: a * 0.45)
    blurred = Image.new("L", (layer.width + 4 * reach, layer.height + 4 * reach), 0)
    blurred.paste(alpha, (2 * reach, 2 * reach))
    blurred = blurred.filter(ImageFilter.GaussianBlur(reach))
    dx, dy = rng.randint(-reach, reach), rng.randint(reach // 2, reach * 2)
    picture.paste((0, 0, 0), (x - 2 * reach + dx, y - 2 * reach + dy), blurred)


def box(label: str, rect: Rect, size: tuple[int, int]) -> Box:
    """The Box of `rect` (pixels) on a picture of `size`, normalised as Boxes are."""
    width, height = size
    left, top, right, bottom = rect
    return Box(label, round((left + right) / 2 / width, 6), round((top + bottom) / 2 / height, 6),
               round((right - left) / width, 6), round((bottom - top) / height, 6))


def develop(picture: Image.Image, rng: random.Random) -> Image.Image:
    """`picture` as a camera might take it: a little brighter or darker, more or less colourful,
    and sometimes a little out of focus."""
    picture = ImageEnhance.Brightness(picture).enhance(rng.uniform(0.85, 1.15))
    picture = ImageEnhance.Color(picture).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.2:
        picture = picture.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.2)))
    return picture
