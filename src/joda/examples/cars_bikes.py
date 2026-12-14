"""The cars_bikes Example: cars and bikes in a street, seen from the side (ADR 0049).

Unlike the Examples seen from above, things here stand on the road: one farther up the picture is
farther away, so it is drawn smaller, and drawn first, so nearer ones pass in front of it.
"""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from joda.box import Box
from joda.examples import drawing
from joda.examples.base import Drawing

SIZE = (640, 480)
BACKGROUND_SHARE = 0.1  # pictures with no car or bike: Background images
OBJECT_COUNTS = [1, 1, 2, 2, 2, 3, 3, 4, 5]  # how many objects a picture holds, drawn uniformly from this
NEAREST_CAR = 0.55  # a car's length at the bottom of the picture, as a share of its width
FARTHEST = 0.3  # how much smaller things are at the far edge of the road than at the bottom

CAR_PAINTS = [
    (200, 30, 35), (30, 60, 140), (235, 235, 230), (25, 25, 28), (150, 155, 160), (90, 95, 100),
    (40, 110, 70), (230, 180, 40), (120, 30, 40), (180, 190, 200),
]
FRAME_PAINTS = [(200, 35, 40), (30, 90, 170), (30, 30, 32), (230, 230, 225), (60, 150, 80), (240, 140, 30)]
WALLS = [(170, 95, 75), (200, 185, 160), (150, 150, 145), (215, 205, 185), (120, 110, 105), (190, 150, 110)]


class CarsBikes:
    name = "cars_bikes"
    labels = ["bike", "car"]
    description = "cars and bikes in a street, seen from the side"

    def draw(self, rng: random.Random) -> Drawing:
        width, height = SIZE
        picture, kerb = _street(rng)
        boxes: list[Box] = []
        if rng.random() >= BACKGROUND_SHARE:
            standing = []  # (where it stands, its label, its layer)
            for _ in range(rng.choice(OBJECT_COUNTS)):
                ground = rng.uniform(kerb + 0.08 * (height - kerb), height - 2)
                scale = FARTHEST + (1 - FARTHEST) * (ground - kerb) / (height - kerb)
                car_length = NEAREST_CAR * width * scale * rng.uniform(0.9, 1.1)
                label = rng.choice(self.labels)
                layer = _car(rng, car_length) if label == "car" else _bike(rng, car_length * rng.uniform(0.36, 0.42))
                if rng.random() < 0.5:
                    layer = layer.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                standing.append((ground, label, layer))
            taken: list[drawing.Rect] = []
            for ground, label, layer in sorted(standing, key=lambda s: s[0]):  # far ones first
                rect = _stand(picture, layer, int(ground), rng, taken)
                if rect is not None:
                    boxes.append(drawing.box(label, rect, SIZE))
        return Drawing(drawing.develop(picture, rng), boxes)


def _stand(picture: Image.Image, layer: Image.Image, ground: int, rng: random.Random,
           taken: list[drawing.Rect], max_overlap: float = 0.25, tries: int = 30) -> drawing.Rect | None:
    """Paste `layer` with its bottom on the row `ground`, somewhere along it, as `drawing.place`
    does: covering no more than `max_overlap` of what is `taken`, nor covered more than that."""
    if layer.width > picture.width or layer.height > ground:
        return None
    inner = drawing.opaque_rect(layer)
    y = ground - layer.height
    for _ in range(tries):
        x = rng.randint(0, picture.width - layer.width)
        rect = (x + inner[0], y + inner[1], x + inner[2], y + inner[3])
        if all(drawing.covered(rect, other) <= max_overlap for other in taken):
            _ground_shadow(picture, rect, ground)
            picture.paste(layer, (x, y), layer)
            taken.append(rect)
            return rect
    return None


def _ground_shadow(picture: Image.Image, rect: drawing.Rect, ground: int) -> None:
    """A soft dark patch on the road under a thing standing on it."""
    left, _, right, _ = rect
    depth = max(2, (right - left) // 14)
    mask = Image.new("L", picture.size, 0)
    ImageDraw.Draw(mask).ellipse((left - depth, ground - depth, right + depth, ground + depth // 2), fill=110)
    picture.paste((0, 0, 0), (0, 0), mask.filter(ImageFilter.GaussianBlur(depth / 2)))


def _street(rng: random.Random) -> tuple[Image.Image, int]:
    """A street: sky, a row of buildings, a pavement, and the road. Returns the picture and the row
    where the road begins."""
    width, height = SIZE
    horizon = int(height * rng.uniform(0.3, 0.45))
    kerb = horizon + int(height * rng.uniform(0.05, 0.09))
    nrng = np.random.default_rng(rng.getrandbits(32))
    ys = np.arange(height, dtype=np.float32)[:, None, None]
    sky_top = np.array(drawing.jitter(rng, (110, 160, 215), 20), np.float32)
    sky_low = np.array(drawing.jitter(rng, (200, 220, 235), 15), np.float32)
    t = np.clip(ys / max(1, horizon), 0, 1)
    pixels = np.broadcast_to(sky_top * (1 - t) + sky_low * t, (height, width, 3)).copy()
    picture = Image.fromarray(pixels.astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(picture)
    x = rng.randint(-60, 0)
    while x < width:  # the buildings across the street
        w = rng.randint(70, 180)
        top = int(rng.uniform(0.02, 0.85) * horizon)
        wall = drawing.jitter(rng, rng.choice(WALLS))
        draw.rectangle((x, top, x + w, kerb), fill=wall)
        glass = drawing.jitter(rng, (70, 85, 100), 15)
        pane, gap = rng.randint(9, 16), rng.randint(8, 14)
        for wy in range(top + gap, horizon - pane, pane + gap):
            for wx in range(x + gap, x + w - pane, pane + gap):
                draw.rectangle((wx, wy, wx + pane, wy + int(pane * 1.3)), fill=drawing.jitter(rng, glass, 10))
        x += w
    draw.rectangle((0, horizon, width, kerb), fill=drawing.jitter(rng, (175, 170, 160), 10))  # the pavement
    draw.line((0, kerb, width, kerb), fill=drawing.jitter(rng, (215, 210, 200), 8), width=3)
    road = np.array(drawing.jitter(rng, (85, 85, 88), 12), np.float32)
    rows = height - kerb - 2
    shade = 1.0 + 0.12 * (np.arange(rows, dtype=np.float32) / rows - 0.5)[:, None, None]
    tarmac = road[None, None, :] * shade + nrng.normal(0, 5, (rows, width, 3))
    picture.paste(Image.fromarray(np.clip(tarmac, 0, 255).astype(np.uint8), "RGB"), (0, kerb + 2))
    lane = kerb + int((height - kerb) * rng.uniform(0.45, 0.6))
    dash, gap = rng.randint(50, 90), rng.randint(40, 70)
    paint = drawing.jitter(rng, (225, 225, 215), 10)
    for dx in range(rng.randint(-dash, 0), width, dash + gap):  # the dashed line down the middle
        draw.rectangle((dx, lane, dx + dash, lane + max(2, (height - kerb) // 60)), fill=paint)
    for _ in range(rng.randint(0, 3)):  # lamp posts and bollards on the pavement, which are no Label
        px = rng.randint(10, width - 10)
        foot = rng.randint(horizon + 3, kerb)
        tall = int(rng.uniform(0.1, 0.35) * height) if rng.random() < 0.6 else rng.randint(12, 25)
        draw.rectangle((px - 2, foot - tall, px + 2, foot), fill=drawing.jitter(rng, (50, 55, 55), 10))
    return picture, kerb


def _car(rng: random.Random, length: float) -> Image.Image:
    """A car from the side, facing right: a saloon, a hatchback or a van."""
    shape = rng.choice(["saloon", "saloon", "hatchback", "van"])
    tall = {"saloon": 0.36, "hatchback": 0.4, "van": 0.52}[shape] * rng.uniform(0.95, 1.05)
    w = max(40, int(length))
    h = max(16, int(w * tall))
    layer, draw = drawing.canvas((w, h))
    s = drawing.SUPERSAMPLE
    W, H = w * s, h * s
    paint = drawing.jitter(rng, rng.choice(CAR_PAINTS), 12)
    dark = tuple(int(c * 0.7) for c in paint)
    glass = drawing.jitter(rng, (60, 75, 90), 12)
    wheel_r = H * {"saloon": 0.2, "hatchback": 0.19, "van": 0.16}[shape]
    sill = H - wheel_r * 1.15  # the bottom of the body
    waist = H * {"saloon": 0.5, "hatchback": 0.5, "van": 0.42}[shape]  # where the windows begin
    if shape == "van":
        roof = [(W * 0.06, H * 0.02), (W * 0.72, H * 0.02), (W * 0.85, waist)]
    elif shape == "hatchback":
        roof = [(W * 0.04, waist * 0.95), (W * 0.1, H * 0.04), (W * 0.58, H * 0.04), (W * 0.78, waist)]
    else:
        roof = [(W * 0.18, waist), (W * 0.32, H * 0.03), (W * 0.6, H * 0.03), (W * 0.76, waist)]
    cabin = roof + [(roof[0][0], waist)]
    draw.polygon(cabin, fill=paint + (255,))
    inset = H * 0.06  # the windows sit inside the cabin's frame: each corner moved in towards its middle
    middle = sum(x for x, _ in cabin) / len(cabin)
    panes = [(x + math.copysign(inset * 1.5, middle - x), waist if y >= waist - 1 else y + inset) for x, y in cabin]
    draw.polygon(panes, fill=glass + (255,))
    tops = [x for x, y in cabin if y < waist - 1]
    pillars = 2 if shape == "van" else 1
    for k in range(1, pillars + 1):  # the pillars between the windows
        pillar = min(tops) + (max(tops) - min(tops)) * k / (pillars + 1)
        draw.line((pillar, min(y for _, y in cabin), pillar, waist), fill=paint + (255,), width=max(2, int(H * 0.05)))
    nose = H * {"saloon": 0.12, "hatchback": 0.14, "van": 0.1}[shape]
    draw.rounded_rectangle((0, waist - H * 0.04, W - 1, sill), radius=int(nose), fill=paint + (255,),
                           outline=dark + (255,), width=max(1, H // 60))
    draw.line((W * 0.05, (waist + sill) / 2, W * 0.95, (waist + sill) / 2), fill=dark + (255,),
              width=max(1, H // 70))  # a crease along its side
    door = (W * 0.27 + pillar) / 2 if shape != "van" else W * 0.5
    draw.line((door, waist, door, sill), fill=dark + (255,), width=max(1, H // 70))
    light = H * 0.07
    draw.rectangle((W - light * 1.3, waist + light * 0.5, W - 2, waist + light * 1.5), fill=(250, 240, 200, 255))
    draw.rectangle((1, waist + light * 0.5, light * 1.1, waist + light * 1.5), fill=(190, 25, 25, 255))
    for wx in (W * 0.2, W * 0.8):
        draw.ellipse((wx - wheel_r * 1.25, sill - wheel_r * 1.05, wx + wheel_r * 1.25, sill + wheel_r * 1.3),
                     fill=(20, 20, 22, 255))  # the wheel arch
        _wheel(draw, wx, H - wheel_r - 1, wheel_r, tyre=wheel_r * 0.35,
               hub=drawing.jitter(rng, rng.choice([(170, 172, 175), (60, 60, 65)]), 10))
    return drawing.finish(layer, 0)


def _wheel(draw: ImageDraw.ImageDraw, x: float, y: float, r: float, tyre: float, hub: tuple[int, int, int]) -> None:
    draw.ellipse((x - r, y - r, x + r, y + r), fill=(25, 25, 27, 255))
    draw.ellipse((x - r + tyre, y - r + tyre, x + r - tyre, y + r - tyre), fill=hub + (255,))
    draw.ellipse((x - r * 0.15, y - r * 0.15, x + r * 0.15, y + r * 0.15), fill=(40, 40, 42, 255))


def _bike(rng: random.Random, length: float) -> Image.Image:
    """A bicycle from the side, facing right: two spoked wheels, a diamond frame, saddle and bars."""
    w = max(30, int(length))
    h = max(18, int(w * rng.uniform(0.6, 0.66)))
    layer, draw = drawing.canvas((w, h))
    s = drawing.SUPERSAMPLE
    W, H = w * s, h * s
    r = W * 0.19  # the wheels' radius
    rear, front, axle = (r + 1, H - r - 1), (W - r - 2, H - r - 1), H - r - 1
    frame = drawing.jitter(rng, rng.choice(FRAME_PAINTS), 12) + (255,)
    tube = max(2, int(W * 0.025))
    crank = (W * 0.45, axle + r * 0.05)
    seat = (W * 0.38, H * 0.27)
    head = (W * 0.74, H * 0.24)
    tyre = max(2, int(r * 0.12))
    rim_colour = drawing.jitter(rng, (150, 150, 155), 10) + (255,)
    for cx, cy in (rear, front):
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(25, 25, 27, 255), width=tyre)
        for k in range(16):  # spokes
            a = math.pi * k / 8
            draw.line((cx, cy, cx + (r - tyre) * math.cos(a), cy + (r - tyre) * math.sin(a)), fill=rim_colour,
                      width=max(1, tyre // 4))
    draw.line([rear, crank, seat, rear], fill=frame, width=tube, joint="curve")  # chain and seat stays, seat tube
    draw.line([crank, head, seat], fill=frame, width=tube, joint="curve")  # down tube, top tube
    draw.line([head, front], fill=frame, width=tube)  # the fork
    stem = (head[0] - W * 0.02, H * 0.12)
    draw.line([head, stem, (stem[0] - W * 0.07, stem[1] + H * 0.03)], fill=(30, 30, 32, 255), width=tube)  # bars
    post = (seat[0] - W * 0.02, H * 0.13)
    draw.line([seat, post], fill=(150, 150, 155, 255), width=tube)
    draw.rounded_rectangle((post[0] - W * 0.08, post[1] - H * 0.04, post[0] + W * 0.05, post[1] + H * 0.015),
                           radius=int(H * 0.02), fill=(30, 30, 32, 255))  # the saddle
    draw.ellipse((crank[0] - r * 0.22, crank[1] - r * 0.22, crank[0] + r * 0.22, crank[1] + r * 0.22),
                 outline=(60, 60, 65, 255), width=tube)  # the chainring
    a = rng.uniform(0, 2 * math.pi)
    for side in (a, a + math.pi):  # the cranks and pedals
        px, py = crank[0] + r * 0.4 * math.cos(side), crank[1] + r * 0.4 * math.sin(side)
        draw.line([crank, (px, py)], fill=(60, 60, 65, 255), width=tube)
        draw.rectangle((px - r * 0.12, py - tube, px + r * 0.12, py + tube), fill=(30, 30, 32, 255))
    return drawing.finish(layer, 0)
