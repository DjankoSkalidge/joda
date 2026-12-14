"""The ping_pong Example: paddles and balls on a ping pong table, seen from above (ADR 0049)."""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw

from joda.box import Box
from joda.examples import drawing
from joda.examples.base import Drawing

SIZE = (640, 480)
BACKGROUND_SHARE = 0.1  # pictures with no paddle or ball: Background images
PADDLE_COUNTS = [0, 1, 1, 1, 2, 2]  # how many paddles a picture holds, drawn uniformly from this
BALL_COUNTS = [0, 1, 1, 2, 2, 3, 4, 6]  # and how many balls

TABLE_TOPS = [(25, 70, 135), (30, 95, 70), (35, 55, 100)]  # blue, green, dark blue
RUBBERS = [(185, 30, 35), (30, 30, 32)]  # red, black
BALLS = [(245, 245, 240), (245, 140, 35)]  # white, orange


class PingPong:
    name = "ping_pong"
    labels = ["ball", "paddle"]
    description = "ping pong paddles and balls on a table, seen from above"

    def draw(self, rng: random.Random) -> Drawing:
        picture = _scene(rng)
        short = min(SIZE)
        boxes: list[Box] = []
        if rng.random() >= BACKGROUND_SHARE:
            taken: list[drawing.Rect] = []
            paddles, balls = rng.choice(PADDLE_COUNTS), rng.choice(BALL_COUNTS)
            if paddles == balls == 0:
                balls = 1
            for _ in range(paddles):  # paddles first, so balls are laid beside or a little over them
                rect = drawing.place(picture, _paddle(rng, rng.uniform(0.3, 0.55) * short), rng, taken)
                if rect is not None:
                    boxes.append(drawing.box("paddle", rect, SIZE))
            for _ in range(balls):
                rect = drawing.place(picture, _ball(rng, rng.uniform(0.045, 0.085) * short), rng, taken)
                if rect is not None:
                    boxes.append(drawing.box("ball", rect, SIZE))
        return Drawing(drawing.develop(picture, rng), boxes)


def _scene(rng: random.Random) -> Image.Image:
    """Mostly a ping pong table close up, its lines and net showing; sometimes an ordinary table."""
    if rng.random() < 0.2:
        return drawing.table(rng, SIZE)
    width, height = SIZE
    picture = drawing.table(rng, SIZE)  # the floor around the table, where it shows
    top = _table_top(rng, rng.uniform(1.1, 2.2) * width)
    x = rng.randint(width - top.width, 0) if top.width > width else (width - top.width) // 2
    y = rng.randint(min(0, height - top.height), max(0, height - top.height))
    picture.paste(top, (x, y), top)
    return picture


def _table_top(rng: random.Random, length: float) -> Image.Image:
    """A ping pong table from above: its white edges, the centre line, and the net across."""
    w = int(length)
    h = int(w * 0.556)  # 2.74 m by 1.525 m
    reach = int(h * 0.06)  # the net's posts stand out past the sides
    layer, draw = drawing.canvas((w, h + 2 * reach))
    s = drawing.SUPERSAMPLE
    W, H, R = w * s, h * s, reach * s
    surface = np.array(drawing.jitter(rng, rng.choice(TABLE_TOPS), 12), dtype=np.float32)
    nrng = np.random.default_rng(rng.getrandbits(32))
    grain = nrng.normal(0, 3, (H, W, 1)).astype(np.float32)
    pixels = np.clip(surface[None, None, :] + grain, 0, 255).astype(np.uint8)
    alpha = np.full((H, W, 1), 255, np.uint8)
    layer.paste(Image.fromarray(np.concatenate([pixels, alpha], axis=2), "RGBA"), (0, R))
    white = drawing.jitter(rng, (240, 240, 235), 8) + (255,)
    line = max(2, H // 75)
    draw.rectangle((0, R, W - 1, R + H - 1), outline=white, width=line)
    draw.line((0, R + H / 2, W, R + H / 2), fill=white, width=max(1, line // 2))
    net = drawing.jitter(rng, (35, 35, 40), 8) + (255,)
    draw.rectangle((W / 2 - line, 0, W / 2 + line, H + 2 * R), fill=net)
    draw.line((W / 2, 0, W / 2, H + 2 * R), fill=white, width=max(1, line // 2))  # the tape along its top
    for post_y in (0, H + R):
        draw.rectangle((W / 2 - 2 * line, post_y, W / 2 + 2 * line, post_y + R), fill=(55, 55, 60, 255))
    return drawing.finish(layer, rng.uniform(-12, 12))


def _paddle(rng: random.Random, length: float) -> Image.Image:
    """A paddle from above: a round or six-sided blade faced with red or black rubber, and a wooden handle."""
    L = max(30, int(length))
    blade = int(L * rng.uniform(0.6, 0.66))
    w = blade
    layer, draw = drawing.canvas((w, L))
    s = drawing.SUPERSAMPLE
    B, Lp = blade * s, L * s
    wood = drawing.jitter(rng, (200, 160, 110))
    rubber = drawing.jitter(rng, rng.choice(RUBBERS), 12)
    edge = max(2, B // 40)  # the blade's wood shows round the rubber
    handle_w = B * rng.uniform(0.2, 0.25)
    cx = B / 2
    draw.rounded_rectangle((cx - handle_w / 2, B * 0.8, cx + handle_w / 2, Lp - 1), radius=int(handle_w / 3),
                           fill=wood + (255,), outline=drawing.jitter(rng, (150, 110, 70)) + (255,),
                           width=max(1, B // 100))
    if rng.random() < 0.6:  # a grip of another wood, or a coloured band
        band = drawing.jitter(rng, rng.choice([(120, 75, 45), (40, 40, 45), (190, 40, 40)]))
        draw.rectangle((cx - handle_w / 2 + edge, Lp * 0.82, cx + handle_w / 2 - edge, Lp * 0.88), fill=band + (255,))
    if rng.random() < 0.5:
        _circle(draw, cx, B / 2, B / 2, wood, rubber, edge)
    else:
        _hexagon(draw, cx, B / 2, B / 2, wood, rubber, edge)
    for _ in range(rng.randint(0, 3)):  # a worn patch on the rubber
        r = B * rng.uniform(0.04, 0.1)
        a, dist = rng.uniform(0, 2 * math.pi), B * 0.25 * math.sqrt(rng.random())
        x, y = cx + dist * math.cos(a), B / 2 + dist * math.sin(a)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=drawing.jitter(rng, rubber, 15) + (255,))
    return drawing.finish(layer, rng.uniform(0, 360))


def _circle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float,
            wood: tuple[int, int, int], rubber: tuple[int, int, int], edge: int) -> None:
    draw.ellipse((cx - r, cy - r, cx + r - 1, cy + r - 1), fill=wood + (255,))
    draw.ellipse((cx - r + edge, cy - r + edge, cx + r - edge, cy + r - edge), fill=rubber + (255,))


def _hexagon(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float,
             wood: tuple[int, int, int], rubber: tuple[int, int, int], edge: int) -> None:
    def corners(radius: float) -> list[tuple[float, float]]:
        return [(cx + radius * math.cos(math.pi / 3 * k), cy + radius * math.sin(math.pi / 3 * k)) for k in range(6)]

    draw.polygon(corners(r - 1), fill=wood + (255,))
    draw.polygon(corners(r - 1.2 * edge), fill=rubber + (255,))


def _ball(rng: random.Random, diameter: float) -> Image.Image:
    """A white or orange ball, lit from one side, with a small shine and sometimes its printed logo."""
    d = max(8, int(diameter))
    layer, draw = drawing.canvas((d, d))
    D = d * drawing.SUPERSAMPLE
    colour = drawing.jitter(rng, rng.choice(BALLS), 8)
    shade = tuple(int(c * 0.72) for c in colour)
    draw.ellipse((0, 0, D - 1, D - 1), fill=shade + (255,))
    a = rng.uniform(0, 2 * math.pi)  # where the light comes from
    for k in range(8, 0, -1):  # lighter towards the lit side
        r = D / 2 * k / 8
        t = 1 - k / 8
        x, y = D / 2 + (D / 2 - r) * math.cos(a), D / 2 + (D / 2 - r) * math.sin(a)
        tone = tuple(int(sc + (c - sc) * (0.4 + 0.6 * t)) for c, sc in zip(colour, shade, strict=True))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=tone + (255,))
    r = D * 0.1
    x, y = D / 2 + D * 0.25 * math.cos(a), D / 2 + D * 0.25 * math.sin(a)
    draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 250, 255))
    if rng.random() < 0.3:  # the maker's stars
        for k in range(3):
            x = D * (0.38 + 0.12 * k)
            draw.ellipse((x - D * 0.03, D * 0.6, x + D * 0.03, D * 0.66), fill=(40, 40, 40, 255))
    return drawing.finish(layer, rng.uniform(0, 360))
