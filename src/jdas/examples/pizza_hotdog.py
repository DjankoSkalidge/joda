"""The pizza_hotdog Example: pizzas and hotdogs on a table, seen from above (ADR 0049)."""

from __future__ import annotations

import math
import random

from PIL import Image, ImageEnhance, ImageFilter

from jdas.box import Box
from jdas.examples import drawing
from jdas.examples.base import Drawing

SIZE = (640, 480)
BACKGROUND_SHARE = 0.1  # pictures with no pizza or hotdog: Background images
OBJECT_COUNTS = [1, 1, 1, 2, 2, 2, 3, 3, 4]  # how many objects a picture holds, drawn uniformly from this


class PizzaHotdog:
    name = "pizza_hotdog"
    labels = ["hotdog", "pizza"]
    description = "pizzas and hotdogs on a table, seen from above"

    def draw(self, rng: random.Random) -> Drawing:
        picture = drawing.table(rng, SIZE)
        short = min(SIZE)
        clutter: list[drawing.Rect] = []
        for _ in range(rng.choice([0, 0, 1, 1, 2])):  # things that are no Label, under the food
            layer = _plate(rng, rng.uniform(0.25, 0.5) * short) if rng.random() < 0.6 else _napkin(rng, short)
            drawing.place(picture, layer, rng, clutter, max_overlap=0.2, shadow=True)
        boxes: list[Box] = []
        if rng.random() >= BACKGROUND_SHARE:
            taken: list[drawing.Rect] = []
            for _ in range(rng.choice(OBJECT_COUNTS)):
                label = rng.choice(self.labels)
                if label == "pizza":
                    layer = _pizza(rng, rng.uniform(0.18, 0.5) * short)
                else:
                    layer = _hotdog(rng, rng.uniform(0.25, 0.6) * short)
                rect = drawing.place(picture, layer, rng, taken)
                if rect is not None:
                    boxes.append(drawing.box(label, rect, SIZE))
        picture = ImageEnhance.Brightness(picture).enhance(rng.uniform(0.85, 1.15))
        picture = ImageEnhance.Color(picture).enhance(rng.uniform(0.8, 1.2))
        if rng.random() < 0.2:
            picture = picture.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.2)))
        return Drawing(picture, boxes)


def _pizza(rng: random.Random, diameter: float) -> Image.Image:
    d = max(16, int(diameter))
    layer, draw = drawing.canvas((d, d))
    s = drawing.SUPERSAMPLE
    D = d * s
    crust = drawing.jitter(rng, (205, 150, 80))
    draw.ellipse((0, 0, D - 1, D - 1), fill=crust + (255,), outline=drawing.jitter(rng, (160, 105, 50)) + (255,),
                 width=max(1, D // 60))
    rim = int(D * rng.uniform(0.07, 0.12))
    sauce = drawing.jitter(rng, (190, 50, 35))
    draw.ellipse((rim, rim, D - rim, D - rim), fill=sauce + (255,))
    cheese = drawing.jitter(rng, (245, 215, 120))
    centre, radius = D / 2, D / 2 - rim
    for _ in range(rng.randint(14, 24)):  # melted cheese: blobs leaving some sauce showing
        r = radius * rng.uniform(0.15, 0.4)
        a, dist = rng.uniform(0, 2 * math.pi), radius * math.sqrt(rng.random()) * 0.8
        x, y = centre + dist * math.cos(a), centre + dist * math.sin(a)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=drawing.jitter(rng, cheese, 10) + (255,))
    for _ in range(rng.randint(0, 10)):  # pepperoni
        r = radius * rng.uniform(0.09, 0.14)
        a, dist = rng.uniform(0, 2 * math.pi), (radius - r) * math.sqrt(rng.random())
        x, y = centre + dist * math.cos(a), centre + dist * math.sin(a)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=drawing.jitter(rng, (160, 40, 35)) + (255,))
    if rng.random() < 0.4:  # olives
        for _ in range(rng.randint(3, 8)):
            r = radius * 0.05
            a, dist = rng.uniform(0, 2 * math.pi), (radius - r) * math.sqrt(rng.random())
            x, y = centre + dist * math.cos(a), centre + dist * math.sin(a)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(40, 35, 30, 255))
            draw.ellipse((x - r / 2, y - r / 2, x + r / 2, y + r / 2), fill=sauce + (255,))
    slices = rng.choice([6, 8, 8])
    for k in range(slices):  # cuts from the centre to the crust
        a = 2 * math.pi * k / slices
        draw.line((centre, centre, centre + D / 2 * math.cos(a), centre + D / 2 * math.sin(a)),
                  fill=drawing.jitter(rng, (150, 100, 55)) + (255,), width=max(1, D // 120))
    if rng.random() < 0.3:  # a slice already eaten
        start = 360 * rng.randrange(slices) / slices
        draw.pieslice((-2, -2, D + 1, D + 1), start, start + 360 / slices, fill=(0, 0, 0, 0))
    return drawing.finish(layer, rng.uniform(0, 360))


def _hotdog(rng: random.Random, length: float) -> Image.Image:
    w = max(24, int(length))
    h = max(10, int(w * rng.uniform(0.3, 0.38)))
    layer, draw = drawing.canvas((w, h))
    s = drawing.SUPERSAMPLE
    W, H = w * s, h * s
    bun_inset = int(W * rng.uniform(0.04, 0.1))  # the sausage sticks out of the bun this much
    bun = drawing.jitter(rng, (215, 160, 90))
    edge = drawing.jitter(rng, (170, 110, 55))
    draw.rounded_rectangle((bun_inset, 0, W - bun_inset - 1, H - 1), radius=H // 2, fill=bun + (255,),
                           outline=edge + (255,), width=max(1, H // 25))
    draw.rounded_rectangle((bun_inset + H * 0.1, H * 0.08, W - bun_inset - H * 0.1, H * 0.3), radius=H // 8,
                           fill=drawing.jitter(rng, (235, 190, 120), 10) + (255,))  # light on the top half
    sausage = drawing.jitter(rng, (165, 70, 45))
    top, bottom = H * 0.33, H * 0.67
    draw.rounded_rectangle((0, top, W - 1, bottom), radius=int((bottom - top) / 2), fill=sausage + (255,),
                           outline=drawing.jitter(rng, (120, 45, 30)) + (255,), width=max(1, H // 40))
    draw.line((H * 0.3, top + (bottom - top) * 0.3, W - H * 0.3, top + (bottom - top) * 0.3),
              fill=drawing.jitter(rng, (200, 110, 80)) + (255,), width=max(1, H // 30))  # its shine
    if rng.random() < 0.85:  # mustard, or ketchup
        sauce = (230, 190, 30) if rng.random() < 0.7 else (200, 30, 25)
        waves, points = rng.randint(4, 9), []
        for k in range(waves * 6 + 1):
            t = k / (waves * 6)
            x = bun_inset + H * 0.3 + t * (W - 2 * bun_inset - H * 0.6)
            points.append((x, H / 2 + (bottom - top) * 0.32 * math.sin(t * waves * 2 * math.pi)))
        draw.line(points, fill=drawing.jitter(rng, sauce, 10) + (255,), width=max(2, H // 14), joint="curve")
    return drawing.finish(layer, rng.uniform(0, 360))


def _plate(rng: random.Random, diameter: float) -> Image.Image:
    d = max(16, int(diameter))
    layer, draw = drawing.canvas((d, d))
    D = d * drawing.SUPERSAMPLE
    white = drawing.jitter(rng, (238, 236, 230), 10)
    draw.ellipse((0, 0, D - 1, D - 1), fill=white + (255,), outline=drawing.jitter(rng, (200, 198, 190)) + (255,),
                 width=max(1, D // 80))
    inner = D * 0.14
    draw.ellipse((inner, inner, D - inner, D - inner), outline=drawing.jitter(rng, (215, 212, 205), 6) + (255,),
                 width=max(1, D // 100))
    return drawing.finish(layer, 0)


def _napkin(rng: random.Random, short: int) -> Image.Image:
    w, h = int(short * rng.uniform(0.2, 0.4)), int(short * rng.uniform(0.2, 0.4))
    layer, draw = drawing.canvas((w, h))
    W, H = w * drawing.SUPERSAMPLE, h * drawing.SUPERSAMPLE
    colour = drawing.jitter(rng, rng.choice([(240, 240, 235), (60, 110, 170), (210, 70, 60), (90, 150, 90)]))
    draw.rectangle((0, 0, W - 1, H - 1), fill=colour + (255,))
    draw.line((0, H / 2, W, H / 2), fill=drawing.jitter(rng, colour, 6) + (255,), width=max(1, H // 60))  # its fold
    return drawing.finish(layer, rng.uniform(0, 360))
