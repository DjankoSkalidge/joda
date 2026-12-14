"""Box statistics: how one Label's Boxes spread in size, shape and place, in the image's own pixels.

A Box drawn 100 × 100 pixels on its image counts as 100 × 100, whatever the image's size. The image sizes
are not in the Pool: they come from the image files' headers (no pixels decoded), and `ImageSizes` keeps
them by path and modification time, so a second look reads only the images that changed.
"""

from __future__ import annotations

import math
import os
import statistics
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from joda.box import Box, iou
from joda.pool import Pool

ORIENTATION_TAG = 0x0112
DUPLICATE_IOU = 0.9  # two Boxes of one Label overlapping more than this: probably drawn twice
OUTLIER_Z = 3.5  # robust z-score of log size or log aspect from which a Box is an outlier
TINY = 3  # pixels: a Box narrower or lower than this is an outlier whatever the rest
MAX_POINTS = 4000  # in the width × height chart; more are sampled evenly
CENTRE_CELLS = 16  # the centres chart is CENTRE_CELLS × CENTRE_CELLS
HEADER_READERS = 8
Quantiles = tuple[float, float, float, float, float]  # p5, p25, median, p75, p95


@dataclass(frozen=True)
class SizedBox:
    """A Box with the size of the image it is on."""

    image: str
    index: int  # its place in the image's annotation
    box: Box
    image_w: int
    image_h: int

    @property
    def w(self) -> float:
        return self.box.w * self.image_w

    @property
    def h(self) -> float:
        return self.box.h * self.image_h

    @property
    def size(self) -> float:
        """√(w·h) in pixels: one number for how big the Box is."""
        return math.sqrt(max(self.w, 1e-6) * max(self.h, 1e-6))

    @property
    def aspect(self) -> float:
        return max(self.w, 1e-6) / max(self.h, 1e-6)


@dataclass(frozen=True)
class Outlier:
    """A Box far from the Label's usual size or shape, or drawn twice."""

    box: SizedBox
    why: str
    score: float  # larger is more extreme


@dataclass
class LabelBoxStats:
    label: str
    boxes: int
    images_unread: int  # annotated images whose size could not be read: their Boxes are left out
    size_quantiles: Quantiles  # p5, p25, median, p75, p95 of √(w·h), px
    median_aspect: float
    points: list[SizedBox]  # for the width × height chart, every Box up to MAX_POINTS
    every: int  # 1, or n when every nth Box is in `points`
    centres: list[list[int]]  # Box centres per cell of the image squashed square, rows top to bottom
    outliers: list[Outlier]  # most extreme first
    duplicates: int  # of the outliers, how many are a near-duplicate of another Box
    images_to_redo: list[str] = field(default_factory=list)  # every image with an outlier, sorted


class ImageSizes:
    """Image sizes from their headers, kept by path and modification time; safe to share between threads."""

    def __init__(self, readers: int = HEADER_READERS):
        self._lock = threading.Lock()
        self._sizes: dict[Path, tuple[int, tuple[int, int] | None]] = {}
        self._readers = readers

    def of(self, paths: list[Path]) -> dict[Path, tuple[int, int] | None]:
        """Each image's upright width and height, or None for one that cannot be read."""
        stamps = {path: _mtime(path) for path in paths}
        with self._lock:
            known = {p: self._sizes[p][1] for p, t in stamps.items() if p in self._sizes and self._sizes[p][0] == t}
        unknown = [p for p in paths if p not in known]
        if unknown:
            with ThreadPoolExecutor(self._readers) as readers:
                read = dict(zip(unknown, readers.map(header_size, unknown), strict=True))
            with self._lock:
                for path, size in read.items():
                    self._sizes[path] = (stamps[path], size)
            known |= read
        return known


def _mtime(path: Path) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return -1


def header_size(path: Path) -> tuple[int, int] | None:
    """Width and height upright, from the header only: no pixels are decoded."""
    try:
        with Image.open(path) as image:
            w, h = image.size
            # joda bakes orientation in when images are added (ADR 0003); a stray tag still turns the size.
            return (h, w) if image.getexif().get(ORIENTATION_TAG, 1) in (5, 6, 7, 8) else (w, h)
    except OSError:
        return None


def label_box_stats(pool: Pool, label: str, sizes: ImageSizes) -> LabelBoxStats:
    """The statistics of `label`'s Boxes in the Pool's annotated images, Discarded ones left out."""
    boxes, unread = sized_boxes(pool, sizes, {label})
    return stats_of(label, boxes[label], unread)


def size_spreads(pool: Pool, sizes: ImageSizes) -> dict[str, tuple[int, Quantiles | None]]:
    """Per Label of the Label set, in order: how many Boxes it has, and their size √(w·h) at five quantiles."""
    boxes, _ = sized_boxes(pool, sizes, set(pool.labels))
    return {label: (len(boxes[label]), size_quantiles(boxes[label]) if boxes[label] else None) for label in pool.labels}


def sized_boxes(pool: Pool, sizes: ImageSizes, labels: set[str]) -> tuple[dict[str, list[SizedBox]], int]:
    """The Boxes of `labels` in the Pool's annotated images, Discarded ones left out, and how many of
    those images could not be read."""
    annotated = {name: boxes for name in pool.images()
                 if (boxes := pool.annotation(name)) is not None and not pool.is_discarded(name)}
    wanted = [name for name, boxes in annotated.items() if any(b.label in labels for b in boxes)]
    image_sizes = sizes.of([pool.folder / name for name in wanted])
    found: dict[str, list[SizedBox]] = {label: [] for label in labels}
    unread = 0
    for name in wanted:
        size = image_sizes[pool.folder / name]
        if size is None:
            unread += 1
            continue
        for i, box in enumerate(annotated[name]):
            if box.label in labels:
                found[box.label].append(SizedBox(name, i, box, *size))
    return found, unread


def size_quantiles(boxes: list[SizedBox]) -> Quantiles:
    sizes = [b.size for b in boxes]
    p5, p25, p50, p75, p95 = (quantile(sizes, q) for q in (0.05, 0.25, 0.5, 0.75, 0.95))
    return p5, p25, p50, p75, p95


def stats_of(label: str, boxes: list[SizedBox], images_unread: int = 0) -> LabelBoxStats:
    every = max(1, math.ceil(len(boxes) / MAX_POINTS))
    outliers = find_outliers(boxes)
    return LabelBoxStats(
        label=label,
        boxes=len(boxes),
        images_unread=images_unread,
        size_quantiles=size_quantiles(boxes) if boxes else (0, 0, 0, 0, 0),
        median_aspect=quantile([b.aspect for b in boxes], 0.5) if boxes else 1.0,
        points=boxes[::every],
        every=every,
        centres=centres(boxes),
        outliers=outliers,
        duplicates=sum(o.why.startswith("near-duplicate") for o in outliers),
        images_to_redo=sorted({o.box.image for o in outliers}),
    )


def centres(boxes: list[SizedBox], n: int = CENTRE_CELLS) -> list[list[int]]:
    grid = [[0] * n for _ in range(n)]
    for b in boxes:
        grid[min(n - 1, max(0, int(b.box.cy * n)))][min(n - 1, max(0, int(b.box.cx * n)))] += 1
    return grid


def find_outliers(boxes: list[SizedBox]) -> list[Outlier]:
    """Boxes far from the usual size or shape (robust z-score on the log), tiny ones, and near-duplicates."""
    enough = len(boxes) > 4
    z_size = robust_z([b.size for b in boxes]) if enough else [0.0] * len(boxes)
    z_aspect = robust_z([b.aspect for b in boxes]) if enough else [0.0] * len(boxes)
    found: list[Outlier] = []
    for b, zs, za in zip(boxes, z_size, z_aspect, strict=True):
        tiny = b.w < TINY or b.h < TINY
        if not (tiny or abs(zs) >= OUTLIER_Z or abs(za) >= OUTLIER_Z):
            continue
        why = []
        if tiny:
            why.append(f"under {TINY} px")
        if abs(zs) >= OUTLIER_Z:
            why.append(("small" if zs < 0 else "large") + f" (z {zs:+.1f})")
        if abs(za) >= OUTLIER_Z:
            why.append(("tall" if za < 0 else "wide") + f" (z {za:+.1f})")
        found.append(Outlier(b, ", ".join(why), 99.0 if tiny else max(abs(zs), abs(za))))

    by_image: dict[str, list[SizedBox]] = defaultdict(list)
    for b in boxes:
        by_image[b.image].append(b)
    for group in by_image.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                overlap = iou(a.box, b.box)
                if overlap > DUPLICATE_IOU:
                    found.append(Outlier(b, f"near-duplicate of Box {a.index} (IoU {overlap:.2f})", 50.0 + overlap))
    return sorted(found, key=lambda o: -o.score)


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (pos - lo)


def robust_z(values: list[float]) -> list[float]:
    """How far each value is from the median, in robust standard deviations (MAD), on the log."""
    logs = [math.log(v) for v in values]
    median = statistics.median(logs)
    mad = statistics.median(abs(v - median) for v in logs) or 1e-9
    return [(v - median) / (1.4826 * mad) for v in logs]
