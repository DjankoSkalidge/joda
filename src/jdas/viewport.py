"""Mapping between canvas pixels and normalised image coordinates."""

from __future__ import annotations

from dataclasses import dataclass

from jdas.dataset import Box

# Drags smaller than this (in screen pixels, after clamping) are accidental clicks.
MIN_DRAG_PX = 4


@dataclass(frozen=True)
class Viewport:
    """Where an image sits on the canvas: scaled to fit, preserving aspect, centred."""

    left: float
    top: float
    width: float
    height: float

    @classmethod
    def fit(cls, image_size: tuple[int, int], canvas_size: tuple[int, int]) -> Viewport:
        (iw, ih), (cw, ch) = image_size, canvas_size
        scale = min(cw / iw, ch / ih)
        width, height = iw * scale, ih * scale
        return cls((cw - width) / 2, (ch - height) / 2, width, height)

    @property
    def image_rect(self) -> tuple[float, float, float, float]:
        """(left, top, width, height) of the displayed image on the canvas."""
        return self.left, self.top, self.width, self.height

    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        return (
            min(max(x, self.left), self.left + self.width),
            min(max(y, self.top), self.top + self.height),
        )

    def to_normalized(self, x: float, y: float) -> tuple[float, float]:
        """Canvas point -> normalised image point, clamped to the image."""
        x, y = self._clamp(x, y)
        return (x - self.left) / self.width, (y - self.top) / self.height

    def drag_to_corners(
        self, start: tuple[float, float], end: tuple[float, float]
    ) -> tuple[float, float, float, float] | None:
        """Normalised (x0, y0, x1, y1) for a drag, or None if it is too small."""
        sx, sy = self._clamp(*start)
        ex, ey = self._clamp(*end)
        if abs(ex - sx) < MIN_DRAG_PX or abs(ey - sy) < MIN_DRAG_PX:
            return None
        x0, y0 = self.to_normalized(min(sx, ex), min(sy, ey))
        x1, y1 = self.to_normalized(max(sx, ex), max(sy, ey))
        return x0, y0, x1, y1

    def box_on_canvas(self, box: Box) -> tuple[float, float, float, float]:
        """Canvas (x0, y0, x1, y1) of a Box."""
        return (
            self.left + (box.cx - box.w / 2) * self.width,
            self.top + (box.cy - box.h / 2) * self.height,
            self.left + (box.cx + box.w / 2) * self.width,
            self.top + (box.cy + box.h / 2) * self.height,
        )
