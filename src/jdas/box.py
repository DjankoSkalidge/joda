"""A Box: one rectangle on an image with one Label (see GLOSSARY.md)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """A rectangle with one Label; geometry is YOLO-style, normalised to 0-1."""

    label: str
    cx: float
    cy: float
    w: float
    h: float


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two Boxes."""
    w = min(a.cx + a.w / 2, b.cx + b.w / 2) - max(a.cx - a.w / 2, b.cx - b.w / 2)
    h = min(a.cy + a.h / 2, b.cy + b.h / 2) - max(a.cy - a.h / 2, b.cy - b.h / 2)
    if w <= 0 or h <= 0:
        return 0.0
    overlap = w * h
    return overlap / (a.w * a.h + b.w * b.h - overlap)
