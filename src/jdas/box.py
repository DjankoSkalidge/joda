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
