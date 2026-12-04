"""A Box: one rectangle on an image with one Label (see GLOSSARY.md)."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Box:
    """A rectangle with one Label; geometry is YOLO-style, normalised to 0-1.

    `attributes` holds the Box's values, one Choice per Attribute of its Label that is set,
    as (Attribute, Choice) pairs sorted by Attribute; an unset Attribute is absent (ADR 0050).
    """

    label: str
    cx: float
    cy: float
    w: float
    h: float
    attributes: tuple[tuple[str, str], ...] = ()

    @property
    def values(self) -> dict[str, str]:
        """The Box's values: the Choice of each Attribute that is set."""
        return dict(self.attributes)

    def value(self, attribute: str) -> str | None:
        """The Choice of `attribute`, or None when it is unset."""
        return self.values.get(attribute)

    def with_value(self, attribute: str, choice: str | None) -> Box:
        """This Box with `attribute` set to `choice`, or unset with None."""
        values = self.values
        if choice is None:
            values.pop(attribute, None)
        else:
            values[attribute] = choice
        return self.with_values(values)

    def with_values(self, values: dict[str, str]) -> Box:
        """This Box with exactly these values."""
        return replace(self, attributes=tuple(sorted(values.items())))

    def moved_to(self, cx: float, cy: float, w: float, h: float) -> Box:
        """This Box, values and all, with new geometry."""
        return replace(self, cx=cx, cy=cy, w=w, h=h)


def box_record(box: Box) -> dict:
    """The Box as the Metadata file holds it: `attributes` only when it has a value (ADR 0050)."""
    record: dict = {"label": box.label, "cx": box.cx, "cy": box.cy, "w": box.w, "h": box.h}
    if box.attributes:
        record["attributes"] = box.values
    return record


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two Boxes."""
    w = min(a.cx + a.w / 2, b.cx + b.w / 2) - max(a.cx - a.w / 2, b.cx - b.w / 2)
    h = min(a.cy + a.h / 2, b.cy + b.h / 2) - max(a.cy - a.h / 2, b.cy - b.h / 2)
    if w <= 0 or h <= 0:
        return 0.0
    overlap = w * h
    return overlap / (a.w * a.h + b.w * b.h - overlap)
