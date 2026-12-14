"""The Labels' colours, shared by the annotate window, the inspect window and the annotate page."""

from __future__ import annotations

# Distinct, readable on light and dark images; cycles for more than 10 labels.
PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
]
CANVAS_BG = "#202020"


def label_color(index: int) -> str:
    """The colour of the Label at `index` in the Label set."""
    return PALETTE[index % len(PALETTE)]
