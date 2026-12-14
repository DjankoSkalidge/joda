"""What an Example is: something that draws pictures and knows their Ground Truth (ADR 0049)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from joda.box import Box


@dataclass(frozen=True)
class Drawing:
    """One drawn picture and its Ground Truth."""

    image: Image.Image  # RGB
    boxes: list[Box]  # every object of a Label on it; [] for a Background image


class Example(Protocol):
    """A kind of drawn picture `joda init --example` fills a Pool with.

    An Example only draws; `joda.project.init_example` decides how many pictures there are,
    which of them are annotated, and writes the Pool.
    """

    name: str  # what --example takes
    labels: list[str]  # the Label set; its order fixes the class IDs
    description: str  # one line, for --help

    def draw(self, rng: random.Random) -> Drawing:
        """A new picture, drawn with `rng` alone, so the same seed draws the same picture."""
        ...
