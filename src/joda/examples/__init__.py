"""Examples: Projects of drawn pictures to try joda on, made with `joda init --example NAME` (ADR 0049).

To add one, write a class that satisfies `Example` (see `pizza_hotdog.py`, and the helpers in
`drawing.py`) and add it to EXAMPLES.
"""

from __future__ import annotations

from joda.errors import JodaError
from joda.examples.base import Drawing, Example
from joda.examples.cars_bikes import CarsBikes
from joda.examples.ping_pong import PingPong
from joda.examples.pizza_hotdog import PizzaHotdog

EXAMPLES: dict[str, Example] = {example.name: example for example in (PizzaHotdog(), PingPong(), CarsBikes())}

__all__ = ["EXAMPLES", "Drawing", "Example", "example"]


def example(name: str) -> Example:
    """The Example called `name`; an error naming the ones there are."""
    try:
        return EXAMPLES[name]
    except KeyError:
        raise JodaError(f"no example called {name!r}; the examples are {', '.join(sorted(EXAMPLES))}") from None
