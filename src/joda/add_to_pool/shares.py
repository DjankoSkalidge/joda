"""Dividing a number of picks among folders: the Share Type."""

from __future__ import annotations

import enum
import math
import random
from collections.abc import Hashable, Mapping


class ShareType(enum.Enum):
    EQUAL = "equal"    # every folder the same number of picks
    SQUARE = "square"  # in proportion to the square root of a folder's size
    RANDOM = "random"  # no folders: all Source Media together, picked from uniformly


def weight(share_type: ShareType, size: int) -> float:
    """How much a folder of `size` items counts when picks are divided."""
    return math.sqrt(size) if share_type is ShareType.SQUARE else 1.0


def allocate[K: Hashable](
    total: int, weights: Mapping[K, float], capacities: Mapping[K, int], rng: random.Random
) -> dict[K, int]:
    """Divide `total` picks in proportion to `weights`, giving no key more than its capacity.

    A key that cannot take its full share takes all it can, and the rest of its
    share is divided among the others. Whole picks left over by rounding go to
    the keys closest to their next pick, with ties broken by `rng`. The quotas
    add up to `total`, or to the total capacity when that is smaller.
    """
    quotas = {key: 0 for key in weights}
    open_keys = [key for key in weights if capacities[key] > 0]
    left = total
    while left > 0 and open_keys:
        weight_sum = sum(weights[key] for key in open_keys)
        ideal = {key: left * weights[key] / weight_sum for key in open_keys}
        full = [key for key in open_keys if ideal[key] >= capacities[key] - quotas[key]]
        if full:
            for key in full:
                left -= capacities[key] - quotas[key]
                quotas[key] = capacities[key]
                open_keys.remove(key)
            continue
        for key in open_keys:
            whole = int(ideal[key])
            quotas[key] += whole
            left -= whole
        closest = sorted(open_keys, key=lambda key: (ideal[key] % 1, rng.random()), reverse=True)
        for key in closest[:left]:
            quotas[key] += 1
        left -= len(closest[:left])
    return quotas
