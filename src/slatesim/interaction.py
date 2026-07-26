from __future__ import annotations

import numpy as np

from .world import World


def pair_sign(world: World, i: int, k: int) -> int:
    """Return -1 for substitutes, +1 for complements, and 0 otherwise."""
    category_i = int(world.item_category[i])
    category_k = int(world.item_category[k])
    if category_i == category_k:
        return -1
    return int(world.category_complement[category_i, category_k])


def slate_gamma(
    world: World,
    slate: np.ndarray,
    gamma0: float,
    K: int,
) -> np.ndarray:
    """Return each item's K-normalized interaction contribution."""
    slate = np.asarray(slate)
    if len(slate) != K:
        raise ValueError("K must equal the number of items in slate")
    gamma = np.zeros(K)
    if K < 2 or gamma0 == 0.0:
        return gamma

    for position in range(K):
        total = sum(
            pair_sign(
                world,
                int(slate[position]),
                int(slate[other_position]),
            )
            for other_position in range(K)
            if other_position != position
        )
        gamma[position] = gamma0 * total / (K - 1)
    return gamma
