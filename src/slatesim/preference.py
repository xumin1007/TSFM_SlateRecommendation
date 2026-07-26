from __future__ import annotations
import numpy as np
from .world import World


def preference_row(world: World, user: int) -> np.ndarray:
    latent_dim = world.item_factors.shape[1]
    return (
        world.user_factors[user]
        @ world.item_factors.T
        / np.sqrt(latent_dim)
        + world.w_cat[
            world.user_segment[user],
            world.item_category,
        ]
    )
