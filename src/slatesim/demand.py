from __future__ import annotations
import numpy as np
from .world import World
from .config import SimConfig


def latent_demand(world: World, config: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Exposure-free potential demand d_i>0 (log-normal around base a_i, sd=config.sigma_d)."""
    log_d = world.item_base_demand + rng.standard_normal(world.item_base_demand.shape) * config.sigma_d
    return np.exp(log_d)
