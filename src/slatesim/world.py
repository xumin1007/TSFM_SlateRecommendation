from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import SimConfig, rng_for


@dataclass(frozen=True)
class World:
    item_category: np.ndarray
    item_factors: np.ndarray
    item_base_demand: np.ndarray
    prices: np.ndarray
    user_segment: np.ndarray
    user_factors: np.ndarray
    w_cat: np.ndarray
    category_complement: np.ndarray


def generate_world(config: SimConfig, n_items: int, n_users: int) -> World:
    rng = rng_for(config, "world")
    d, C, Z = config.latent_dim, config.n_categories, config.n_user_segments
    item_category = rng.integers(0, C, size=n_items)
    item_factors = rng.standard_normal((n_items, d))
    item_base_demand = (
        config.item_base_logmean
        + rng.standard_normal(n_items)
        * config.item_base_logsd
    )
    prices = rng.lognormal(config.price_logmean, config.price_logsd, size=n_items)
    user_segment = rng.integers(0, Z, size=n_users)
    user_factors = rng.standard_normal((n_users, d))
    w_cat = rng.standard_normal((Z, C)) * config.w_cat_sd
    G = np.zeros((C, C), dtype=int)
    iu, ju = np.triu_indices(C, k=1)
    comp = rng.random(iu.size) < config.complement_fraction
    G[iu[comp], ju[comp]] = 1
    G = G + G.T
    return World(item_category, item_factors, item_base_demand, prices,
                 user_segment, user_factors, w_cat, G)
