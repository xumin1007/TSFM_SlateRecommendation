from __future__ import annotations
import numpy as np
from .world import World


def sample_candidate_set(world: World, M: int, rng: np.random.Generator) -> np.ndarray:
    """Coarse-rank set R_t(M): M distinct items, popularity-weighted (exp(a_i)), no replacement."""
    I = world.item_base_demand.shape[0]
    if M > I:
        raise ValueError(f"M={M} exceeds item count {I}")
    w = np.exp(world.item_base_demand - world.item_base_demand.max())
    return rng.choice(I, size=M, replace=False, p=w / w.sum())
