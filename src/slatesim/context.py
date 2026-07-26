from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .world import World
from .config import SimConfig
from .demand import latent_demand
from .preference import preference_row
from .candidates import sample_candidate_set


@dataclass(frozen=True)
class RequestContext:
    user: int
    R: np.ndarray            # (M,) item ids
    log_demand: np.ndarray   # (I,) log potential demand (one shared draw)
    pref_row: np.ndarray     # (I,) preference for this user
    scores: np.ndarray       # (M,) logger's imperfect score over R


def build_context(world: World, config: SimConfig, M: int, rng: np.random.Generator) -> RequestContext:
    user = int(rng.integers(0, world.user_factors.shape[0]))
    log_demand = np.log(latent_demand(world, config, rng))   # ONE demand draw for this request
    pref_row = preference_row(world, user)
    R = sample_candidate_set(world, M, rng)
    noise = rng.standard_normal(M) * config.sigma_log
    scores = config.alpha * log_demand[R] + config.beta * pref_row[R] + noise
    return RequestContext(user, R, log_demand, pref_row, scores)
