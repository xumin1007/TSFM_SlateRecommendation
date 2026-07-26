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
    policy_scores: np.ndarray | None = None
    time_index: int | None = None


def build_context(world: World, config: SimConfig, M: int, rng: np.random.Generator) -> RequestContext:
    user = int(rng.integers(0, world.user_factors.shape[0]))
    log_demand = np.log(latent_demand(world, config, rng))   # ONE demand draw for this request
    pref_row = preference_row(world, user)
    R = sample_candidate_set(world, M, rng)
    noise = rng.standard_normal(M) * config.sigma_log
    scores = config.alpha * log_demand[R] + config.beta * pref_row[R] + noise
    return RequestContext(user, R, log_demand, pref_row, scores)


def build_context_from_state(
    world: World,
    config: SimConfig,
    M: int,
    rng: np.random.Generator,
    demand: np.ndarray,
    prediction: np.ndarray | None = None,
    time_index: int | None = None,
    candidate_set: np.ndarray | None = None,
) -> RequestContext:
    demand_values = np.asarray(
        demand,
        dtype=float,
    )
    n_items = world.item_base_demand.size
    if (
        demand_values.shape != (n_items,)
        or not np.isfinite(demand_values).all()
        or (demand_values < 0.0).any()
    ):
        raise ValueError(
            "demand state must be a finite nonnegative item vector"
        )
    prediction_values = (
        demand_values
        if prediction is None
        else np.asarray(prediction, dtype=float)
    )
    if (
        prediction_values.shape != (n_items,)
        or not np.isfinite(prediction_values).all()
        or (prediction_values < 0.0).any()
    ):
        raise ValueError(
            "prediction must be a finite nonnegative item vector"
        )
    user = int(
        rng.integers(
            0,
            world.user_factors.shape[0],
        )
    )
    preferences = preference_row(world, user)
    if candidate_set is None:
        candidates = sample_candidate_set(
            world,
            M,
            rng,
        )
    else:
        candidates = np.asarray(
            candidate_set,
            dtype=int,
        ).copy()
        if (
            candidates.shape != (M,)
            or np.unique(candidates).size != M
            or candidates.min() < 0
            or candidates.max() >= n_items
        ):
            raise ValueError(
                "candidate_set must contain M distinct valid items"
            )
    log_demand = np.log1p(demand_values)
    logging_base = (
        config.alpha * log_demand[candidates]
        + config.beta * preferences[candidates]
    )
    logging_scores = (
        logging_base
        + rng.normal(
            0.0,
            config.sigma_log,
            size=M,
        )
    )
    policy_scores = (
        config.alpha
        * np.log1p(prediction_values[candidates])
        + config.beta * preferences[candidates]
    )
    return RequestContext(
        user=user,
        R=candidates,
        log_demand=log_demand,
        pref_row=preferences,
        scores=logging_scores,
        policy_scores=policy_scores,
        time_index=time_index,
    )
