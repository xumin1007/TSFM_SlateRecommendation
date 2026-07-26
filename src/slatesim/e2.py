from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from .context import build_context_from_state
from .environment import LogRecord
from .exposure import examination_probs
from .policies import LoggingPolicy
from .response import (
    expected_reward,
    reward_from_outcomes,
    sample_outcomes,
)


def panel_wmape(actual, predicted) -> float:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(
        predicted,
        dtype=float,
    )
    if (
        actual_values.shape != predicted_values.shape
        or actual_values.size == 0
    ):
        raise ValueError(
            "panel arrays must have equal non-empty shapes"
        )
    denominator = float(
        np.abs(actual_values).sum()
    )
    if denominator == 0.0:
        raise ValueError(
            "panel WMAPE requires nonzero actual volume"
        )
    return float(
        np.abs(
            actual_values - predicted_values
        ).sum()
        / denominator
    )


def calibrated_prediction_ladder(
    truth,
    targets: dict[str, float],
    seed: int = 12345,
):
    truth_values = np.asarray(truth, dtype=float)
    if (
        not np.isfinite(truth_values).all()
        or (truth_values < 0.0).any()
    ):
        raise ValueError(
            "truth must be finite and nonnegative"
        )
    rng = np.random.default_rng(seed)
    standard_noise = rng.standard_normal(
        truth_values.shape
    )
    predictions = {
        "oracle_demand": truth_values.copy()
    }
    diagnostics = {
        "oracle_demand": {
            "target_wmape": 0.0,
            "wmape": 0.0,
            "log_noise_sigma": 0.0,
        }
    }
    for name, target in targets.items():
        if not 0.0 < target < 2.0:
            raise ValueError(
                "target WMAPE must be in (0, 2)"
            )

        def prediction(sigma: float) -> np.ndarray:
            return truth_values * np.exp(
                sigma * standard_noise
                - 0.5 * sigma * sigma
            )

        def objective(sigma: float) -> float:
            return (
                panel_wmape(
                    truth_values,
                    prediction(sigma),
                )
                - target
            )

        upper = 0.5
        while objective(upper) < 0.0:
            upper *= 2.0
            if upper > 8.0:
                raise ValueError(
                    "could not bracket target WMAPE"
                )
        sigma = float(
            brentq(
                objective,
                0.0,
                upper,
                xtol=1e-12,
            )
        )
        values = prediction(sigma)
        predictions[name] = values
        diagnostics[name] = {
            "target_wmape": float(target),
            "wmape": panel_wmape(
                truth_values,
                values,
            ),
            "log_noise_sigma": sigma,
        }
    return predictions, diagnostics


def make_panel_contexts(
    world,
    config,
    demand_panel,
    prediction_panel,
    M: int,
    seed: int,
    contexts_per_time: int | None = None,
    n_contexts: int | None = None,
    candidate_set: np.ndarray | None = None,
    candidate_sets: np.ndarray | None = None,
):
    demand_values = np.asarray(
        demand_panel,
        dtype=float,
    )
    prediction_values = np.asarray(
        prediction_panel,
        dtype=float,
    )
    if demand_values.shape != prediction_values.shape:
        raise ValueError(
            "demand and prediction panels must align"
        )
    if contexts_per_time is not None:
        times = np.repeat(
            np.arange(demand_values.shape[0]),
            contexts_per_time,
        )
    elif n_contexts is not None:
        time_rng = np.random.default_rng(
            seed + 17
        )
        times = time_rng.integers(
            0,
            demand_values.shape[0],
            size=n_contexts,
        )
    else:
        raise ValueError(
            "choose contexts_per_time or n_contexts"
        )
    rng = np.random.default_rng(seed)
    return [
        build_context_from_state(
            world,
            config,
            M,
            rng,
            demand=demand_values[time_index],
            prediction=(
                prediction_values[time_index]
            ),
            time_index=int(time_index),
            candidate_set=(
                candidate_sets[time_index]
                if candidate_sets is not None
                else candidate_set
            ),
        )
        for time_index in times
    ]


def replace_context_predictions(
    contexts,
    prediction_panel,
    config,
):
    prediction_values = np.asarray(
        prediction_panel,
        dtype=float,
    )
    replaced = []
    for context in contexts:
        if context.time_index is None:
            raise ValueError(
                "temporal context lacks time index"
            )
        policy_scores = (
            config.alpha
            * np.log1p(
                prediction_values[
                    context.time_index,
                    context.R,
                ]
            )
            + config.beta
            * context.pref_row[context.R]
        )
        replaced.append(
            replace(
                context,
                policy_scores=policy_scores,
            )
        )
    return replaced


def generate_panel_records(
    world,
    config,
    demand_panel,
    prediction_panel,
    M: int,
    K: int,
    gamma0: float,
    n_records: int,
    seed: int,
    candidate_set: np.ndarray | None = None,
    candidate_sets: np.ndarray | None = None,
):
    contexts = make_panel_contexts(
        world,
        config,
        demand_panel,
        prediction_panel,
        M,
        seed=seed,
        n_contexts=n_records,
        candidate_set=candidate_set,
        candidate_sets=candidate_sets,
    )
    logger = LoggingPolicy(config, K)
    policy_rng = np.random.default_rng(
        seed + 1_000_003
    )
    outcome_rng = np.random.default_rng(
        seed + 2_000_003
    )
    examination = examination_probs(
        K,
        config.rho_pos,
    )
    records = []
    for context in contexts:
        slate = logger.sample(
            context,
            policy_rng,
        )
        propensity = logger.propensity(
            slate,
            context,
        )
        clicks, purchases = sample_outcomes(
            world,
            slate,
            context.log_demand,
            context.pref_row,
            examination,
            config,
            gamma0,
            outcome_rng,
        )
        reward = reward_from_outcomes(
            world,
            slate,
            clicks,
            purchases,
            config.reward_regime,
        )
        records.append(
            LogRecord(
                ctx=context,
                slate=slate,
                propensity=propensity,
                clicks=clicks,
                buys=purchases,
                reward=reward,
            )
        )
    return records


def policy_reward_values(
    world,
    config,
    contexts,
    policy,
    K: int,
    gamma0: float,
    seed: int,
) -> np.ndarray:
    examination = examination_probs(
        K,
        config.rho_pos,
    )
    rng = np.random.default_rng(seed)
    return np.asarray(
        [
            expected_reward(
                world,
                policy.sample(context, rng),
                context.log_demand,
                context.pref_row,
                examination,
                config,
                gamma0,
                config.reward_regime,
            )
            for context in contexts
        ],
        dtype=float,
    )
