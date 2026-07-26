from __future__ import annotations

import numpy as np

from ..context import build_context_from_state
from ..exposure import examination_probs
from ..policies import (
    LoggingPolicy,
    TopKByScore,
    UniformPolicy,
)
from ..response import (
    expected_reward,
    response_probabilities,
)


def _finite_quantiles(values: np.ndarray) -> dict:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return {
        str(level): float(
            np.quantile(finite, level)
        )
        for level in (0.1, 0.5, 0.9)
    }


def run_response_calibration(
    world,
    config,
    panel,
    n_contexts: int = 10_000,
    seed: int = 12345,
    M: int = 20,
    K: int = 3,
) -> dict:
    if n_contexts < 2:
        raise ValueError(
            "response calibration needs multiple contexts"
        )
    context_rng = np.random.default_rng(seed)
    policy_rng = np.random.default_rng(
        seed + 1_000_003
    )
    uniform_rng = np.random.default_rng(
        seed + 2_000_003
    )
    logger = LoggingPolicy(config, K)
    topk = TopKByScore(K)
    uniform = UniformPolicy(K)
    examination = examination_probs(
        K,
        config.rho_pos,
    )
    click_probabilities = np.empty(
        (n_contexts, K)
    )
    purchase_probabilities = np.empty(
        (n_contexts, K)
    )
    attraction_probabilities = np.empty(
        (n_contexts, K)
    )
    gmv = np.empty(n_contexts)
    topk_value = np.empty(n_contexts)
    uniform_value = np.empty(n_contexts)
    item_click = np.zeros(
        world.item_base_demand.size
    )
    item_count = np.zeros(
        world.item_base_demand.size
    )
    user_click = np.zeros(
        world.user_factors.shape[0]
    )
    user_count = np.zeros(
        world.user_factors.shape[0]
    )

    for index in range(n_contexts):
        time_index = int(
            context_rng.integers(
                0,
                panel.demand.shape[0],
            )
        )
        context = build_context_from_state(
            world,
            config,
            M,
            context_rng,
            demand=panel.demand[time_index],
            prediction=panel.demand[time_index],
            time_index=time_index,
        )
        slate = logger.sample(
            context,
            policy_rng,
        )
        (
            click_probability,
            purchase_probability,
            attraction_probability,
            _,
        ) = response_probabilities(
            world,
            slate,
            context.log_demand,
            context.pref_row,
            examination,
            config,
            config.gamma0,
        )
        click_probabilities[index] = (
            click_probability
        )
        purchase_probabilities[index] = (
            purchase_probability
        )
        attraction_probabilities[index] = (
            attraction_probability
        )
        gmv[index] = float(
            (
                world.prices[slate]
                * purchase_probability
            ).sum()
        )
        np.add.at(
            item_click,
            slate,
            click_probability,
        )
        np.add.at(item_count, slate, 1.0)
        user_click[context.user] += float(
            click_probability.sum()
        )
        user_count[context.user] += K

        topk_value[index] = expected_reward(
            world,
            topk.sample(context),
            context.log_demand,
            context.pref_row,
            examination,
            config,
            gamma0=0.0,
            regime="gmv",
        )
        uniform_value[index] = expected_reward(
            world,
            uniform.sample(
                context,
                uniform_rng,
            ),
            context.log_demand,
            context.pref_row,
            examination,
            config,
            gamma0=0.0,
            regime="gmv",
        )

    item_rate = np.divide(
        item_click,
        item_count,
        out=np.full_like(item_click, np.nan),
        where=item_count > 0.0,
    )
    user_rate = np.divide(
        user_click,
        user_count,
        out=np.full_like(user_click, np.nan),
        where=user_count > 0.0,
    )
    position_ctr = click_probabilities.mean(axis=0)
    position_purchase = (
        purchase_probabilities.mean(axis=0)
    )
    overall_ctr = float(click_probabilities.mean())
    overall_purchase = float(
        purchase_probabilities.mean()
    )
    saturation_fraction = float(
        np.mean(
            (attraction_probabilities < 0.01)
            | (attraction_probabilities > 0.99)
        )
    )
    topk_mean = float(topk_value.mean())
    uniform_mean = float(uniform_value.mean())
    checks = {
        "overall_ctr": (
            0.02 <= overall_ctr <= 0.25
        ),
        "position_ctr_decreases": bool(
            (np.diff(position_ctr) < 0.0).all()
        ),
        "purchase_below_click": (
            0.0
            < overall_purchase
            < overall_ctr
        ),
        "sigmoid_saturation": (
            saturation_fraction < 0.05
        ),
        "topk_dominates_uniform_without_interaction": (
            topk_mean > uniform_mean
        ),
    }
    return {
        "n_contexts": n_contexts,
        "M": M,
        "K": K,
        "overall_ctr": overall_ctr,
        "position_ctr": [
            float(value)
            for value in position_ctr
        ],
        "overall_purchase_rate": overall_purchase,
        "position_purchase_rate": [
            float(value)
            for value in position_purchase
        ],
        "attraction_saturation_fraction": (
            saturation_fraction
        ),
        "expected_gmv": {
            "mean": float(gmv.mean()),
            "standard_deviation": float(
                gmv.std(ddof=1)
            ),
            "quantiles": {
                str(level): float(
                    np.quantile(gmv, level)
                )
                for level in (
                    0.5,
                    0.9,
                    0.95,
                    0.99,
                )
            },
        },
        "item_ctr_quantiles": _finite_quantiles(
            item_rate
        ),
        "user_ctr_quantiles": _finite_quantiles(
            user_rate
        ),
        "gamma0_zero_policy_value": {
            "topk": topk_mean,
            "uniform": uniform_mean,
            "difference": topk_mean - uniform_mean,
        },
        "checks": checks,
        "all_passed": all(checks.values()),
    }
