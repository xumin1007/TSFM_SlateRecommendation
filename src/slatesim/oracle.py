from __future__ import annotations

import numpy as np
from scipy.special import expit

from .interaction_policy import (
    enumerate_local_slates,
    public_relation_matrix,
)
from .logging_policy import perm_count


class OracleTooLargeError(Exception):
    """Raised when exhaustive enumeration exceeds the frozen cap."""


def oracle_M(environment, context):
    """Return the exact best ordered slate within the candidate set."""
    M = len(context.R)
    K = environment.K
    slate_count = perm_count(M, K)
    if slate_count > environment.config.oracle_max_slates:
        raise OracleTooLargeError(
            f"P({M},{K})={slate_count} exceeds cap "
            f"{environment.config.oracle_max_slates}"
        )

    local_slates = enumerate_local_slates(M, K)
    slates = context.R[local_slates]
    relation = public_relation_matrix(
        environment.world,
        context.R,
    )
    gamma = np.zeros(
        local_slates.shape,
        dtype=float,
    )
    if K > 1 and environment.gamma0 != 0.0:
        for position in range(K):
            for other in range(K):
                if other == position:
                    continue
                gamma[:, position] += relation[
                    local_slates[:, position],
                    local_slates[:, other],
                ]
        gamma *= environment.gamma0 / (K - 1)
    config = environment.config
    utilities = (
        config.alpha * context.log_demand[slates]
        + config.beta * context.pref_row[slates]
        + gamma
        + config.click_intercept
    ) / config.response_temperature
    click_probability = (
        environment.e * expit(utilities)
    )
    if environment.regime == "click":
        values = click_probability.sum(axis=1)
    elif environment.regime == "gmv":
        prices = environment.world.prices[slates]
        buy_given_click = expit(
            utilities
            - config.lambda_u * np.log(prices)
            - config.tau_buy
        )
        values = (
            prices
            * click_probability
            * buy_given_click
        ).sum(axis=1)
    else:
        raise ValueError(
            f"unknown reward regime: {environment.regime}"
        )
    best_index = int(np.argmax(values))

    return (
        float(values[best_index]),
        np.asarray(slates[best_index]),
        "exhaustive",
    )


class ExactOraclePolicy:
    def __init__(self, environment):
        self.environment = environment

    def sample(self, context, rng=None):
        return oracle_M(
            self.environment,
            context,
        )[1]

    def log_probability(self, slate, context):
        if np.array_equal(
            np.asarray(slate),
            self.sample(context),
        ):
            return 0.0
        return -np.inf
