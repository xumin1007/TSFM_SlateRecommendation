from __future__ import annotations

import itertools

import numpy as np

from .logging_policy import perm_count
from .response import expected_reward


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

    best_value = -np.inf
    best_slate = None
    for permutation in itertools.permutations(
        range(M),
        K,
    ):
        slate = context.R[list(permutation)]
        value = expected_reward(
            environment.world,
            slate,
            context.log_demand,
            context.pref_row,
            environment.e,
            environment.config,
            environment.gamma0,
            environment.regime,
        )
        if value > best_value:
            best_value = value
            best_slate = slate

    return (
        float(best_value),
        np.asarray(best_slate),
        "exhaustive",
    )
