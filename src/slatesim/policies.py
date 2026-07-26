from __future__ import annotations

from typing import Protocol

import numpy as np

from .logging_policy import (
    perm_count,
    sample_slate,
    slate_propensity,
)


class Policy(Protocol):
    def sample(self, context, rng) -> np.ndarray:
        ...

    def log_probability(self, slate, context) -> float:
        ...


class UniformPolicy:
    """Uniform distribution over ordered K-slates."""

    def __init__(self, K: int):
        self.K = K

    def sample(self, context, rng):
        local_order = rng.choice(
            len(context.R),
            size=self.K,
            replace=False,
        )
        return context.R[local_order]

    def log_probability(self, slate, context):
        return -float(
            np.log(perm_count(len(context.R), self.K))
        )


class LoggingPolicy:
    """The stochastic mixture policy that collects the historical log."""

    def __init__(self, config, K: int):
        self.config = config
        self.K = K

    def sample(self, context, rng):
        slate, _ = sample_slate(
            context,
            self.K,
            self.config.epsilon,
            self.config.temperature,
            rng,
        )
        return slate

    def propensity(self, slate, context):
        return slate_propensity(
            slate,
            context,
            self.K,
            self.config.epsilon,
            self.config.temperature,
        )

    def log_probability(self, slate, context):
        return float(
            np.log(self.propensity(slate, context))
        )


class TopKByScore:
    """Deterministic point mass on score-sorted top K."""

    def __init__(self, K: int):
        self.K = K

    def sample(self, context, rng=None):
        scores = (
            context.scores
            if context.policy_scores is None
            else context.policy_scores
        )
        local_order = np.argsort(
            -scores,
            kind="stable",
        )[:self.K]
        return context.R[local_order]

    def log_probability(self, slate, context):
        if np.array_equal(
            np.asarray(slate),
            self.sample(context),
        ):
            return 0.0
        return -np.inf
