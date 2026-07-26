from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimConfig, rng_for
from .context import RequestContext, build_context
from .exposure import examination_probs
from .policies import LoggingPolicy
from .response import (
    expected_reward,
    reward_from_outcomes,
    sample_outcomes,
)
from .world import World


@dataclass(frozen=True)
class LogRecord:
    ctx: RequestContext
    slate: np.ndarray
    propensity: float
    clicks: np.ndarray
    buys: np.ndarray
    reward: float


class Environment:
    def __init__(
        self,
        world: World,
        config: SimConfig,
        M: int,
        K: int,
        gamma0: float | None = None,
        regime: str | None = None,
    ):
        self.world = world
        self.config = config
        self.M = M
        self.K = K
        self.gamma0 = (
            config.gamma0
            if gamma0 is None
            else gamma0
        )
        self.regime = (
            config.reward_regime
            if regime is None
            else regime
        )
        self.e = examination_probs(K, config.rho_pos)

    def make_eval_contexts(
        self,
        n: int,
        seed_stream: str,
    ) -> list[RequestContext]:
        context_rng = rng_for(
            self.config,
            f"context:{seed_stream}",
        )
        return [
            build_context(
                self.world,
                self.config,
                self.M,
                context_rng,
            )
            for _ in range(n)
        ]

    def generate_dataset(
        self,
        n: int,
        seed_stream: str,
    ) -> list[LogRecord]:
        context_rng = rng_for(
            self.config,
            f"context:{seed_stream}",
        )
        policy_rng = rng_for(
            self.config,
            f"policy:{seed_stream}",
        )
        outcome_rng = rng_for(
            self.config,
            f"outcome:{seed_stream}",
        )
        logging_policy = LoggingPolicy(
            self.config,
            self.K,
        )
        records = []
        for _ in range(n):
            context = build_context(
                self.world,
                self.config,
                self.M,
                context_rng,
            )
            slate = logging_policy.sample(
                context,
                policy_rng,
            )
            propensity = logging_policy.propensity(
                slate,
                context,
            )
            clicks, buys = sample_outcomes(
                self.world,
                slate,
                context.log_demand,
                context.pref_row,
                self.e,
                self.config,
                self.gamma0,
                outcome_rng,
            )
            reward = reward_from_outcomes(
                self.world,
                slate,
                clicks,
                buys,
                self.regime,
            )
            records.append(
                LogRecord(
                    ctx=context,
                    slate=slate,
                    propensity=propensity,
                    clicks=clicks,
                    buys=buys,
                    reward=reward,
                )
            )
        return records

    def rollout(
        self,
        policy,
        contexts: list[RequestContext],
        seed_stream: str,
    ) -> tuple[float, float]:
        policy_rng = rng_for(
            self.config,
            f"policy:{seed_stream}",
        )
        values = np.asarray(
            [
                expected_reward(
                    self.world,
                    policy.sample(context, policy_rng),
                    context.log_demand,
                    context.pref_row,
                    self.e,
                    self.config,
                    self.gamma0,
                    self.regime,
                )
                for context in contexts
            ]
        )
        standard_error = (
            values.std(ddof=1)
            / np.sqrt(len(values))
        )
        return float(values.mean()), float(standard_error)
