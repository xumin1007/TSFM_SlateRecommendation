from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..environment import Environment
from ..logging_policy import slate_propensity
from ..oracle import oracle_M
from ..policies import UniformPolicy
from ..response import expected_reward


@dataclass(frozen=True)
class Level1Report:
    checks: dict[str, bool] = field(
        default_factory=dict
    )

    @property
    def all_passed(self) -> bool:
        return all(self.checks.values())

    @property
    def failures(self) -> list[str]:
        return [
            name
            for name, passed in self.checks.items()
            if not passed
        ]


def run_level1(
    environment: Environment,
    atol: float = 1e-9,
) -> Level1Report:
    config = environment.config
    contexts = environment.make_eval_contexts(
        config.n_mc,
        seed_stream="level1",
    )
    context = contexts[0]

    propensity_total = sum(
        slate_propensity(
            context.R[list(permutation)],
            context,
            environment.K,
            config.epsilon,
            config.temperature,
        )
        for permutation in itertools.permutations(
            range(len(context.R)),
            environment.K,
        )
    )
    propensity_normalized = bool(
        np.isclose(
            propensity_total,
            1.0,
            atol=atol,
        )
    )

    data = environment.generate_dataset(
        n=1000,
        seed_stream="level1",
    )
    propensities = np.asarray(
        [record.propensity for record in data]
    )
    rewards = np.asarray(
        [record.reward for record in data]
    )
    dataset_values_valid = bool(
        (propensities > 0).all()
        and (propensities <= 1 + 1e-12).all()
        and np.isfinite(propensities).all()
        and np.isfinite(rewards).all()
    )

    best_value, _, _ = oracle_M(
        environment,
        context,
    )
    random = np.random.default_rng(0)
    oracle_dominates = True
    for _ in range(200):
        local_slate = random.choice(
            len(context.R),
            size=environment.K,
            replace=False,
        )
        value = expected_reward(
            environment.world,
            context.R[local_slate],
            context.log_demand,
            context.pref_row,
            environment.e,
            config,
            environment.gamma0,
            environment.regime,
        )
        oracle_dominates &= bool(
            value <= best_value + 1e-12
        )

    rollout_value, rollout_se = environment.rollout(
        UniformPolicy(environment.K),
        contexts,
        seed_stream="level1-rollout",
    )
    repeated_value, _ = environment.rollout(
        UniformPolicy(environment.K),
        contexts,
        seed_stream="level1-rollout",
    )
    rollout_precision = bool(
        rollout_se
        <= 0.02 * max(rollout_value, 1e-6)
    )
    reproducible = bool(
        rollout_value == repeated_value
    )

    return Level1Report(
        checks={
            "propensity_sums_to_one": (
                propensity_normalized
            ),
            "dataset_propensity_in_unit_interval": (
                dataset_values_valid
            ),
            "oracle_dominates_sample": (
                oracle_dominates
            ),
            "rollout_se_target": rollout_precision,
            "reproducible": reproducible,
        }
    )
