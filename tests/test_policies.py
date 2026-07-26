import itertools

import numpy as np

from slatesim.config import SimConfig
from slatesim.context import build_context
from slatesim.logging_policy import perm_count
from slatesim.policies import (
    LoggingPolicy,
    TopKByScore,
    UniformPolicy,
)
from slatesim.world import generate_world


def make_context(M=5, seed=0):
    config = SimConfig()
    world = generate_world(config, n_items=40, n_users=5)
    context = build_context(
        world,
        config,
        M,
        np.random.default_rng(seed),
    )
    return context, config


def test_uniform_policy_samples_k_items_with_uniform_log_probability():
    context, _ = make_context(M=5)
    policy = UniformPolicy(K=2)

    slate = policy.sample(context, np.random.default_rng(0))

    assert slate.shape == (2,)
    assert np.isclose(
        policy.log_probability(slate, context),
        -np.log(perm_count(5, 2)),
    )


def test_uniform_policy_probabilities_sum_to_one():
    context, _ = make_context(M=5)
    policy = UniformPolicy(K=2)

    total_probability = sum(
        np.exp(
            policy.log_probability(
                context.R[list(local_order)],
                context,
            )
        )
        for local_order in itertools.permutations(range(5), 2)
    )

    assert np.isclose(total_probability, 1.0)


def test_logging_policy_log_probability_matches_propensity():
    context, config = make_context(M=6)
    policy = LoggingPolicy(config, K=3)

    slate = policy.sample(
        context,
        np.random.default_rng(1),
    )

    assert np.isclose(
        np.exp(policy.log_probability(slate, context)),
        policy.propensity(slate, context),
    )


def test_topk_policy_is_deterministic_with_point_mass_probability():
    context, _ = make_context(M=6)
    policy = TopKByScore(K=3)

    selected_once = policy.sample(
        context,
        np.random.default_rng(1),
    )
    selected_twice = policy.sample(
        context,
        np.random.default_rng(999),
    )
    unselected = np.array(
        [
            item
            for item in context.R
            if item not in selected_once
        ][:3]
    )

    assert np.array_equal(selected_once, selected_twice)
    assert policy.log_probability(selected_once, context) == 0.0
    assert policy.log_probability(unselected, context) == -np.inf


def test_topk_prefers_policy_scores_when_present():
    from dataclasses import replace

    context, _ = make_context(M=10)
    context = replace(
        context,
        policy_scores=np.arange(10, dtype=float),
    )

    chosen = TopKByScore(K=3).sample(context)

    assert np.array_equal(
        chosen,
        context.R[[9, 8, 7]],
    )
