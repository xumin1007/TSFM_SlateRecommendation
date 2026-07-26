import itertools

import numpy as np

from slatesim.config import SimConfig
from slatesim.context import build_context
from slatesim.logging_policy import (
    perm_count,
    sample_slate,
    slate_propensity,
)
from slatesim.world import generate_world


def test_perm_count_counts_ordered_slates():
    assert perm_count(M=5, K=3) == 60


def test_slate_propensities_sum_to_one():
    config = SimConfig()
    world = generate_world(config, n_items=30, n_users=5)
    context = build_context(
        world,
        config,
        M=4,
        rng=np.random.default_rng(0),
    )
    K = 2

    total_probability = sum(
        slate_propensity(
            context.R[list(local_order)],
            context,
            K,
            config.epsilon,
            config.temperature,
        )
        for local_order in itertools.permutations(
            range(len(context.R)),
            K,
        )
    )

    assert np.isclose(total_probability, 1.0, atol=1e-12)


def test_sampled_propensity_matches_recomputation():
    config = SimConfig()
    world = generate_world(config, n_items=30, n_users=5)
    context = build_context(
        world,
        config,
        M=6,
        rng=np.random.default_rng(1),
    )

    slate, recorded_propensity = sample_slate(
        context,
        K=3,
        epsilon=config.epsilon,
        temperature=config.temperature,
        rng=np.random.default_rng(2),
    )

    recomputed_propensity = slate_propensity(
        slate,
        context,
        K=3,
        epsilon=config.epsilon,
        temperature=config.temperature,
    )
    assert np.isclose(
        recorded_propensity,
        recomputed_propensity,
        atol=1e-12,
    )
    assert 0.0 < recorded_propensity <= 1.0


def test_uniform_mixture_gives_every_slate_positive_support():
    config = SimConfig()
    world = generate_world(config, n_items=20, n_users=5)
    context = build_context(
        world,
        config,
        M=5,
        rng=np.random.default_rng(2),
    )

    for local_order in itertools.permutations(range(5), 2):
        propensity = slate_propensity(
            context.R[list(local_order)],
            context,
            K=2,
            epsilon=config.epsilon,
            temperature=config.temperature,
        )
        assert propensity > 0.0
