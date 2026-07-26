import itertools

import pytest

from slatesim.config import SimConfig
from slatesim.environment import Environment
from slatesim.oracle import OracleTooLargeError, oracle_M
from slatesim.response import expected_reward
from slatesim.world import generate_world


def test_oracle_matches_bruteforce_and_dominates():
    config = SimConfig()
    world = generate_world(
        config,
        n_items=60,
        n_users=10,
    )
    environment = Environment(
        world,
        config,
        M=6,
        K=2,
    )
    context = environment.make_eval_contexts(
        n=1,
        seed_stream="oracle",
    )[0]

    best_value, _, certificate = oracle_M(
        environment,
        context,
    )

    assert certificate == "exhaustive"
    for permutation in itertools.permutations(
        range(len(context.R)),
        environment.K,
    ):
        value = expected_reward(
            world,
            context.R[list(permutation)],
            context.log_demand,
            context.pref_row,
            environment.e,
            config,
            environment.gamma0,
            environment.regime,
        )
        assert value <= best_value + 1e-12


def test_oracle_raises_when_action_space_is_too_large():
    config = SimConfig(oracle_max_slates=100)
    world = generate_world(
        config,
        n_items=500,
        n_users=5,
    )
    environment = Environment(
        world,
        config,
        M=200,
        K=5,
    )
    context = environment.make_eval_contexts(
        n=1,
        seed_stream="too-large",
    )[0]

    with pytest.raises(
        OracleTooLargeError,
        match=r"P\(200,5\)=",
    ):
        oracle_M(environment, context)
