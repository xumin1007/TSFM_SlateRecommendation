from types import SimpleNamespace

import itertools
import numpy as np

from slatesim.context import RequestContext
from slatesim.interaction_policy import (
    InteractionSurrogate,
    LearnedInteractionPolicy,
    SequentialScorePolicy,
    fit_interaction_surrogate,
)
from slatesim.world import World


def _world() -> World:
    return World(
        item_category=np.array([0, 0, 1, 2]),
        item_factors=np.zeros((4, 2)),
        item_base_demand=np.zeros(4),
        prices=np.ones(4),
        user_segment=np.array([0]),
        user_factors=np.zeros((1, 2)),
        w_cat=np.zeros((1, 3)),
        category_complement=np.array(
            [
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, 0],
            ]
        ),
    )


def _context(scores) -> RequestContext:
    values = np.asarray(scores, dtype=float)
    return RequestContext(
        user=0,
        R=np.arange(4),
        log_demand=np.zeros(4),
        pref_row=np.zeros(4),
        scores=values,
        policy_scores=values,
    )


def test_learned_policy_can_trade_item_score_for_complementarity():
    world = _world()
    context = _context([10.0, 9.0, 8.0, 0.0])
    surrogate = InteractionSurrogate(
        intercept=0.0,
        base_coefficient=1.0,
        price_coefficient=0.0,
        pair_coefficient=10.0,
        oof_rmse=0.0,
        n_records=10,
    )

    slate = LearnedInteractionPolicy(
        world,
        K=2,
        surrogate=surrogate,
        rho_pos=0.7,
    ).sample(context)

    assert 0 in slate
    assert 2 in slate
    assert 1 not in slate


def test_interaction_surrogate_recovers_pair_signal():
    world = _world()
    context = _context([1.0, 0.8, 0.6, 0.4])
    records = []
    for slate in itertools.permutations(range(4), 2):
        slate_array = np.asarray(slate)
        same_category = (
            world.item_category[slate_array[0]]
            == world.item_category[slate_array[1]]
        )
        complement = bool(
            world.category_complement[
                world.item_category[slate_array[0]],
                world.item_category[slate_array[1]],
            ]
        )
        pair = 1.0 if complement else (
            -1.0 if same_category else 0.0
        )
        reward = (
            context.policy_scores[slate_array].sum()
            + 5.0 * pair
        )
        records.append(
            SimpleNamespace(
                ctx=context,
                slate=slate_array,
                reward=reward,
            )
        )

    fitted = fit_interaction_surrogate(
        world,
        records,
        K=2,
        rho_pos=1.0,
        n_folds=3,
        fold_seed=4,
    )

    assert fitted.pair_coefficient > 4.0


def test_sequential_interaction_policy_normalizes():
    world = _world()
    context = _context([1.0, 0.5, 0.0, -0.5])
    policy = SequentialScorePolicy(
        K=2,
        temperature=0.8,
        world=world,
        interaction_strength=0.5,
    )

    probability = sum(
        np.exp(
            policy.log_probability(
                np.asarray(slate),
                context,
            )
        )
        for slate in itertools.permutations(
            context.R,
            2,
        )
    )

    assert np.isclose(probability, 1.0)
