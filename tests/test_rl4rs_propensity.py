import numpy as np

from slatesim.rl4rs import RL4RSItemInfo
from slatesim.rl4rs_propensity import (
    OfficialBehaviorWeights,
    masked_behavior_step_probabilities,
    official_layer_step_probabilities,
    official_behavior_logits,
)


def tiny_info() -> RL4RSItemInfo:
    return RL4RSItemInfo(
        item_ids=np.arange(1, 10),
        item_vectors=np.eye(9),
        prices=np.ones(9),
        locations=np.repeat((1, 2, 3), 3),
        special=np.zeros(9, dtype=int),
    )


def test_numpy_checkpoint_forward_matches_declared_shapes() -> None:
    rng = np.random.default_rng(4)
    weights = OfficialBehaviorWeights(
        sequence_embedding=rng.normal(size=(20, 2)),
        category_embedding=rng.normal(size=(20, 2)),
        hidden_kernel=rng.normal(size=(6, 3)),
        hidden_bias=rng.normal(size=3),
        output_kernel=rng.normal(size=(3, 10)),
        output_bias=rng.normal(size=10),
        keras_version="test",
        model_config="test",
    )
    logits = official_behavior_logits(
        [np.asarray([1, 2, 3]), np.asarray([4])],
        np.asarray(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 1],
                [2, 3, 4, 5, 6, 7, 8, 9, 1, 2],
            ]
        ),
        weights,
    )
    assert logits.shape == (2, 10)


def test_masked_probabilities_remove_previously_selected_items() -> None:
    logits = np.zeros((1, 10))
    slate = np.arange(1, 10)[None, :]
    probability = masked_behavior_step_probabilities(
        logits,
        slate,
        tiny_info(),
    )
    expected = np.asarray(
        [
            1 / 3,
            1 / 2,
            1,
            1 / 3,
            1 / 2,
            1,
            1 / 3,
            1 / 2,
            1,
        ]
    )
    assert np.allclose(probability[0], expected)


def test_official_layer_probability_keeps_layer_denominators() -> None:
    logits = np.zeros((1, 382))
    slate = np.asarray(
        [[1, 2, 3, 40, 41, 42, 148, 149, 150]]
    )
    probability = official_layer_step_probabilities(
        logits,
        slate,
    )
    assert np.allclose(probability[0, :3], 1 / 39)
    assert np.allclose(probability[0, 3:6], 1 / 108)
    assert np.allclose(probability[0, 6:], 1 / 234)
