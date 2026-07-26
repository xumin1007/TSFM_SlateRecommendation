from dataclasses import replace

import numpy as np
import pytest

from slatesim.config import SimConfig
from slatesim.environment import Environment
from slatesim.ope import (
    cross_fitted_dr,
    dr_from_arrays,
    dr_from_predictions,
    importance_weights,
    ips_from_arrays,
    ips,
    snips_from_arrays,
    snips,
)
from slatesim.policies import (
    LoggingPolicy,
    TopKByScore,
    UniformPolicy,
)
from slatesim.world import generate_world


def make_logged_data(n=300):
    config = SimConfig()
    world = generate_world(
        config,
        n_items=200,
        n_users=40,
    )
    environment = Environment(
        world,
        config,
        M=20,
        K=3,
    )
    records = environment.generate_dataset(
        n=n,
        seed_stream="ope-test",
    )
    return environment, records


def test_pi_equals_mu_weights_are_one_and_ips_is_logged_mean():
    environment, records = make_logged_data()
    target = LoggingPolicy(
        environment.config,
        environment.K,
    )

    weights = importance_weights(records, target)
    estimate = ips(records, target)

    assert np.allclose(weights, 1.0)
    assert np.isclose(
        estimate.value,
        np.mean([record.reward for record in records]),
    )


def test_snips_matches_weighted_ratio_and_reports_diagnostics():
    environment, records = make_logged_data()
    target = UniformPolicy(environment.K)
    weights = importance_weights(records, target)
    rewards = np.asarray(
        [record.reward for record in records]
    )

    estimate = snips(records, target)

    assert np.isclose(
        estimate.value,
        np.sum(weights * rewards) / np.sum(weights),
    )
    assert 0 < estimate.weights.ess <= len(records)
    assert set(estimate.weights.quantiles) == {
        0.5,
        0.9,
        0.95,
        0.99,
        0.999,
    }


def test_dr_matches_supplied_prediction_formula():
    environment, records = make_logged_data(n=80)
    target = LoggingPolicy(
        environment.config,
        environment.K,
    )
    q_logged = np.linspace(0.1, 0.9, len(records))
    q_target = np.linspace(0.2, 1.0, len(records))
    rewards = np.asarray(
        [record.reward for record in records]
    )
    weights = importance_weights(records, target)

    estimate = dr_from_predictions(
        records,
        target,
        q_logged=q_logged,
        q_target=q_target,
    )

    expected = np.mean(
        q_target
        + weights * (rewards - q_logged)
    )
    assert np.isclose(estimate.value, expected)


def test_cross_fitted_dr_is_reproducible():
    environment, records = make_logged_data(n=120)
    target = TopKByScore(environment.K)

    first = cross_fitted_dr(records, target)
    second = cross_fitted_dr(records, target)

    assert np.isfinite(first.value)
    assert first == second


def test_invalid_logging_propensity_fails_explicitly():
    environment, records = make_logged_data(n=10)
    records[0] = replace(
        records[0],
        propensity=0.0,
    )

    with pytest.raises(
        ValueError,
        match="logging propensities",
    ):
        ips(
            records,
            LoggingPolicy(
                environment.config,
                environment.K,
            ),
        )


def test_array_estimators_share_the_scalar_formulas():
    rewards = np.asarray([0.0, 1.0, 1.0])
    behavior_probability = np.asarray(
        [0.5, 0.25, 0.5]
    )
    target_probability = np.asarray(
        [0.25, 0.5, 0.5]
    )
    q_logged = np.asarray([0.2, 0.4, 0.7])
    q_target = np.asarray([0.3, 0.5, 0.8])
    weights = target_probability / behavior_probability

    ips_estimate = ips_from_arrays(
        rewards,
        behavior_probability,
        target_probability,
    )
    snips_estimate = snips_from_arrays(
        rewards,
        behavior_probability,
        target_probability,
    )
    dr_estimate = dr_from_arrays(
        rewards,
        behavior_probability,
        target_probability,
        q_logged,
        q_target,
    )

    assert np.isclose(
        ips_estimate.value,
        np.mean(weights * rewards),
    )
    assert np.isclose(
        snips_estimate.value,
        np.sum(weights * rewards) / np.sum(weights),
    )
    assert np.isclose(
        dr_estimate.value,
        np.mean(
            q_target
            + weights * (rewards - q_logged)
        ),
    )
