import numpy as np
from scipy.special import expit

from slatesim.config import SimConfig
from slatesim.exposure import examination_probs
from slatesim.preference import preference_row
from slatesim.response import (
    expected_reward,
    reward_from_outcomes,
    sample_outcomes,
    slate_utilities,
)
from slatesim.world import generate_world


def test_utilities_have_no_position_intercept():
    config = SimConfig()
    world = generate_world(config, n_items=50, n_users=5)
    slate = np.array([0, 1, 2])

    utilities = slate_utilities(
        world,
        slate,
        log_demand=np.zeros(50),
        pref_row=np.zeros(50),
        gamma0=0.0,
        K=3,
        alpha=config.alpha,
        beta=config.beta,
    )

    assert utilities.shape == (3,)
    assert np.allclose(utilities, 0.0)


def test_utilities_apply_global_intercept_and_temperature():
    config = SimConfig()
    world = generate_world(
        config,
        n_items=20,
        n_users=4,
    )
    utilities = slate_utilities(
        world,
        np.array([0, 1, 2]),
        log_demand=np.zeros(20),
        pref_row=np.zeros(20),
        gamma0=0.0,
        K=3,
        alpha=0.0,
        beta=0.0,
        intercept=-2.0,
        temperature=2.0,
    )

    assert np.allclose(utilities, -1.0)


def test_expected_click_reward_is_additive_without_interactions():
    config = SimConfig()
    world = generate_world(config, n_items=80, n_users=5)
    slate = np.array([5, 9, 12])
    log_demand = world.item_base_demand
    preferences = preference_row(world, user=2)
    examination = examination_probs(K=3, rho_pos=config.rho_pos)

    expected_clicks = expected_reward(
        world,
        slate,
        log_demand,
        preferences,
        examination,
        config,
        gamma0=0.0,
        regime="click",
    )
    utilities = slate_utilities(
        world,
        slate,
        log_demand,
        preferences,
        gamma0=0.0,
        K=3,
        alpha=config.alpha,
        beta=config.beta,
    )

    assert np.isclose(
        expected_clicks,
        float((examination * expit(utilities)).sum()),
    )


def test_expected_gmv_uses_price_sensitive_purchase_probability():
    config = SimConfig()
    world = generate_world(config, n_items=40, n_users=5)
    slate = np.array([0, 1, 2])
    log_demand = world.item_base_demand
    preferences = preference_row(world, user=1)
    examination = examination_probs(K=3, rho_pos=config.rho_pos)
    utilities = slate_utilities(
        world,
        slate,
        log_demand,
        preferences,
        gamma0=0.0,
        K=3,
        alpha=config.alpha,
        beta=config.beta,
    )
    click_probability = examination * expit(utilities)
    buy_probability_given_click = expit(
        utilities
        - config.lambda_u * np.log(world.prices[slate])
        - config.tau_buy
    )

    expected_gmv = expected_reward(
        world,
        slate,
        log_demand,
        preferences,
        examination,
        config,
        gamma0=0.0,
        regime="gmv",
    )

    assert np.isclose(
        expected_gmv,
        float(
            (
                world.prices[slate]
                * click_probability
                * buy_probability_given_click
            ).sum()
        ),
    )


def test_zero_examination_gives_zero_clicks_and_purchases():
    config = SimConfig()
    world = generate_world(config, n_items=40, n_users=5)

    clicks, purchases = sample_outcomes(
        world,
        slate=np.array([0, 1, 2]),
        log_demand=world.item_base_demand,
        pref_row=np.zeros(40),
        e=np.zeros(3),
        config=config,
        gamma0=0.0,
        rng=np.random.default_rng(0),
    )

    assert clicks.sum() == 0
    assert purchases.sum() == 0


def test_observed_reward_matches_selected_reward_regime():
    config = SimConfig()
    world = generate_world(config, n_items=10, n_users=2)
    slate = np.array([0, 1, 2])
    clicks = np.array([1, 0, 1])
    purchases = np.array([0, 1, 1])

    assert reward_from_outcomes(
        world,
        slate,
        clicks,
        purchases,
        regime="click",
    ) == 2.0
    assert np.isclose(
        reward_from_outcomes(
            world,
            slate,
            clicks,
            purchases,
            regime="gmv",
        ),
        world.prices[1] + world.prices[2],
    )
