from __future__ import annotations

import numpy as np
from scipy.special import expit

from .interaction import slate_gamma


def slate_utilities(
    world,
    slate,
    log_demand,
    pref_row,
    gamma0,
    K,
    alpha,
    beta,
    intercept=0.0,
    temperature=1.0,
):
    """Return item utility before examination is applied."""
    if temperature <= 0.0:
        raise ValueError(
            "response temperature must be positive"
        )
    slate = np.asarray(slate)
    return (
        (
            alpha * log_demand[slate]
            + beta * pref_row[slate]
            + slate_gamma(
                world,
                slate,
                gamma0,
                K,
            )
            + intercept
        )
        / temperature
    )


def _buy_probability_given_click(world, slate, utilities, config):
    prices = world.prices[np.asarray(slate)]
    return expit(
        utilities
        - config.lambda_u * np.log(prices)
        - config.tau_buy
    )


def response_probabilities(
    world,
    slate,
    log_demand,
    pref_row,
    e,
    config,
    gamma0,
):
    slate = np.asarray(slate)
    utilities = slate_utilities(
        world,
        slate,
        log_demand,
        pref_row,
        gamma0,
        len(slate),
        config.alpha,
        config.beta,
        config.click_intercept,
        config.response_temperature,
    )
    attraction_probability = expit(utilities)
    click_probability = (
        np.asarray(e) * attraction_probability
    )
    buy_given_click = _buy_probability_given_click(
        world,
        slate,
        utilities,
        config,
    )
    purchase_probability = (
        click_probability * buy_given_click
    )
    return (
        click_probability,
        purchase_probability,
        attraction_probability,
        buy_given_click,
    )


def expected_reward(
    world,
    slate,
    log_demand,
    pref_row,
    e,
    config,
    gamma0,
    regime,
):
    """Return q(S, x), the conditional mean reward without outcome noise."""
    slate = np.asarray(slate)
    (
        click_probability,
        purchase_probability,
        _,
        _,
    ) = response_probabilities(
        world,
        slate,
        log_demand,
        pref_row,
        e,
        config,
        gamma0,
    )
    if regime == "click":
        return float(click_probability.sum())
    if regime == "gmv":
        return float(
            (
                world.prices[slate]
                * purchase_probability
            ).sum()
        )
    raise ValueError(f"unknown reward regime: {regime}")


def sample_outcomes(
    world,
    slate,
    log_demand,
    pref_row,
    e,
    config,
    gamma0,
    rng,
):
    """Sample examination, clicks, and purchases for an ordered slate."""
    slate = np.asarray(slate)
    (
        click_probability,
        _,
        _,
        buy_given_click,
    ) = response_probabilities(
        world,
        slate,
        log_demand,
        pref_row,
        e,
        config,
        gamma0,
    )
    clicked = (
        rng.random(len(slate)) < click_probability
    )
    purchased = (
        clicked
        & (
            rng.random(len(slate))
            < buy_given_click
        )
    )
    return clicked.astype(int), purchased.astype(int)


def reward_from_outcomes(
    world,
    slate,
    clicks,
    purchases,
    regime,
):
    """Map sampled outcomes to the configured observable reward."""
    if regime == "click":
        return float(np.asarray(clicks).sum())
    if regime == "gmv":
        return float(
            (
                world.prices[np.asarray(slate)]
                * np.asarray(purchases)
            ).sum()
        )
    raise ValueError(f"unknown reward regime: {regime}")
