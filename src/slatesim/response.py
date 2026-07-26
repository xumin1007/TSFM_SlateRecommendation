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
):
    """Return item utility before examination is applied."""
    slate = np.asarray(slate)
    return (
        alpha * log_demand[slate]
        + beta * pref_row[slate]
        + slate_gamma(world, slate, gamma0, K)
    )


def _buy_probability_given_click(world, slate, utilities, config):
    prices = world.prices[np.asarray(slate)]
    return expit(
        utilities
        - config.lambda_u * np.log(prices)
        - config.tau_buy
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
    utilities = slate_utilities(
        world,
        slate,
        log_demand,
        pref_row,
        gamma0,
        len(slate),
        config.alpha,
        config.beta,
    )
    click_probability = np.asarray(e) * expit(utilities)
    if regime == "click":
        return float(click_probability.sum())
    if regime == "gmv":
        purchase_probability = (
            click_probability
            * _buy_probability_given_click(
                world,
                slate,
                utilities,
                config,
            )
        )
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
    utilities = slate_utilities(
        world,
        slate,
        log_demand,
        pref_row,
        gamma0,
        len(slate),
        config.alpha,
        config.beta,
    )
    examined = rng.random(len(slate)) < np.asarray(e)
    clicked = (
        examined
        & (rng.random(len(slate)) < expit(utilities))
    )
    purchased = (
        clicked
        & (
            rng.random(len(slate))
            < _buy_probability_given_click(
                world,
                slate,
                utilities,
                config,
            )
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
