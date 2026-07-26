import numpy as np
from slatesim.config import SimConfig
from slatesim.demand import (
    TemporalDemandConfig,
    simulate_temporal_demand,
    temporal_demand_summary,
    latent_demand,
)
from slatesim.world import generate_world


def test_demand_positive():
    c = SimConfig(); w = generate_world(c, 40, 10)
    d = latent_demand(w, c, np.random.default_rng(0))
    assert d.shape == (40,) and bool((d > 0).all())


def test_demand_tracks_base():
    c = SimConfig(); w = generate_world(c, 500, 5)
    logd = np.log(latent_demand(w, c, np.random.default_rng(1)))
    assert np.corrcoef(logd, w.item_base_demand)[0, 1] > 0.8


def test_temporal_demand_is_reproducible_and_intermittent():
    sim = SimConfig(
        item_base_logmean=3.6,
        item_base_logsd=1.2,
    )
    world = generate_world(sim, 80, 20)
    config = TemporalDemandConfig(
        periods=60,
        burn_in=20,
    )

    first = simulate_temporal_demand(
        world,
        config,
        np.random.default_rng(5),
    )
    second = simulate_temporal_demand(
        world,
        config,
        np.random.default_rng(5),
    )

    assert first.demand.shape == (60, 80)
    assert first.promotion.shape == (60, 80)
    assert np.array_equal(first.demand, second.demand)
    assert bool((first.demand >= 0.0).all())
    zero_fraction = np.mean(first.demand == 0.0)
    assert 0.005 < zero_fraction < 0.10


def test_temporal_demand_summary_detects_promotion_uplift():
    sim = SimConfig(
        item_base_logmean=3.6,
        item_base_logsd=1.2,
    )
    world = generate_world(sim, 100, 20)
    panel = simulate_temporal_demand(
        world,
        TemporalDemandConfig(
            periods=100,
            burn_in=52,
        ),
        np.random.default_rng(7),
    )

    summary = temporal_demand_summary(
        panel,
        world,
    )

    assert summary["promotion_uplift"] > 1.3
    assert 0.1 < summary[
        "median_lag1_autocorrelation"
    ] < 0.8
