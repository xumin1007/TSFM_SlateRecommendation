import numpy as np

from slatesim.config import SimConfig
from slatesim.demand import (
    TemporalDemandConfig,
    simulate_temporal_demand,
)
from slatesim.validation.level2 import (
    run_response_calibration,
)
from slatesim.world import generate_world


def test_formal_response_calibration_passes_frozen_gates():
    config = SimConfig(
        item_base_logmean=3.6032697701768943,
        item_base_logsd=1.1942824971614399,
        price_logmean=3.3872518444290876,
        price_logsd=0.8722292873536105,
        alpha=0.35,
        beta=1.0,
        click_intercept=-4.0,
        response_temperature=1.0,
        reward_regime="gmv",
    )
    world = generate_world(
        config,
        n_items=200,
        n_users=300,
    )
    panel = simulate_temporal_demand(
        world,
        TemporalDemandConfig(),
        np.random.default_rng(12345),
    )

    report = run_response_calibration(
        world,
        config,
        panel,
        n_contexts=2_000,
        seed=12345,
    )

    assert all(report["checks"].values()), report
