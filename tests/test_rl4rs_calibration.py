from dataclasses import asdict

import numpy as np

from slatesim.rl4rs import (
    RL4RSItemInfo,
    RL4RSResponsePanel,
)
from slatesim.rl4rs_calibration import (
    estimate_rl4rs_calibration,
    temporal_config_from_rl4rs,
)


def test_rl4rs_calibration_retains_all_temporal_mechanisms() -> None:
    rng = np.random.default_rng(123)
    periods = 48
    n_items = 20
    exposures = np.full((periods, n_items), 50)
    time = np.arange(periods)[:, None]
    probability = np.clip(
        0.12
        + 0.04 * np.sin(2 * np.pi * time / 6)
        + rng.normal(0, 0.01, (periods, n_items)),
        0.01,
        0.5,
    )
    purchases = rng.binomial(exposures, probability)
    panel = RL4RSResponsePanel(
        bin_start=np.arange(periods) * 14_400,
        item_ids=np.arange(1, n_items + 1),
        exposures=exposures,
        purchases=purchases,
        revenue=purchases.astype(float),
        bin_seconds=14_400,
    )
    info = RL4RSItemInfo(
        item_ids=np.arange(1, n_items + 1),
        item_vectors=rng.normal(size=(n_items, 40)),
        prices=np.exp(rng.normal(size=n_items)),
        locations=np.resize((1, 2, 3), n_items),
        special=np.zeros(n_items, dtype=int),
    )

    calibration = estimate_rl4rs_calibration(
        panel,
        info,
        training_end=38,
        n_categories=5,
    )
    temporal = temporal_config_from_rl4rs(calibration)
    serialized = asdict(temporal)

    assert 0 <= serialized["rho_d"] < 1
    assert 0 <= serialized["rho_category"] < 1
    assert serialized["seasonal_period"] == 6
    assert serialized["promotion_probability"] > 0
    assert serialized["promotion_log_uplift"] > 0
    assert serialized["inactive_probability"] > 0
    assert "no verified promotion" in calibration[
        "promotion_evidence_boundary"
    ]
