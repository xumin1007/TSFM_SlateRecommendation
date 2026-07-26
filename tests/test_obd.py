import numpy as np
import pandas as pd

from slatesim.obd import (
    audit_campaign,
    cross_fitted_obd_dr,
)


def test_obd_audit_recovers_uniform_target_and_ranges():
    behavior = pd.DataFrame(
        {
            "item_id": [0, 1, 2, 3],
            "position": [1, 2, 3, 1],
            "click": [0, 1, 0, 1],
            "propensity_score": [
                0.1,
                0.2,
                0.3,
                0.4,
            ],
        }
    )
    reference = pd.DataFrame(
        {
            "item_id": [0, 1, 2, 3],
            "position": [1, 2, 3, 1],
            "click": [0, 0, 1, 1],
            "propensity_score": [0.25] * 4,
        }
    )

    audit = audit_campaign(
        behavior,
        reference,
        campaign="fixture",
    )

    assert audit["n_actions"] == 4
    assert np.isclose(
        audit["target_probability"],
        0.25,
    )
    assert audit["behavior_rows"] == 4
    assert audit["reference_rows"] == 4


def test_obd_cross_fitted_dr_is_reproducible():
    random = np.random.default_rng(7)
    n = 300
    actions = random.integers(0, 4, size=n)
    positions = random.integers(1, 4, size=n)
    rewards = (
        (actions == 0)
        | ((positions == 1) & (actions == 1))
    ).astype(float)
    behavior_probability = np.full(n, 0.25)
    target_probability = np.full(n, 0.25)

    first = cross_fitted_obd_dr(
        actions,
        positions,
        rewards,
        behavior_probability,
        target_probability,
        n_actions=4,
    )
    second = cross_fitted_obd_dr(
        actions,
        positions,
        rewards,
        behavior_probability,
        target_probability,
        n_actions=4,
    )

    assert np.isfinite(first.value)
    assert first == second
