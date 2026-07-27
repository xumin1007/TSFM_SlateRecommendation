import numpy as np
import pandas as pd
import pytest

from slatesim.context import build_context_from_state
from slatesim.e2 import (
    calibrated_prediction_ladder,
    panel_wmape,
)
from slatesim.formal import (
    build_formal_world_and_panel,
    formal_sim_config,
)
from slatesim.e2_experiment import _aggregate_e2


def test_prediction_ladder_hits_frozen_wmape_targets():
    truth = np.arange(1.0, 401.0).reshape(20, 20)

    ladder, diagnostics = calibrated_prediction_ladder(
        truth,
        {
            "lower_error": 0.52,
            "higher_error": 0.69,
        },
        seed=7,
    )

    np.testing.assert_allclose(
        panel_wmape(
            truth,
            ladder["lower_error"],
        ),
        0.52,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        diagnostics["higher_error"]["wmape"],
        0.69,
        atol=1e-6,
    )


def test_policy_prediction_changes_do_not_change_truth_context():
    config = formal_sim_config()
    world, panel, _ = build_formal_world_and_panel(
        config
    )
    low = build_context_from_state(
        world,
        config,
        M=20,
        rng=np.random.default_rng(4),
        demand=panel.demand[0],
        prediction=np.ones(
            world.item_base_demand.size
        ),
    )
    high = build_context_from_state(
        world,
        config,
        M=20,
        rng=np.random.default_rng(4),
        demand=panel.demand[0],
        prediction=np.arange(
            world.item_base_demand.size
        ),
    )

    assert np.array_equal(low.R, high.R)
    assert np.allclose(
        low.log_demand,
        high.log_demand,
    )
    assert np.allclose(low.scores, high.scores)
    assert not np.allclose(
        low.policy_scores,
        high.policy_scores,
    )


def test_e2_aggregation_does_not_split_varying_seed_metrics():
    rows = []
    for seed, r2 in ((1, 0.2), (2, 0.4)):
        rows.append(
            {
                "evidence_source": "test",
                "demand_model": "model",
                "lane": "lane",
                "training_mode": "mode",
                "prediction_wmape": 0.5,
                "prediction_r2": r2,
                "prediction_mae": 1.0 + seed,
                "policy": "Top-K",
                "gamma0": 0.0,
                "M": 20,
                "K": 3,
                "epsilon": 0.1,
                "alpha": 0.35,
                "response_temperature": 1.0,
                "oracle_certificate": "exhaustive",
                "rollout_value": 1.0 + seed,
                "rollout_standard_error": 0.1,
                "uplift_vs_logger": 0.2,
                "relative_uplift_vs_logger": 0.1,
                "exact_regret_M": 0.3,
                "advantage_over_topk": 0.0,
                "interaction_change": 0.0,
                "n_contexts": 200,
            }
        )

    result = _aggregate_e2(pd.DataFrame(rows))

    assert len(result) == 1
    assert result.loc[0, "n_seeds"] == 2
    assert result.loc[
        0,
        "prediction_r2",
    ] == pytest.approx(0.3)
