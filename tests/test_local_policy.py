import numpy as np

from slatesim.local_policy import (
    empirical_policy_distance,
    local_policy_gate,
    paired_incremental_estimates,
)


def test_identical_policy_has_unit_weights_and_zero_distance() -> None:
    weights = np.ones(12)
    metrics = empirical_policy_distance(weights)
    admissible, failures = local_policy_gate(metrics)

    assert np.isclose(metrics["mean_weight"], 1.0)
    assert np.isclose(metrics["ess_fraction"], 1.0)
    assert np.isclose(metrics["self_normalized_kl"], 0.0)
    assert np.isclose(metrics["self_normalized_js"], 0.0)
    assert np.isclose(
        metrics["self_normalized_total_variation"],
        0.0,
    )
    assert admissible
    assert failures == []


def test_local_policy_gate_rejects_poor_overlap() -> None:
    weights = np.asarray([0.0] * 99 + [100.0])
    metrics = empirical_policy_distance(weights)
    admissible, failures = local_policy_gate(metrics)

    assert not admissible
    assert "ess_fraction" in failures
    assert "weight_q999" in failures
    assert "js" in failures


def test_paired_estimators_are_zero_for_logger_policy() -> None:
    rewards = np.asarray([1.0, 3.0, 2.0, 4.0])
    weights = np.ones(4)
    clusters = np.asarray([0, 0, 1, 1])
    rows = paired_incremental_estimates(
        rewards,
        weights,
        clusters,
        bootstrap_repetitions=100,
    )

    assert {row["estimator"] for row in rows} == {
        "Delta-IPS",
        "Delta-SNIPS",
    }
    for row in rows:
        assert np.isclose(
            row["estimate_incremental_gmv"],
            0.0,
        )
        assert np.isclose(row["cluster_standard_error"], 0.0)
        assert row["cluster_degrees_of_freedom"] == 1
        assert row["cluster_critical_value"] > 1.96
        assert not row["positive_cluster_lcb"]
        assert not row["positive_bootstrap_lcb"]
