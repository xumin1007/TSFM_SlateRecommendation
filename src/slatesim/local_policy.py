from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t

from .ope import weight_diagnostics


@dataclass(frozen=True)
class LocalPolicyGate:
    minimum_ess_fraction: float = 0.20
    maximum_weight_mean_error: float = 0.05
    maximum_weight: float = 100.0
    maximum_weight_q999: float = 10.0
    maximum_js: float = 0.02
    maximum_total_variation: float = 0.10


def empirical_policy_distance(
    weights: np.ndarray,
) -> dict[str, float]:
    """Estimate policy distance from logger-sampled ratios.

    Divergences use self-normalized ratios. The raw first-moment
    error is returned separately because a large E_mu[w]-1 is direct
    evidence of propensity/policy-model incompatibility.
    """
    values = np.asarray(weights, dtype=float)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or (values < 0.0).any()
    ):
        raise ValueError(
            "weights must be finite, nonnegative, and one-dimensional"
        )
    mean_weight = float(values.mean())
    if mean_weight <= 0.0:
        raise ValueError("mean importance weight must be positive")
    normalized = values / mean_weight
    positive = normalized > 0.0
    kl_terms = np.zeros_like(normalized)
    kl_terms[positive] = (
        normalized[positive]
        * np.log(normalized[positive])
    )
    mixture_ratio = 0.5 * (1.0 + normalized)
    js_first = np.zeros_like(normalized)
    js_first[positive] = (
        normalized[positive]
        * np.log(
            normalized[positive]
            / mixture_ratio[positive]
        )
    )
    js_second = np.log(1.0 / mixture_ratio)
    diagnostics = weight_diagnostics(values)
    return {
        "mean_weight": mean_weight,
        "weight_mean_error": abs(mean_weight - 1.0),
        "ess": diagnostics.ess,
        "ess_fraction": diagnostics.ess / values.size,
        "nonzero_weight_fraction": (
            diagnostics.nonzero_fraction
        ),
        "maximum_weight": diagnostics.maximum,
        "weight_q50": diagnostics.quantiles[0.5],
        "weight_q90": diagnostics.quantiles[0.9],
        "weight_q95": diagnostics.quantiles[0.95],
        "weight_q99": diagnostics.quantiles[0.99],
        "weight_q999": diagnostics.quantiles[0.999],
        "self_normalized_kl": float(kl_terms.mean()),
        "self_normalized_js": float(
            0.5 * np.mean(js_first + js_second)
        ),
        "self_normalized_total_variation": float(
            0.5 * np.mean(np.abs(normalized - 1.0))
        ),
        "self_normalized_chi_square": float(
            np.mean(np.square(normalized - 1.0))
        ),
    }


def local_policy_gate(
    metrics: dict[str, float],
    gate: LocalPolicyGate | None = None,
) -> tuple[bool, list[str]]:
    selected = LocalPolicyGate() if gate is None else gate
    checks = {
        "ess_fraction": (
            metrics["ess_fraction"]
            >= selected.minimum_ess_fraction
        ),
        "weight_mean": (
            metrics["weight_mean_error"]
            <= selected.maximum_weight_mean_error
        ),
        "maximum_weight": (
            metrics["maximum_weight"]
            <= selected.maximum_weight
        ),
        "weight_q999": (
            metrics["weight_q999"]
            <= selected.maximum_weight_q999
        ),
        "js": (
            metrics["self_normalized_js"]
            <= selected.maximum_js
        ),
        "total_variation": (
            metrics["self_normalized_total_variation"]
            <= selected.maximum_total_variation
        ),
    }
    failures = [
        name for name, passed in checks.items() if not passed
    ]
    return not failures, failures


def cluster_robust_standard_error(
    influence: np.ndarray,
    clusters: np.ndarray,
) -> float:
    values = np.asarray(influence, dtype=float)
    group = np.asarray(clusters)
    if (
        values.ndim != 1
        or group.shape != values.shape
        or values.size == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid influence values or clusters")
    unique = np.unique(group)
    if unique.size < 2:
        raise ValueError(
            "cluster standard error needs two clusters"
        )
    centered = values - values.mean()
    sums = np.asarray(
        [centered[group == key].sum() for key in unique]
    )
    variance = (
        unique.size
        / (unique.size - 1.0)
        * np.square(sums).sum()
        / (values.size**2)
    )
    return float(np.sqrt(max(variance, 0.0)))


def _cluster_bootstrap_intervals(
    rewards: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray,
    repetitions: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    unique, inverse = np.unique(
        clusters,
        return_inverse=True,
    )
    group_count = unique.size
    if group_count < 2:
        raise ValueError(
            "cluster bootstrap needs two clusters"
        )
    counts = np.bincount(inverse).astype(float)
    reward_sum = np.bincount(
        inverse,
        weights=rewards,
    )
    weighted_reward_sum = np.bincount(
        inverse,
        weights=weights * rewards,
    )
    weight_sum = np.bincount(
        inverse,
        weights=weights,
    )
    delta_ips_sum = np.bincount(
        inverse,
        weights=(weights - 1.0) * rewards,
    )
    rng = np.random.default_rng(seed)
    ips = np.empty(repetitions, dtype=float)
    snips = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        selected = rng.integers(
            0,
            group_count,
            size=group_count,
        )
        n = counts[selected].sum()
        ips[repetition] = (
            delta_ips_sum[selected].sum() / n
        )
        logger = reward_sum[selected].sum() / n
        target = (
            weighted_reward_sum[selected].sum()
            / weight_sum[selected].sum()
        )
        snips[repetition] = target - logger
    return {
        "Delta-IPS": tuple(
            np.quantile(ips, (0.025, 0.975)).tolist()
        ),
        "Delta-SNIPS": tuple(
            np.quantile(snips, (0.025, 0.975)).tolist()
        ),
    }


def paired_incremental_estimates(
    rewards: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray,
    bootstrap_repetitions: int = 2_000,
    bootstrap_seed: int = 12345,
) -> list[dict]:
    reward = np.asarray(rewards, dtype=float)
    ratio = np.asarray(weights, dtype=float)
    group = np.asarray(clusters)
    if (
        reward.ndim != 1
        or ratio.shape != reward.shape
        or group.shape != reward.shape
        or not np.isfinite(reward).all()
        or not np.isfinite(ratio).all()
        or (ratio < 0.0).any()
    ):
        raise ValueError("invalid local-policy arrays")
    logger_value = float(reward.mean())
    delta_ips_scores = (ratio - 1.0) * reward
    delta_ips = float(delta_ips_scores.mean())
    target_snips = float(
        np.sum(ratio * reward) / np.sum(ratio)
    )
    delta_snips = target_snips - logger_value
    snips_influence = (
        ratio
        / float(ratio.mean())
        * (reward - target_snips)
        - (reward - logger_value)
    )
    bootstrap = _cluster_bootstrap_intervals(
        reward,
        ratio,
        group,
        bootstrap_repetitions,
        bootstrap_seed,
    )
    specifications = (
        (
            "Delta-IPS",
            delta_ips,
            delta_ips_scores - delta_ips,
        ),
        (
            "Delta-SNIPS",
            delta_snips,
            snips_influence,
        ),
    )
    rows = []
    cluster_degrees_of_freedom = (
        np.unique(group).size - 1
    )
    cluster_critical_value = float(
        student_t.ppf(
            0.975,
            cluster_degrees_of_freedom,
        )
    )
    for estimator, estimate, influence in specifications:
        iid_standard_error = float(
            influence.std(ddof=1)
            / np.sqrt(influence.size)
        )
        cluster_standard_error = (
            cluster_robust_standard_error(
                influence,
                group,
            )
        )
        cluster_low = (
            estimate
            - cluster_critical_value
            * cluster_standard_error
        )
        cluster_high = (
            estimate
            + cluster_critical_value
            * cluster_standard_error
        )
        bootstrap_low, bootstrap_high = bootstrap[
            estimator
        ]
        rows.append(
            {
                "estimator": estimator,
                "estimate_incremental_gmv": estimate,
                "iid_standard_error": iid_standard_error,
                "cluster_standard_error": (
                    cluster_standard_error
                ),
                "cluster_degrees_of_freedom": (
                    cluster_degrees_of_freedom
                ),
                "cluster_critical_value": (
                    cluster_critical_value
                ),
                "cluster_ci_low": cluster_low,
                "cluster_ci_high": cluster_high,
                "bootstrap_ci_low": bootstrap_low,
                "bootstrap_ci_high": bootstrap_high,
                "minimum_detectable_positive_gain": (
                    cluster_critical_value
                    * cluster_standard_error
                ),
                "positive_cluster_lcb": cluster_low > 0.0,
                "positive_bootstrap_lcb": (
                    bootstrap_low > 0.0
                ),
            }
        )
    return rows
