from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .world import World
from .config import SimConfig


def latent_demand(world: World, config: SimConfig, rng: np.random.Generator) -> np.ndarray:
    """Exposure-free potential demand d_i>0 (log-normal around base a_i, sd=config.sigma_d)."""
    log_d = world.item_base_demand + rng.standard_normal(world.item_base_demand.shape) * config.sigma_d
    return np.exp(log_d)


@dataclass(frozen=True)
class TemporalDemandConfig:
    periods: int = 100
    burn_in: int = 20
    rho_d: float = 0.2693943762714916
    rho_category: float = 0.3775996506772791
    category_innovation_sd: float = 0.16398696881807637
    item_innovation_sd: float = 0.35090652852717985
    seasonal_period: int = 7
    seasonal_amplitude_min: float = 0.10679788326248366
    seasonal_amplitude_max: float = 0.2660534235055503
    promotion_probability: float = 0.10000343064942194
    promotion_log_uplift: float = float(
        0.4749021412804035
    )
    inactive_probability: float = 0.085646748392062
    inactive_logit_sd: float = 0.75


@dataclass(frozen=True)
class TemporalDemandPanel:
    log_intensity: np.ndarray
    demand: np.ndarray
    promotion: np.ndarray
    inactive: np.ndarray
    category_shock: np.ndarray
    seasonal_amplitude: np.ndarray
    seasonal_phase: np.ndarray


def _validate_temporal_config(
    config: TemporalDemandConfig,
) -> None:
    if config.periods < 2 or config.burn_in < 0:
        raise ValueError(
            "periods must exceed one and burn_in be nonnegative"
        )
    if not 0.0 <= config.rho_d < 1.0:
        raise ValueError("rho_d must be in [0, 1)")
    if not 0.0 <= config.rho_category < 1.0:
        raise ValueError(
            "rho_category must be in [0, 1)"
        )
    if not 0.0 < config.inactive_probability < 1.0:
        raise ValueError(
            "inactive_probability must be in (0, 1)"
        )
    if not 0.0 <= config.promotion_probability <= 1.0:
        raise ValueError(
            "promotion_probability must be in [0, 1]"
        )
    if (
        config.seasonal_period < 2
        or config.seasonal_amplitude_min < 0.0
        or config.seasonal_amplitude_max
        < config.seasonal_amplitude_min
    ):
        raise ValueError(
            "invalid seasonal configuration"
        )


def simulate_temporal_demand(
    world: World,
    config: TemporalDemandConfig,
    rng: np.random.Generator,
) -> TemporalDemandPanel:
    _validate_temporal_config(config)
    n_items = world.item_base_demand.size
    n_categories = world.category_complement.shape[0]
    total_periods = config.periods + config.burn_in
    category = world.item_category

    amplitudes = rng.uniform(
        config.seasonal_amplitude_min,
        config.seasonal_amplitude_max,
        size=n_categories,
    )
    phases = rng.uniform(
        0.0,
        2.0 * np.pi,
        size=n_categories,
    )
    inactive_probability = expit(
        logit(config.inactive_probability)
        + rng.normal(
            0.0,
            config.inactive_logit_sd,
            size=n_items,
        )
    )

    log_intensity = np.empty(
        (total_periods, n_items),
        dtype=float,
    )
    promotion = (
        rng.random((total_periods, n_items))
        < config.promotion_probability
    )
    inactive = (
        rng.random((total_periods, n_items))
        < inactive_probability
    )
    category_shock = np.empty(
        (total_periods, n_categories),
        dtype=float,
    )
    previous_intensity = (
        world.item_base_demand.copy()
    )
    previous_category = np.zeros(
        n_categories,
        dtype=float,
    )
    for time_index in range(total_periods):
        current_category = (
            config.rho_category * previous_category
            + rng.normal(
                0.0,
                config.category_innovation_sd,
                size=n_categories,
            )
        )
        seasonal = amplitudes * np.sin(
            2.0
            * np.pi
            * time_index
            / config.seasonal_period
            + phases
        )
        current_intensity = (
            world.item_base_demand
            + config.rho_d
            * (
                previous_intensity
                - world.item_base_demand
            )
            + seasonal[category]
            + config.promotion_log_uplift
            * promotion[time_index]
            + current_category[category]
            + rng.normal(
                0.0,
                config.item_innovation_sd,
                size=n_items,
            )
        )
        category_shock[time_index] = current_category
        log_intensity[time_index] = current_intensity
        previous_category = current_category
        previous_intensity = current_intensity

    retained = slice(config.burn_in, None)
    retained_intensity = log_intensity[retained]
    retained_inactive = inactive[retained]
    demand = np.where(
        retained_inactive,
        0.0,
        np.exp(retained_intensity),
    )
    return TemporalDemandPanel(
        log_intensity=retained_intensity,
        demand=demand,
        promotion=promotion[retained],
        inactive=retained_inactive,
        category_shock=category_shock[retained],
        seasonal_amplitude=amplitudes,
        seasonal_phase=phases,
    )


def _median_item_autocorrelation(
    values: np.ndarray,
    lag: int,
) -> float:
    correlations = []
    for item in range(values.shape[1]):
        left = values[:-lag, item]
        right = values[lag:, item]
        if left.std() == 0.0 or right.std() == 0.0:
            continue
        correlations.append(
            np.corrcoef(left, right)[0, 1]
        )
    return float(np.nanmedian(correlations))


def _within_category_correlation(
    demand: np.ndarray,
    categories: np.ndarray,
) -> float:
    transformed = np.log1p(demand)
    transformed = (
        transformed - transformed.mean(axis=0)
    )
    correlations = []
    for category in np.unique(categories):
        members = np.flatnonzero(
            categories == category
        )
        if members.size < 2:
            continue
        matrix = np.corrcoef(
            transformed[:, members],
            rowvar=False,
        )
        upper = matrix[
            np.triu_indices(members.size, k=1)
        ]
        correlations.extend(
            upper[np.isfinite(upper)].tolist()
        )
    return float(np.mean(correlations))


def temporal_demand_summary(
    panel: TemporalDemandPanel,
    world: World,
) -> dict:
    demand = np.asarray(panel.demand, dtype=float)
    item_means = demand.mean(axis=0)
    positive_item_means = np.maximum(
        item_means,
        np.finfo(float).tiny,
    )
    promoted = panel.promotion
    promotion_mean = float(demand[promoted].mean())
    regular_mean = float(demand[~promoted].mean())
    return {
        "periods": int(demand.shape[0]),
        "n_items": int(demand.shape[1]),
        "zero_fraction": float(
            np.mean(demand == 0.0)
        ),
        "item_mean_log_mean": float(
            np.log(positive_item_means).mean()
        ),
        "item_mean_log_sd": float(
            np.log(positive_item_means).std(ddof=1)
        ),
        "item_mean_median": float(
            np.median(item_means)
        ),
        "item_mean_minimum": float(item_means.min()),
        "item_mean_maximum": float(item_means.max()),
        "median_lag1_autocorrelation": (
            _median_item_autocorrelation(
                demand,
                1,
            )
        ),
        "median_lag4_autocorrelation": (
            _median_item_autocorrelation(
                demand,
                4,
            )
        ),
        "promotion_uplift": (
            promotion_mean / regular_mean
        ),
        "within_category_correlation": (
            _within_category_correlation(
                demand,
                world.item_category,
            )
        ),
    }


def level2_demand_checks(summary: dict) -> dict[str, bool]:
    return {
        "item_scale_log_mean": (
            3.0
            <= summary["item_mean_log_mean"]
            <= 4.2
        ),
        "item_scale_log_sd": (
            0.8
            <= summary["item_mean_log_sd"]
            <= 1.6
        ),
        "zero_fraction": (
            0.0 <= summary["zero_fraction"] <= 0.10
        ),
        "lag1_autocorrelation": (
            0.20
            <= summary[
                "median_lag1_autocorrelation"
            ]
            <= 0.65
        ),
        "lag4_autocorrelation": (
            -0.05
            <= summary[
                "median_lag4_autocorrelation"
            ]
            <= 0.35
        ),
        "promotion_uplift": (
            1.5 <= summary["promotion_uplift"] <= 3.0
        ),
        "within_category_correlation": (
            0.0
            <= summary["within_category_correlation"]
            <= 0.20
        ),
    }
