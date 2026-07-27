from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .demand import TemporalDemandConfig
from .rl4rs import RL4RSItemInfo, RL4RSResponsePanel
from .rl4rs_forecasting import infer_seasonal_period


def _lag_correlation(
    values: np.ndarray,
    lag: int,
) -> float:
    correlations = []
    for column in range(values.shape[1]):
        left = values[:-lag, column]
        right = values[lag:, column]
        if left.std() == 0.0 or right.std() == 0.0:
            continue
        value = np.corrcoef(left, right)[0, 1]
        if np.isfinite(value):
            correlations.append(float(value))
    return float(
        np.median(correlations)
        if correlations
        else 0.0
    )


def _seasonal_amplitudes(
    values: np.ndarray,
    period: int,
) -> np.ndarray:
    time = np.arange(values.shape[0])
    phase = 2.0 * np.pi * time / period
    design = np.column_stack(
        [
            np.ones(time.size),
            np.sin(phase),
            np.cos(phase),
        ]
    )
    coefficients = np.linalg.lstsq(
        design,
        values,
        rcond=None,
    )[0]
    return np.sqrt(
        np.square(coefficients[1])
        + np.square(coefficients[2])
    )


def estimate_rl4rs_calibration(
    panel: RL4RSResponsePanel,
    item_info: RL4RSItemInfo,
    training_end: int,
    n_categories: int = 20,
    random_seed: int = 12345,
) -> dict:
    """Estimate DGP summaries from the pre-test RL4RS panel only."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    purchases = np.asarray(
        panel.purchases[:training_end],
        dtype=float,
    )
    exposures = np.asarray(
        panel.exposures[:training_end],
        dtype=float,
    )
    if purchases.shape[0] < 8:
        raise ValueError(
            "RL4RS calibration needs at least eight periods"
        )
    observed = exposures > 0.0
    aggregate_rate = np.divide(
        purchases.sum(axis=0) + 0.5,
        exposures.sum(axis=0) + 1.0,
    )
    smoothed_rate = np.divide(
        purchases + 0.5,
        exposures + 1.0,
    )
    smoothed_rate = np.where(
        observed,
        smoothed_rate,
        aggregate_rate[None, :],
    )
    log_response = np.log(
        np.clip(smoothed_rate, 1e-8, 1.0)
    )
    seasonal_period = infer_seasonal_period(panel)
    seasonal_period = min(
        seasonal_period,
        max(2, purchases.shape[0] // 3),
    )
    rho_d = _lag_correlation(log_response, 1)
    amplitudes = _seasonal_amplitudes(
        log_response,
        seasonal_period,
    )
    centered = (
        log_response - log_response.mean(axis=0)
    )
    previous = centered[:-1]
    current = centered[1:]
    residual = current - rho_d * previous

    cluster_count = min(
        n_categories,
        item_info.item_ids.size,
    )
    vectors = StandardScaler().fit_transform(
        item_info.item_vectors
    )
    labels = KMeans(
        n_clusters=cluster_count,
        n_init=20,
        random_state=random_seed,
    ).fit_predict(vectors)
    category_series = np.column_stack(
        [
            centered[:, labels == category].mean(axis=1)
            for category in range(cluster_count)
        ]
    )
    rho_category = _lag_correlation(
        category_series,
        1,
    )
    category_residual = (
        category_series[1:]
        - rho_category * category_series[:-1]
    )
    threshold = float(np.quantile(residual, 0.90))
    positive_tail = residual[residual >= threshold]
    promotion_probability = float(
        np.mean(residual >= threshold)
    )
    promotion_log_uplift = float(
        np.median(positive_tail)
        if positive_tail.size
        else np.log(1.5)
    )
    log_item_rate = np.log(
        np.clip(aggregate_rate, 1e-8, 1.0)
    )
    return {
        "source": "RL4RS-Slate-SL pre-test panel",
        "training_periods": int(training_end),
        "bin_seconds": int(panel.bin_seconds),
        "n_items": int(item_info.item_ids.size),
        "embedding_clusters": cluster_count,
        "item_base_logmean": float(
            log_item_rate.mean()
        ),
        "item_base_logsd": float(
            log_item_rate.std(ddof=1)
        ),
        "price_logmean": float(
            np.log(item_info.prices).mean()
        ),
        "price_logsd": float(
            np.log(item_info.prices).std(ddof=1)
        ),
        "rho_d": float(np.clip(rho_d, 0.0, 0.90)),
        "rho_category": float(
            np.clip(rho_category, 0.0, 0.90)
        ),
        "category_innovation_sd": float(
            max(category_residual.std(ddof=1), 0.01)
        ),
        "item_innovation_sd": float(
            max(residual.std(ddof=1), 0.01)
        ),
        "seasonal_period": int(seasonal_period),
        "seasonal_amplitude_q25": float(
            np.quantile(amplitudes, 0.25)
        ),
        "seasonal_amplitude_q75": float(
            np.quantile(amplitudes, 0.75)
        ),
        "inactive_probability": float(
            np.clip(
                np.mean(
                    purchases[observed] == 0.0
                ),
                0.001,
                0.95,
            )
        ),
        "promotion_like_probability": float(
            np.clip(
                promotion_probability,
                0.01,
                0.25,
            )
        ),
        "promotion_like_log_uplift": float(
            np.clip(
                promotion_log_uplift,
                np.log(1.05),
                np.log(5.0),
            )
        ),
        "median_lag1_log_response_correlation": (
            _lag_correlation(log_response, 1)
        ),
        "median_seasonal_log_response_correlation": (
            _lag_correlation(
                log_response,
                seasonal_period,
            )
        ),
        "zero_purchase_fraction": float(
            np.mean(purchases[observed] == 0.0)
        ),
        "unobserved_item_period_fraction": float(
            np.mean(~observed)
        ),
        "fully_unobserved_calendar_periods": int(
            np.sum(exposures.sum(axis=1) == 0.0)
        ),
        "item_response_rate_logit_scale": {
            "minimum": float(aggregate_rate.min()),
            "median": float(
                np.median(aggregate_rate)
            ),
            "maximum": float(aggregate_rate.max()),
        },
        "promotion_evidence_boundary": (
            "RL4RS has no verified promotion field; positive "
            "residual tail calibrates a synthetic shock only"
        ),
    }


def temporal_config_from_rl4rs(
    calibration: dict,
    periods: int = 100,
) -> TemporalDemandConfig:
    amplitude_min = max(
        0.0,
        float(calibration["seasonal_amplitude_q25"]),
    )
    amplitude_max = max(
        amplitude_min,
        float(calibration["seasonal_amplitude_q75"]),
    )
    return TemporalDemandConfig(
        periods=periods,
        burn_in=max(
            2 * int(calibration["seasonal_period"]),
            20,
        ),
        rho_d=float(calibration["rho_d"]),
        rho_category=float(
            calibration["rho_category"]
        ),
        category_innovation_sd=float(
            calibration["category_innovation_sd"]
        ),
        item_innovation_sd=float(
            calibration["item_innovation_sd"]
        ),
        seasonal_period=int(
            calibration["seasonal_period"]
        ),
        seasonal_amplitude_min=amplitude_min,
        seasonal_amplitude_max=amplitude_max,
        promotion_probability=float(
            calibration["promotion_like_probability"]
        ),
        promotion_log_uplift=float(
            calibration["promotion_like_log_uplift"]
        ),
        inactive_probability=float(
            calibration["inactive_probability"]
        ),
        inactive_logit_sd=0.75,
    )


def write_rl4rs_calibration(
    panel: RL4RSResponsePanel,
    item_info: RL4RSItemInfo,
    training_end: int,
    output_path: Path,
) -> dict:
    calibration = estimate_rl4rs_calibration(
        panel,
        item_info,
        training_end,
    )
    temporal = temporal_config_from_rl4rs(calibration)
    payload = {
        "experiment": (
            "RL4RS temporal calibration for structural DGP"
        ),
        "calibration": calibration,
        "temporal_demand_config": asdict(temporal),
        "all_five_mechanisms_retained": {
            "autoregression": True,
            "seasonality": True,
            "promotion_like_shock": True,
            "category_common_shock": True,
            "intermittent_demand": True,
        },
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return payload
