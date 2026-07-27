import numpy as np

from slatesim.rl4rs import (
    RL4RSItemInfo,
    RL4RSResponsePanel,
)
from slatesim.rl4rs_forecasting import (
    RL4RSForecastConfig,
    baseline_predictions,
    prediction_metrics,
    run_rl4rs_forecasting,
    select_chronos_quantile,
    temporal_split,
)


def tiny_panel(periods: int = 30) -> RL4RSResponsePanel:
    exposures = np.full((periods, 9), 20)
    time = np.arange(periods)[:, None]
    item = np.arange(9)[None, :]
    rate = 0.1 + 0.03 * np.sin(
        2 * np.pi * time / 6 + item
    )
    purchases = np.rint(exposures * rate).astype(int)
    return RL4RSResponsePanel(
        bin_start=np.arange(periods) * 14_400,
        item_ids=np.arange(1, 10),
        exposures=exposures,
        purchases=purchases,
        revenue=purchases.astype(float),
        bin_seconds=14_400,
    )


def tiny_items() -> RL4RSItemInfo:
    return RL4RSItemInfo(
        item_ids=np.arange(1, 10),
        item_vectors=np.arange(360).reshape(9, 40),
        prices=np.arange(1, 10, dtype=float),
        locations=np.repeat((1, 2, 3), 3),
        special=np.zeros(9, dtype=int),
    )


def test_temporal_baselines_only_use_prior_periods() -> None:
    panel = tiny_panel()
    predictions = baseline_predictions(
        panel,
        seasonal_period=6,
        ewma_alpha=0.3,
    )
    assert np.allclose(
        predictions["Last"][2],
        panel.purchases[1] / panel.exposures[1],
    )
    metrics = prediction_metrics(
        panel,
        predictions["Seasonal-Naive-6"],
        20,
        30,
    )
    assert metrics["exposure_weighted_mae"] >= 0.0
    assert metrics["exposures"] == 1_800


def test_rl4rs_forecast_run_writes_time_split_outputs(
    tmp_path,
) -> None:
    config = RL4RSForecastConfig(
        random_forest_estimators=10,
    )
    train_end, validation_end = temporal_split(30, config)
    assert (train_end, validation_end) == (18, 24)

    table, forecasts, _, audit = run_rl4rs_forecasting(
        tiny_panel(),
        tiny_items(),
        tmp_path,
        config,
    )

    assert {
        "Historical-Mean",
        "Last",
        "Seasonal-Naive-6",
        "EWMA-0.30",
        "Ridge-AR",
        "RandomForest-AR",
    } == set(table["model"])
    assert forecasts["period_index"].min() == 24
    assert audit["target_definition"].startswith(
        "purchase probability"
    )


def test_chronos_quantile_selection_uses_validation_only() -> None:
    panel = tiny_panel()
    exact = np.divide(
        panel.purchases,
        panel.exposures,
    )
    predictions = {
        0.1: np.clip(exact - 0.1, 0, 1),
        0.5: exact.copy(),
        0.9: np.clip(exact + 0.1, 0, 1),
    }
    selected, scores = select_chronos_quantile(
        panel,
        predictions,
        18,
        24,
    )
    assert selected == 0.5
    assert scores[0.5] == 0.0
