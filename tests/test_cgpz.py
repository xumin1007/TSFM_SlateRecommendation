from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slatesim.cgpz import (
    audit_cgpz,
    chronos_frames,
    forecast_naive,
    forecast_random_forest,
    paired_sku_bootstrap,
    prediction_metrics,
    select_validation_quantile,
    summarize_forecasts,
)


def _panel(
    n_skus: int = 44,
    n_weeks: int = 100,
) -> pd.DataFrame:
    rows = []
    weeks = pd.date_range(
        "2020-01-06",
        periods=n_weeks,
        freq="7D",
    )
    for sku in range(1, n_skus + 1):
        for time_index, week in enumerate(weeks):
            rows.append(
                {
                    "week": week,
                    "sku": sku,
                    "weekly_sales": float(
                        sku + time_index
                    ),
                    "feat_main_page": bool(
                        time_index % 2
                    ),
                    "color": "black",
                    "price": float(
                        10 + (time_index % 3)
                    ),
                    "vendor": 1,
                    "functionality": "test",
                }
            )
    return pd.DataFrame(rows)


def test_audit_cgpz_requires_balanced_44_by_100() -> None:
    frame = _panel()

    audit = audit_cgpz(frame)

    assert audit["rows"] == 4_400
    assert audit["n_skus"] == 44
    assert audit["n_weeks"] == 100
    assert audit["weeks_per_sku"] == 100

    duplicated = pd.concat(
        [frame, frame.iloc[[0]]],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="duplicate"):
        audit_cgpz(duplicated)


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("last", [8.0, 8.0, 8.0]),
        ("seasonal_naive_4", [5.0, 6.0, 7.0]),
        ("moving_average_4", [6.5, 6.5, 6.5]),
    ],
)
def test_naive_forecasts_use_only_training_history(
    method: str,
    expected: list[float],
) -> None:
    history = np.arange(1.0, 9.0)

    actual = forecast_naive(
        history,
        horizon=3,
        method=method,
    )

    np.testing.assert_allclose(actual, expected)


def test_prediction_metrics() -> None:
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, 3.0, 2.0])

    metrics = prediction_metrics(actual, predicted)

    assert metrics["wmape"] == pytest.approx(1.0 / 3.0)
    assert metrics["mae"] == pytest.approx(2.0 / 3.0)
    assert metrics["r2"] == pytest.approx(0.0)


def test_history_only_random_forest_ignores_test_covariates() -> None:
    frame = _panel(n_skus=3, n_weeks=16)
    train = frame.groupby("sku").head(12)
    test = frame.groupby("sku").tail(4)
    changed = test.assign(
        price=10_000.0,
        feat_main_page=~test["feat_main_page"],
    )

    first = forecast_random_forest(
        train,
        test,
        native_covariates=False,
        n_estimators=20,
        random_seed=9,
    )
    second = forecast_random_forest(
        train,
        changed,
        native_covariates=False,
        n_estimators=20,
        random_seed=9,
    )

    np.testing.assert_allclose(first, second)


def test_summarize_forecasts_reports_overall_and_sku_metrics() -> None:
    forecasts = pd.DataFrame(
        {
            "sku": [1, 1, 2, 2],
            "week": pd.date_range(
                "2024-01-01",
                periods=2,
                freq="7D",
            ).tolist()
            * 2,
            "actual": [1.0, 3.0, 2.0, 4.0],
            "predicted": [1.0, 2.0, 2.0, 6.0],
            "model": ["test"] * 4,
            "lane": ["history_only"] * 4,
            "training_mode": ["baseline"] * 4,
            "uses_future_known_covariates": [False] * 4,
            "runtime_seconds": [1.25] * 4,
        }
    )

    overall, by_sku = summarize_forecasts(forecasts)

    assert overall.loc[0, "wmape"] == pytest.approx(0.3)
    assert overall.loc[0, "mae"] == pytest.approx(0.75)
    assert overall.loc[0, "runtime_seconds"] == 1.25
    assert len(by_sku) == 2


def test_chronos_lanes_keep_future_covariates_separate() -> None:
    frame = _panel(n_skus=2, n_weeks=10)

    history_context, history_future = chronos_frames(
        frame,
        context_weeks=6,
        forecast_weeks=4,
        native_covariates=False,
    )
    native_context, native_future = chronos_frames(
        frame,
        context_weeks=6,
        forecast_weeks=4,
        native_covariates=True,
    )

    assert list(history_context.columns) == [
        "item_id",
        "timestamp",
        "target",
    ]
    assert history_future is None
    assert list(native_context.columns) == [
        "item_id",
        "timestamp",
        "target",
        "price",
    ]
    assert list(native_future.columns) == [
        "item_id",
        "timestamp",
        "price",
    ]


def test_validation_quantile_is_selected_by_r2() -> None:
    actual = pd.DataFrame(
        {
            "item_id": [1, 1, 2, 2],
            "timestamp": pd.date_range(
                "2024-01-01",
                periods=2,
                freq="7D",
            ).tolist()
            * 2,
            "target": [1.0, 2.0, 3.0, 4.0],
        }
    )
    predicted = actual[
        ["item_id", "timestamp"]
    ].copy()
    predicted["0.5"] = [4.0, 3.0, 2.0, 1.0]
    predicted["0.75"] = actual["target"]

    quantile, scores = select_validation_quantile(
        actual,
        predicted,
        quantiles=(0.5, 0.75),
    )

    assert quantile == 0.75
    assert scores[0.75] == pytest.approx(1.0)


def test_paired_sku_bootstrap_preserves_comparison_direction() -> None:
    rows = []
    for sku in range(1, 6):
        for model, wmape in (
            ("better", 0.1),
            ("worse", 0.3),
        ):
            rows.append(
                {
                    "sku": sku,
                    "model": model,
                    "lane": "history_only",
                    "training_mode": "test",
                    "wmape": wmape,
                    "r2": 1.0 - wmape,
                    "mae": wmape * 10,
                }
            )

    result = paired_sku_bootstrap(
        pd.DataFrame(rows),
        repetitions=100,
        random_seed=7,
    )

    wmape = result.loc[
        result["metric"] == "wmape"
    ].iloc[0]
    assert wmape[
        "mean_paired_difference"
    ] == pytest.approx(-0.2)
    assert wmape["probability_first_better"] == 1.0
