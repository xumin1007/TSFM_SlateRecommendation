from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np


REQUIRED_CGPZ_COLUMNS = (
    "week",
    "sku",
    "weekly_sales",
    "feat_main_page",
    "color",
    "price",
    "vendor",
    "functionality",
)

CHRONOS_MODEL_ID = "autogluon/chronos-2-small"
CHRONOS_MODEL_REVISION = (
    "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
)
CHRONOS_QUANTILES = (
    0.01,
    *tuple(round(step * 0.05, 2) for step in range(1, 20)),
    0.99,
)


@dataclass(frozen=True)
class CGPZConfig:
    train_weeks: int = 70
    validation_context_weeks: int = 40
    validation_weeks: int = 30
    horizon: int = 30
    seasonal_period: int = 4
    random_forest_estimators: int = 500
    random_forest_min_samples_leaf: int = 2
    random_seed: int = 12345
    bootstrap_repetitions: int = 2_000


def load_cgpz(path: Path):
    import pandas as pd

    frame = pd.read_csv(path)
    frame["week"] = pd.to_datetime(
        frame["week"],
        errors="raise",
    )
    frame = frame.sort_values(
        ["sku", "week"],
        kind="stable",
    ).reset_index(drop=True)
    audit_cgpz(frame)
    return frame


def audit_cgpz(frame) -> dict:
    missing = set(REQUIRED_CGPZ_COLUMNS) - set(
        frame.columns
    )
    if missing:
        raise ValueError(
            f"CGPZ data missing columns: {sorted(missing)}"
        )
    if frame.duplicated(["sku", "week"]).any():
        raise ValueError(
            "CGPZ data contain duplicate SKU-week rows"
        )
    n_skus = int(frame["sku"].nunique())
    n_weeks = int(frame["week"].nunique())
    counts = frame.groupby("sku").size()
    if (
        n_skus != 44
        or n_weeks != 100
        or not (counts == 100).all()
        or len(frame) != 4_400
    ):
        raise ValueError(
            "CGPZ must be a balanced 44-SKU by "
            "100-week panel"
        )
    common_weeks = frame.groupby("sku")[
        "week"
    ].nunique()
    if not (common_weeks == n_weeks).all():
        raise ValueError(
            "CGPZ SKUs do not share the same weeks"
        )
    sales = frame["weekly_sales"].to_numpy(
        dtype=float
    )
    price = frame["price"].to_numpy(dtype=float)
    if (
        not np.isfinite(sales).all()
        or (sales < 0.0).any()
    ):
        raise ValueError(
            "weekly_sales must be finite and nonnegative"
        )
    if (
        not np.isfinite(price).all()
        or (price <= 0.0).any()
    ):
        raise ValueError(
            "price must be finite and positive"
        )
    weeks = np.sort(frame["week"].unique())
    week_deltas = np.diff(
        weeks.astype("datetime64[D]")
    ).astype(int)
    if not (week_deltas == 7).all():
        raise ValueError(
            "CGPZ dates must be consecutive weekly dates"
        )
    return {
        "rows": int(len(frame)),
        "n_skus": n_skus,
        "n_weeks": n_weeks,
        "weeks_per_sku": int(counts.iloc[0]),
        "week_min": str(weeks[0])[:10],
        "week_max": str(weeks[-1])[:10],
        "missing_by_column": {
            column: int(value)
            for column, value in frame.isna().sum().items()
        },
        "zero_sales_fraction": float(
            np.mean(sales == 0.0)
        ),
        "mean_sales": float(sales.mean()),
        "median_sales": float(np.median(sales)),
        "maximum_sales": float(sales.max()),
    }


def split_cgpz(
    frame,
    train_weeks: int = 70,
):
    import pandas as pd

    ordered = frame.sort_values(
        ["sku", "week"],
        kind="stable",
    )
    train = ordered.groupby(
        "sku",
        group_keys=False,
    ).head(train_weeks)
    test = ordered.groupby(
        "sku",
        group_keys=False,
    ).tail(100 - train_weeks)
    if (
        len(train) != 44 * train_weeks
        or len(test) != 44 * (100 - train_weeks)
    ):
        raise ValueError("invalid CGPZ temporal split")
    train_latest = train.groupby("sku")[
        "week"
    ].max()
    test_earliest = test.groupby("sku")[
        "week"
    ].min()
    if not (
        train_latest.to_numpy()
        < test_earliest.to_numpy()
    ).all():
        raise ValueError(
            "CGPZ temporal split leaks future rows"
        )
    return (
        pd.DataFrame(train).reset_index(drop=True),
        pd.DataFrame(test).reset_index(drop=True),
    )


def chronos_frames(
    frame,
    context_weeks: int,
    forecast_weeks: int,
    native_covariates: bool,
):
    import pandas as pd

    ordered = frame.sort_values(
        ["sku", "week"],
        kind="stable",
    )
    context = (
        ordered.groupby(
            "sku",
            group_keys=False,
        )
        .head(context_weeks)
        .rename(
            columns={
                "sku": "item_id",
                "week": "timestamp",
                "weekly_sales": "target",
            }
        )
    )
    context_columns = [
        "item_id",
        "timestamp",
        "target",
    ]
    future = None
    if native_covariates:
        context_columns.append("price")
        ranks = ordered.groupby("sku").cumcount()
        future = (
            ordered.loc[
                (ranks >= context_weeks)
                & (
                    ranks
                    < context_weeks + forecast_weeks
                )
            ]
            .rename(
                columns={
                    "sku": "item_id",
                    "week": "timestamp",
                }
            )[
                ["item_id", "timestamp", "price"]
            ]
            .reset_index(drop=True)
        )
    context = pd.DataFrame(
        context[context_columns]
    ).reset_index(drop=True)
    expected_context = (
        ordered["sku"].nunique() * context_weeks
    )
    if len(context) != expected_context:
        raise ValueError(
            "insufficient Chronos context rows"
        )
    if future is not None:
        expected_future = (
            ordered["sku"].nunique()
            * forecast_weeks
        )
        if len(future) != expected_future:
            raise ValueError(
                "insufficient Chronos future rows"
            )
    return context, future


def select_validation_quantile(
    actual,
    predicted,
    quantiles=CHRONOS_QUANTILES,
):
    import pandas as pd

    keys = ["item_id", "timestamp"]
    joined = actual[
        [*keys, "target"]
    ].merge(
        predicted,
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(actual):
        raise ValueError(
            "Chronos validation predictions do not align"
        )
    scores = {}
    for quantile in quantiles:
        column = str(quantile)
        if column not in joined.columns:
            raise ValueError(
                f"Chronos output missing quantile {column}"
            )
        scores[float(quantile)] = prediction_metrics(
            joined["target"],
            joined[column],
        )["r2"]
    selected = max(
        scores,
        key=lambda quantile: (
            scores[quantile],
            -quantile,
        ),
    )
    return selected, scores


def forecast_naive(
    history,
    horizon: int,
    method: str,
    seasonal_period: int = 4,
) -> np.ndarray:
    values = np.asarray(history, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "history must be a non-empty vector"
        )
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if method == "last":
        result = np.repeat(values[-1], horizon)
    elif method == "seasonal_naive_4":
        if values.size < seasonal_period:
            raise ValueError(
                "history shorter than seasonal period"
            )
        pattern = values[-seasonal_period:]
        result = np.resize(pattern, horizon)
    elif method == "moving_average_4":
        if values.size < seasonal_period:
            raise ValueError(
                "history shorter than moving average"
            )
        result = np.repeat(
            values[-seasonal_period:].mean(),
            horizon,
        )
    else:
        raise ValueError(
            f"unknown naive method: {method}"
        )
    return np.maximum(result.astype(float), 0.0)


def forecast_ets(
    history,
    horizon: int,
) -> np.ndarray:
    from statsmodels.tsa.holtwinters import (
        ExponentialSmoothing,
    )

    values = np.asarray(history, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ExponentialSmoothing(
            values,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)
    return np.maximum(
        np.asarray(
            fitted.forecast(horizon),
            dtype=float,
        ),
        0.0,
    )


def _random_forest_training_rows(
    train,
    native_covariates: bool,
):
    import pandas as pd

    rows = []
    for sku, group in train.groupby(
        "sku",
        sort=True,
    ):
        ordered = group.sort_values("week")
        sales = ordered[
            "weekly_sales"
        ].to_numpy(dtype=float)
        for time_index in range(4, len(ordered)):
            row = {
                "sku": str(sku),
                "time_index": time_index,
                "lag_1": sales[time_index - 1],
                "lag_2": sales[time_index - 2],
                "lag_4": sales[time_index - 4],
                "rolling_mean_4": sales[
                    time_index - 4 : time_index
                ].mean(),
                "target": sales[time_index],
            }
            if native_covariates:
                source = ordered.iloc[time_index]
                row["price"] = float(source["price"])
                row["feat_main_page"] = float(
                    source["feat_main_page"]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def forecast_random_forest(
    train,
    test,
    native_covariates: bool,
    n_estimators: int = 500,
    min_samples_leaf: int = 2,
    random_seed: int = 12345,
) -> np.ndarray:
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    training = _random_forest_training_rows(
        train,
        native_covariates,
    )
    features = [
        "sku",
        "time_index",
        "lag_1",
        "lag_2",
        "lag_4",
        "rolling_mean_4",
    ]
    if native_covariates:
        features += ["price", "feat_main_page"]
    preprocessing = ColumnTransformer(
        [
            (
                "sku",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
                ["sku"],
            )
        ],
        remainder="passthrough",
    )
    model = Pipeline(
        [
            ("features", preprocessing),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=(
                        min_samples_leaf
                    ),
                    max_features=1.0,
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(
        training[features],
        training["target"],
    )

    predictions = {}
    for sku, training_group in train.groupby(
        "sku",
        sort=True,
    ):
        history = list(
            training_group.sort_values("week")[
                "weekly_sales"
            ].to_numpy(dtype=float)
        )
        future = (
            test.loc[test["sku"] == sku]
            .sort_values("week")
            .reset_index(drop=True)
        )
        for step, source in future.iterrows():
            row = {
                "sku": str(sku),
                "time_index": len(history),
                "lag_1": history[-1],
                "lag_2": history[-2],
                "lag_4": history[-4],
                "rolling_mean_4": float(
                    np.mean(history[-4:])
                ),
            }
            if native_covariates:
                row["price"] = float(source["price"])
                row["feat_main_page"] = float(
                    source["feat_main_page"]
                )
            predicted = max(
                float(
                    model.predict(
                        pd.DataFrame([row])[features]
                    )[0]
                ),
                0.0,
            )
            history.append(predicted)
            predictions[
                (int(sku), source["week"])
            ] = predicted
    return np.asarray(
        [
            predictions[(int(row.sku), row.week)]
            for row in test.itertuples()
        ],
        dtype=float,
    )


def prediction_metrics(actual, predicted) -> dict:
    from sklearn.metrics import (
        mean_absolute_error,
        r2_score,
    )

    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(
        predicted,
        dtype=float,
    )
    if actual_values.shape != predicted_values.shape:
        raise ValueError(
            "actual and predicted shapes differ"
        )
    denominator = float(
        np.abs(actual_values).sum()
    )
    if denominator == 0.0:
        wmape = float("nan")
    else:
        wmape = float(
            np.abs(
                actual_values - predicted_values
            ).sum()
            / denominator
        )
    return {
        "wmape": wmape,
        "r2": float(
            r2_score(actual_values, predicted_values)
        ),
        "mae": float(
            mean_absolute_error(
                actual_values,
                predicted_values,
            )
        ),
    }


def summarize_forecasts(forecasts):
    import pandas as pd

    grouping = [
        "model",
        "lane",
        "training_mode",
        "uses_future_known_covariates",
    ]
    overall_rows = []
    sku_rows = []
    for keys, group in forecasts.groupby(
        grouping,
        sort=False,
        dropna=False,
    ):
        details = dict(zip(grouping, keys))
        overall_rows.append(
            {
                **details,
                **prediction_metrics(
                    group["actual"],
                    group["predicted"],
                ),
                "runtime_seconds": float(
                    group["runtime_seconds"].iloc[0]
                ),
                "n_test_rows": int(len(group)),
                "n_skus": int(
                    group["sku"].nunique()
                ),
                "horizon": int(
                    group.groupby("sku").size().iloc[0]
                ),
                "status": "ok",
            }
        )
        for sku, sku_group in group.groupby(
            "sku",
            sort=True,
        ):
            sku_rows.append(
                {
                    **details,
                    "sku": int(sku),
                    **prediction_metrics(
                        sku_group["actual"],
                        sku_group["predicted"],
                    ),
                }
            )
    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(sku_rows),
    )


def _per_sku_forecast(
    train,
    test,
    method: str,
    horizon: int,
) -> np.ndarray:
    predictions = {}
    for sku, group in train.groupby(
        "sku",
        sort=True,
    ):
        history = group.sort_values("week")[
            "weekly_sales"
        ].to_numpy(dtype=float)
        if method == "ets_damped":
            values = forecast_ets(history, horizon)
        else:
            values = forecast_naive(
                history,
                horizon,
                method,
            )
        future = (
            test.loc[test["sku"] == sku]
            .sort_values("week")
        )
        if len(future) != horizon:
            raise ValueError(
                "test horizon differs across SKUs"
            )
        for week, value in zip(
            future["week"],
            values,
        ):
            predictions[(int(sku), week)] = value
    return np.asarray(
        [
            predictions[(int(row.sku), row.week)]
            for row in test.itertuples()
        ],
        dtype=float,
    )


def _forecast_frame(
    test,
    predicted: np.ndarray,
    model: str,
    lane: str,
    training_mode: str,
    uses_covariates: bool,
    runtime_seconds: float,
):
    frame = test[
        [
            "sku",
            "week",
            "weekly_sales",
            "price",
            "feat_main_page",
        ]
    ].copy()
    frame = frame.rename(
        columns={"weekly_sales": "actual"}
    )
    frame["predicted"] = np.maximum(
        np.asarray(predicted, dtype=float),
        0.0,
    )
    frame["model"] = model
    frame["lane"] = lane
    frame["training_mode"] = training_mode
    frame[
        "uses_future_known_covariates"
    ] = uses_covariates
    frame["runtime_seconds"] = runtime_seconds
    frame["selected_quantile"] = np.nan
    return frame


def _group_diagnostics(
    forecasts,
    train,
):
    import pandas as pd

    training_volume = (
        train.groupby("sku")["weekly_sales"]
        .mean()
        .rename("training_mean_sales")
    )
    volume_label = pd.qcut(
        training_volume.rank(method="first"),
        q=3,
        labels=["low", "middle", "high"],
    ).rename("volume_tertile")
    enriched = forecasts.merge(
        training_volume,
        on="sku",
        how="left",
    ).merge(
        volume_label,
        on="sku",
        how="left",
    )
    grouping = [
        "model",
        "lane",
        "training_mode",
        "uses_future_known_covariates",
    ]
    volume_rows = []
    demand_rows = []
    for keys, model_group in enriched.groupby(
        grouping,
        sort=False,
        dropna=False,
    ):
        details = dict(zip(grouping, keys))
        for volume, group in model_group.groupby(
            "volume_tertile",
            observed=True,
            sort=False,
        ):
            volume_rows.append(
                {
                    **details,
                    "volume_tertile": str(volume),
                    "n_skus": int(
                        group["sku"].nunique()
                    ),
                    **prediction_metrics(
                        group["actual"],
                        group["predicted"],
                    ),
                }
            )
        states = np.where(
            model_group["actual"].to_numpy() == 0.0,
            "zero",
            "nonzero",
        )
        state_frame = model_group.assign(
            demand_state=states
        )
        for state, group in state_frame.groupby(
            "demand_state",
            sort=False,
        ):
            demand_rows.append(
                {
                    **details,
                    "demand_state": state,
                    "n_rows": int(len(group)),
                    **prediction_metrics(
                        group["actual"],
                        group["predicted"],
                    ),
                }
            )
    return (
        pd.DataFrame(volume_rows),
        pd.DataFrame(demand_rows),
    )


def paired_sku_bootstrap(
    by_sku,
    repetitions: int = 2_000,
    random_seed: int = 12345,
):
    from itertools import combinations

    import pandas as pd

    rng = np.random.default_rng(random_seed)
    rows = []
    identity = ["model", "training_mode"]
    for lane, lane_frame in by_sku.groupby(
        "lane",
        sort=False,
    ):
        methods = list(
            lane_frame[identity]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        for first, second in combinations(methods, 2):
            first_frame = lane_frame.loc[
                (lane_frame["model"] == first[0])
                & (
                    lane_frame["training_mode"]
                    == first[1]
                )
            ].set_index("sku")
            second_frame = lane_frame.loc[
                (lane_frame["model"] == second[0])
                & (
                    lane_frame["training_mode"]
                    == second[1]
                )
            ].set_index("sku")
            common = first_frame.index.intersection(
                second_frame.index
            )
            if len(common) < 2:
                continue
            sample_indices = rng.integers(
                0,
                len(common),
                size=(repetitions, len(common)),
            )
            for metric in ("wmape", "r2", "mae"):
                difference = (
                    first_frame.loc[common, metric]
                    .to_numpy(dtype=float)
                    - second_frame.loc[common, metric]
                    .to_numpy(dtype=float)
                )
                bootstrap = difference[
                    sample_indices
                ].mean(axis=1)
                lower, upper = np.quantile(
                    bootstrap,
                    [0.025, 0.975],
                )
                lower_is_better = metric in {
                    "wmape",
                    "mae",
                }
                rows.append(
                    {
                        "lane": lane,
                        "first_model": first[0],
                        "first_training_mode": first[1],
                        "second_model": second[0],
                        "second_training_mode": second[1],
                        "metric": metric,
                        "mean_paired_difference": float(
                            difference.mean()
                        ),
                        "ci_low": float(lower),
                        "ci_high": float(upper),
                        "probability_first_better": float(
                            np.mean(
                                bootstrap < 0.0
                                if lower_is_better
                                else bootstrap > 0.0
                            )
                        ),
                        "n_skus": int(len(common)),
                        "bootstrap_repetitions": (
                            repetitions
                        ),
                        "random_seed": random_seed,
                    }
                )
    return pd.DataFrame(rows)


def _actual_chronos_window(
    frame,
    context_weeks: int,
    forecast_weeks: int,
):
    ordered = frame.sort_values(
        ["sku", "week"],
        kind="stable",
    )
    ranks = ordered.groupby("sku").cumcount()
    return (
        ordered.loc[
            (ranks >= context_weeks)
            & (
                ranks
                < context_weeks + forecast_weeks
            )
        ]
        .rename(
            columns={
                "sku": "item_id",
                "week": "timestamp",
                "weekly_sales": "target",
            }
        )[
            ["item_id", "timestamp", "target"]
        ]
        .reset_index(drop=True)
    )


def _chronos_predict(
    pipeline,
    frame,
    context_weeks: int,
    forecast_weeks: int,
    native_covariates: bool,
):
    context, future = chronos_frames(
        frame,
        context_weeks,
        forecast_weeks,
        native_covariates,
    )
    started = perf_counter()
    predicted = pipeline.predict_df(
        context,
        future_df=future,
        prediction_length=forecast_weeks,
        quantile_levels=list(CHRONOS_QUANTILES),
        batch_size=int(
            context["item_id"].nunique()
        ),
        context_length=None,
        cross_learning=False,
        validate_inputs=True,
        freq="7D",
        id_column="item_id",
        timestamp_column="timestamp",
        target="target",
    )
    runtime = perf_counter() - started
    return predicted, runtime


def run_chronos_cgpz(
    raw_path: Path,
    output_root: Path,
    model_path: Path | None = None,
    model_cache_dir: Path | None = None,
    device: str = "cpu",
    config: CGPZConfig | None = None,
):
    import importlib.metadata

    import pandas as pd
    import torch
    from chronos import Chronos2Pipeline

    from .data_download import file_sha256

    selected = CGPZConfig() if config is None else config
    raw_path = Path(raw_path)
    output_root = Path(output_root)
    frame = load_cgpz(raw_path)
    train, test = split_cgpz(
        frame,
        selected.train_weeks,
    )

    source = (
        str(model_path)
        if model_path is not None
        else CHRONOS_MODEL_ID
    )
    load_arguments = {
        "device_map": device,
    }
    if model_path is None:
        load_arguments["revision"] = (
            CHRONOS_MODEL_REVISION
        )
        if model_cache_dir is not None:
            load_arguments["cache_dir"] = str(
                model_cache_dir
            )
    else:
        load_arguments["local_files_only"] = True
    started = perf_counter()
    pipeline = Chronos2Pipeline.from_pretrained(
        source,
        **load_arguments,
    )
    load_seconds = perf_counter() - started

    validation_source = (
        frame.groupby(
            "sku",
            group_keys=False,
        )
        .head(
            selected.validation_context_weeks
            + selected.validation_weeks
        )
        .reset_index(drop=True)
    )
    validation_actual = _actual_chronos_window(
        validation_source,
        selected.validation_context_weeks,
        selected.validation_weeks,
    )
    lane_results = []
    forecast_frames = []
    for native in (False, True):
        validation_prediction, validation_runtime = (
            _chronos_predict(
                pipeline,
                validation_source,
                selected.validation_context_weeks,
                selected.validation_weeks,
                native,
            )
        )
        quantile, scores = select_validation_quantile(
            validation_actual,
            validation_prediction,
        )
        test_prediction, test_runtime = _chronos_predict(
            pipeline,
            frame,
            selected.train_weeks,
            selected.horizon,
            native,
        )
        quantile_column = str(quantile)
        aligned = (
            test.rename(
                columns={
                    "sku": "item_id",
                    "week": "timestamp",
                }
            )
            .merge(
                test_prediction[
                    [
                        "item_id",
                        "timestamp",
                        quantile_column,
                    ]
                ],
                on=["item_id", "timestamp"],
                how="left",
                validate="one_to_one",
            )
            .rename(
                columns={
                    "item_id": "sku",
                    "timestamp": "week",
                }
            )
        )
        if aligned[quantile_column].isna().any():
            raise ValueError(
                "Chronos test predictions do not align"
            )
        forecast = _forecast_frame(
            aligned,
            aligned[quantile_column].to_numpy(
                dtype=float
            ),
            "Chronos-2-small",
            (
                "native_future_known"
                if native
                else "history_only"
            ),
            "zero-shot",
            native,
            test_runtime,
        )
        forecast["selected_quantile"] = quantile
        forecast_frames.append(forecast)
        lane_results.append(
            {
                "lane": (
                    "native_future_known"
                    if native
                    else "history_only"
                ),
                "selected_quantile": quantile,
                "validation_r2_by_quantile": {
                    str(key): value
                    for key, value in scores.items()
                },
                "validation_runtime_seconds": (
                    validation_runtime
                ),
                "test_runtime_seconds": test_runtime,
            }
        )

    chronos_forecasts = pd.concat(
        forecast_frames,
        ignore_index=True,
    )
    forecast_dir = output_root / "forecasts"
    table_dir = output_root / "tables"
    diagnostic_dir = output_root / "diagnostics"
    audit_dir = output_root / "data_audits"
    for directory in (
        forecast_dir,
        table_dir,
        diagnostic_dir,
        audit_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
    classical_path = (
        forecast_dir
        / "cgpz_test_forecasts_classical.csv"
    )
    if not classical_path.exists():
        raise FileNotFoundError(
            "run classical CGPZ forecasts first"
        )
    classical = pd.read_csv(
        classical_path,
        parse_dates=["week"],
    )
    combined = pd.concat(
        [classical, chronos_forecasts],
        ignore_index=True,
    )
    overall, by_sku = summarize_forecasts(combined)
    volume, demand_state = _group_diagnostics(
        combined,
        train,
    )
    bootstrap = paired_sku_bootstrap(
        by_sku,
        repetitions=selected.bootstrap_repetitions,
        random_seed=selected.random_seed,
    )
    combined.to_csv(
        forecast_dir / "cgpz_test_forecasts.csv",
        index=False,
    )
    overall.to_csv(
        table_dir / "table1_cgpz_prediction.csv",
        index=False,
    )
    by_sku.to_csv(
        diagnostic_dir / "cgpz_sku_metrics.csv",
        index=False,
    )
    volume.to_csv(
        diagnostic_dir / "cgpz_volume_metrics.csv",
        index=False,
    )
    demand_state.to_csv(
        diagnostic_dir
        / "cgpz_demand_state_metrics.csv",
        index=False,
    )
    bootstrap.to_csv(
        diagnostic_dir
        / "cgpz_paired_sku_bootstrap.csv",
        index=False,
    )
    model_sha256 = None
    resolved_model_path = None
    if model_path is not None:
        resolved_model_path = str(
            Path(model_path).resolve()
        )
        weights = Path(model_path) / "model.safetensors"
        if weights.exists():
            model_sha256 = file_sha256(weights)
    audit = {
        "dataset": "CGPZ retail demand data",
        "model": {
            "id": CHRONOS_MODEL_ID,
            "revision": CHRONOS_MODEL_REVISION,
            "local_path": resolved_model_path,
            "weights_sha256": model_sha256,
            "chronos_forecasting_version": (
                importlib.metadata.version(
                    "chronos-forecasting"
                )
            ),
            "transformers_version": (
                importlib.metadata.version(
                    "transformers"
                )
            ),
            "torch_version": torch.__version__,
            "device": device,
            "load_seconds": load_seconds,
            "cross_learning": False,
            "quantile_levels": list(
                CHRONOS_QUANTILES
            ),
            "lanes": lane_results,
            "fine_tuning": {
                "run": False,
                "reason": (
                    "optional in V1; zero-shot comparison "
                    "was frozen as the required TSFM run"
                ),
            },
        },
        "config": asdict(selected),
        "outputs": {
            "table1": str(
                table_dir
                / "table1_cgpz_prediction.csv"
            ),
            "forecasts": str(
                forecast_dir
                / "cgpz_test_forecasts.csv"
            ),
            "bootstrap": str(
                diagnostic_dir
                / "cgpz_paired_sku_bootstrap.csv"
            ),
        },
        "evidence_boundary": (
            "real demand-prediction comparison; "
            "not real slate policy value"
        ),
    }
    (
        audit_dir / "cgpz_chronos.json"
    ).write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    classical_audit_path = (
        audit_dir / "cgpz_classical.json"
    )
    if not classical_audit_path.exists():
        raise FileNotFoundError(
            "classical CGPZ audit is missing"
        )
    final_audit = json.loads(
        classical_audit_path.read_text(
            encoding="utf-8"
        )
    )
    final_audit["chronos"] = audit["model"]
    final_audit["outputs"] = audit["outputs"]
    (
        audit_dir / "cgpz.json"
    ).write_text(
        json.dumps(
            final_audit,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return (
        overall,
        combined,
        by_sku,
        bootstrap,
        audit,
    )


def run_classical_cgpz(
    raw_path: Path,
    processed_path: Path,
    output_root: Path,
    config: CGPZConfig | None = None,
):
    import pandas as pd

    from .data_download import (
        ALL_DOWNLOADS,
        file_sha256,
    )

    selected = CGPZConfig() if config is None else config
    raw_path = Path(raw_path)
    processed_path = Path(processed_path)
    output_root = Path(output_root)
    frame = load_cgpz(raw_path)
    train, test = split_cgpz(
        frame,
        selected.train_weeks,
    )

    forecasts = []
    methods = [
        ("Last", "last"),
        ("Seasonal-Naive-4", "seasonal_naive_4"),
        ("MA-4", "moving_average_4"),
        ("ETS-damped", "ets_damped"),
    ]
    for model_name, method in methods:
        started = perf_counter()
        predicted = _per_sku_forecast(
            train,
            test,
            method,
            selected.horizon,
        )
        runtime = perf_counter() - started
        forecasts.append(
            _forecast_frame(
                test,
                predicted,
                model_name,
                "history_only",
                "classical",
                False,
                runtime,
            )
        )

    for native in (False, True):
        started = perf_counter()
        predicted = forecast_random_forest(
            train,
            test,
            native_covariates=native,
            n_estimators=(
                selected.random_forest_estimators
            ),
            min_samples_leaf=(
                selected.random_forest_min_samples_leaf
            ),
            random_seed=selected.random_seed,
        )
        runtime = perf_counter() - started
        forecasts.append(
            _forecast_frame(
                test,
                predicted,
                "RandomForest",
                (
                    "native_future_known"
                    if native
                    else "history_only"
                ),
                "classical",
                native,
                runtime,
            )
        )

    forecast_frame = pd.concat(
        forecasts,
        ignore_index=True,
    )
    overall, by_sku = summarize_forecasts(
        forecast_frame
    )
    volume, demand_state = _group_diagnostics(
        forecast_frame,
        train,
    )

    table_dir = output_root / "tables"
    forecast_dir = output_root / "forecasts"
    diagnostic_dir = output_root / "diagnostics"
    audit_dir = output_root / "data_audits"
    for directory in (
        table_dir,
        forecast_dir,
        diagnostic_dir,
        audit_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
    forecast_frame.to_csv(
        forecast_dir
        / "cgpz_test_forecasts_classical.csv",
        index=False,
    )
    overall.to_csv(
        table_dir
        / "table1_cgpz_prediction_classical.csv",
        index=False,
    )
    by_sku.to_csv(
        diagnostic_dir
        / "cgpz_sku_metrics_classical.csv",
        index=False,
    )
    volume.to_csv(
        diagnostic_dir
        / "cgpz_volume_metrics_classical.csv",
        index=False,
    )
    demand_state.to_csv(
        diagnostic_dir
        / "cgpz_demand_state_metrics_classical.csv",
        index=False,
    )

    processed = pd.read_csv(processed_path)
    audit = {
        "dataset": "CGPZ retail demand data",
        "retrieved_on": "2026-07-26",
        "official_dataset_page": (
            "https://demandprediction.github.io/"
            "dataset.html"
        ),
        "raw_source_url": ALL_DOWNLOADS[
            "cgpz_raw"
        ].url,
        "processed_source_url": ALL_DOWNLOADS[
            "cgpz_processed"
        ].url,
        "license": (
            "not stated on the official dataset page"
        ),
        "raw_file": {
            "path": str(raw_path),
            "bytes": raw_path.stat().st_size,
            "sha256": file_sha256(raw_path),
            **audit_cgpz(frame),
        },
        "processed_file": {
            "path": str(processed_path),
            "bytes": processed_path.stat().st_size,
            "sha256": file_sha256(processed_path),
            "rows": int(len(processed)),
            "columns": list(processed.columns),
        },
        "split": {
            "train_weeks": selected.train_weeks,
            "test_weeks": selected.horizon,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_week_max": str(
                train["week"].max().date()
            ),
            "test_week_min": str(
                test["week"].min().date()
            ),
        },
        "config": asdict(selected),
        "classical_models": (
            overall[
                [
                    "model",
                    "lane",
                    "training_mode",
                    "uses_future_known_covariates",
                ]
            ]
            .to_dict(orient="records")
        ),
        "evidence_boundary": (
            "real demand-prediction comparison; "
            "not real slate policy value"
        ),
    }
    (
        audit_dir / "cgpz_classical.json"
    ).write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return (
        overall,
        forecast_frame,
        by_sku,
        audit,
    )
