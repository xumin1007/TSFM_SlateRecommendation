from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from .rl4rs import RL4RSItemInfo, RL4RSResponsePanel


RL4RS_CHRONOS_MODEL_ID = "autogluon/chronos-2-small"
RL4RS_CHRONOS_MODEL_REVISION = (
    "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
)
RL4RS_CHRONOS_QUANTILES = (
    0.01,
    *tuple(round(step * 0.05, 2) for step in range(1, 20)),
    0.99,
)


@dataclass(frozen=True)
class RL4RSForecastConfig:
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0)
    random_forest_estimators: int = 300
    random_forest_min_samples_leaf: int = 5
    ewma_alpha: float = 0.30
    random_seed: int = 12345


def infer_seasonal_period(
    panel: RL4RSResponsePanel,
) -> int:
    periods = panel.purchases.shape[0]
    daily = int(round(86_400 / panel.bin_seconds))
    weekly = int(round(604_800 / panel.bin_seconds))
    for candidate in (daily, weekly):
        if candidate >= 2 and candidate * 2 < periods:
            return candidate
    return max(2, min(7, periods // 4))


def temporal_split(
    periods: int,
    config: RL4RSForecastConfig,
) -> tuple[int, int]:
    train_end = int(np.floor(periods * config.train_fraction))
    validation_end = int(
        np.floor(
            periods
            * (
                config.train_fraction
                + config.validation_fraction
            )
        )
    )
    if (
        train_end < 4
        or validation_end <= train_end
        or validation_end >= periods
    ):
        raise ValueError(
            "RL4RS panel is too short for 60/20/20 split"
        )
    return train_end, validation_end


def _observed_rate(
    panel: RL4RSResponsePanel,
) -> np.ndarray:
    return np.divide(
        panel.purchases,
        panel.exposures,
        out=np.full_like(
            panel.purchases,
            np.nan,
            dtype=float,
        ),
        where=panel.exposures > 0,
    )


def online_history_rate(
    panel: RL4RSResponsePanel,
) -> np.ndarray:
    """Jeffreys-smoothed item rate available before each period."""
    purchases = np.asarray(panel.purchases, dtype=float)
    exposures = np.asarray(panel.exposures, dtype=float)
    cumulative_purchases = np.cumsum(purchases, axis=0)
    cumulative_exposures = np.cumsum(exposures, axis=0)
    previous_purchases = np.vstack(
        [
            np.zeros((1, purchases.shape[1])),
            cumulative_purchases[:-1],
        ]
    )
    previous_exposures = np.vstack(
        [
            np.zeros((1, exposures.shape[1])),
            cumulative_exposures[:-1],
        ]
    )
    global_purchases = np.cumsum(
        purchases.sum(axis=1)
    )
    global_exposures = np.cumsum(
        exposures.sum(axis=1)
    )
    previous_global_purchases = np.concatenate(
        [[0.0], global_purchases[:-1]]
    )
    previous_global_exposures = np.concatenate(
        [[0.0], global_exposures[:-1]]
    )
    global_rate = (
        previous_global_purchases + 0.5
    ) / (
        previous_global_exposures + 1.0
    )
    prior_strength = 2.0
    return (
        previous_purchases
        + prior_strength * global_rate[:, None]
    ) / (
        previous_exposures + prior_strength
    )


def _filled_rate(
    panel: RL4RSResponsePanel,
) -> tuple[np.ndarray, np.ndarray]:
    observed = _observed_rate(panel)
    history = online_history_rate(panel)
    return np.where(np.isfinite(observed), observed, history), history


def baseline_predictions(
    panel: RL4RSResponsePanel,
    seasonal_period: int,
    ewma_alpha: float,
) -> dict[str, np.ndarray]:
    filled, history = _filled_rate(panel)
    periods, n_items = filled.shape
    last = history.copy()
    seasonal = history.copy()
    ewma = history.copy()
    state = history[0].copy()
    for time_index in range(1, periods):
        last[time_index] = filled[time_index - 1]
        if time_index >= seasonal_period:
            seasonal[time_index] = filled[
                time_index - seasonal_period
            ]
        state = (
            ewma_alpha * filled[time_index - 1]
            + (1.0 - ewma_alpha) * state
        )
        ewma[time_index] = state
    return {
        "Historical-Mean": np.clip(history, 0.0, 1.0),
        "Last": np.clip(last, 0.0, 1.0),
        f"Seasonal-Naive-{seasonal_period}": np.clip(
            seasonal,
            0.0,
            1.0,
        ),
        "EWMA-0.30": np.clip(ewma, 0.0, 1.0),
    }


def _item_components(
    item_info: RL4RSItemInfo,
    components: int = 8,
) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(
        item_info.item_vectors
    )
    count = min(components, *scaled.shape)
    return PCA(
        n_components=count,
        random_state=12345,
    ).fit_transform(scaled)


def supervised_design(
    panel: RL4RSResponsePanel,
    item_info: RL4RSItemInfo,
    seasonal_period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    filled, history = _filled_rate(panel)
    item_components = _item_components(item_info)
    periods, n_items = filled.shape
    rows = []
    targets = []
    weights = []
    coordinates = []
    for time_index in range(
        max(2, seasonal_period),
        periods,
    ):
        phase = (
            2.0
            * np.pi
            * time_index
            / seasonal_period
        )
        common = np.column_stack(
            [
                filled[time_index - 1],
                filled[time_index - 2],
                filled[time_index - seasonal_period],
                history[time_index],
                np.log1p(
                    panel.exposures[:time_index].sum(axis=0)
                ),
                np.full(n_items, np.sin(phase)),
                np.full(n_items, np.cos(phase)),
                item_info.locations,
                item_info.prices,
            ]
        )
        design = np.column_stack(
            [common, item_components]
        )
        rows.append(design)
        target_rate = np.divide(
            panel.purchases[time_index],
            panel.exposures[time_index],
            out=np.zeros(n_items, dtype=float),
            where=panel.exposures[time_index] > 0,
        )
        targets.append(target_rate)
        weights.append(
            panel.exposures[time_index].astype(float)
        )
        coordinates.append(
            np.column_stack(
                [
                    np.full(n_items, time_index),
                    np.arange(n_items),
                ]
            )
        )
    return (
        np.vstack(rows),
        np.concatenate(targets),
        np.concatenate(weights),
        np.vstack(coordinates),
    )


def prediction_metrics(
    panel: RL4RSResponsePanel,
    predictions: np.ndarray,
    start: int,
    end: int,
) -> dict:
    actual_purchases = panel.purchases[start:end]
    exposures = panel.exposures[start:end]
    selected = np.asarray(predictions[start:end], dtype=float)
    observed = exposures > 0
    actual_rate = np.divide(
        actual_purchases,
        exposures,
        out=np.zeros_like(actual_purchases, dtype=float),
        where=observed,
    )
    weights = exposures.astype(float)
    total_weight = float(weights.sum())
    if total_weight <= 0.0:
        raise ValueError("evaluation window has no exposures")
    errors = selected - actual_rate
    weighted_mae = float(
        np.sum(weights * np.abs(errors)) / total_weight
    )
    weighted_rmse = float(
        np.sqrt(
            np.sum(weights * np.square(errors))
            / total_weight
        )
    )
    predicted_purchases = selected * exposures
    count_wmape = float(
        np.sum(
            np.abs(predicted_purchases - actual_purchases)
        )
        / max(float(actual_purchases.sum()), 1.0)
    )
    correlations = []
    for local_time in range(end - start):
        mask = observed[local_time]
        if mask.sum() < 3:
            continue
        value = spearmanr(
            actual_rate[local_time, mask],
            selected[local_time, mask],
        ).statistic
        if np.isfinite(value):
            correlations.append(float(value))
    return {
        "exposure_weighted_mae": weighted_mae,
        "exposure_weighted_rmse": weighted_rmse,
        "brier_score": weighted_rmse**2,
        "count_wmape": count_wmape,
        "mean_period_spearman": float(
            np.mean(correlations)
            if correlations
            else np.nan
        ),
        "exposures": int(exposures.sum()),
        "purchases": int(actual_purchases.sum()),
    }


def _fit_ml_predictions(
    panel: RL4RSResponsePanel,
    item_info: RL4RSItemInfo,
    config: RL4RSForecastConfig,
    seasonal_period: int,
    train_end: int,
    validation_end: int,
) -> tuple[dict[str, np.ndarray], dict]:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    design, target, weight, coordinates = supervised_design(
        panel,
        item_info,
        seasonal_period,
    )
    periods, n_items = panel.purchases.shape
    predictions: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict] = {}
    training_mask = (
        coordinates[:, 0] < train_end
    ) & (weight > 0)
    validation_mask = (
        (coordinates[:, 0] >= train_end)
        & (coordinates[:, 0] < validation_end)
    )
    pretest_mask = (
        coordinates[:, 0] < validation_end
    ) & (weight > 0)
    test_mask = coordinates[:, 0] >= validation_end

    ridge_validation = {}
    for alpha in config.ridge_alphas:
        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha),
        )
        model.fit(
            design[training_mask],
            target[training_mask],
            ridge__sample_weight=weight[training_mask],
        )
        candidate = np.full(
            (periods, n_items),
            np.nan,
        )
        candidate[
            coordinates[validation_mask, 0],
            coordinates[validation_mask, 1],
        ] = np.clip(
            model.predict(design[validation_mask]),
            0.0,
            1.0,
        )
        ridge_validation[alpha] = prediction_metrics(
            panel,
            candidate,
            train_end,
            validation_end,
        )["exposure_weighted_mae"]
    selected_alpha = min(
        ridge_validation,
        key=ridge_validation.get,
    )
    ridge_selection = make_pipeline(
        StandardScaler(),
        Ridge(alpha=selected_alpha),
    )
    ridge_selection.fit(
        design[training_mask],
        target[training_mask],
        ridge__sample_weight=weight[training_mask],
    )
    ridge = make_pipeline(
        StandardScaler(),
        Ridge(alpha=selected_alpha),
    )
    ridge.fit(
        design[pretest_mask],
        target[pretest_mask],
        ridge__sample_weight=weight[pretest_mask],
    )
    ridge_prediction = online_history_rate(panel)
    ridge_prediction[
        coordinates[validation_mask, 0],
        coordinates[validation_mask, 1],
    ] = np.clip(
        ridge_selection.predict(
            design[validation_mask]
        ),
        0.0,
        1.0,
    )
    ridge_prediction[
        coordinates[test_mask, 0],
        coordinates[test_mask, 1],
    ] = np.clip(
        ridge.predict(design[test_mask]),
        0.0,
        1.0,
    )
    predictions["Ridge-AR"] = ridge_prediction
    diagnostics["Ridge-AR"] = {
        "selected_alpha": selected_alpha,
        "validation_wmae_by_alpha": ridge_validation,
    }

    def new_forest():
        return RandomForestRegressor(
            n_estimators=config.random_forest_estimators,
            min_samples_leaf=(
                config.random_forest_min_samples_leaf
            ),
            max_features=0.75,
            n_jobs=-1,
            random_state=config.random_seed,
        )

    forest_selection = new_forest()
    forest_selection.fit(
        design[training_mask],
        target[training_mask],
        sample_weight=weight[training_mask],
    )
    forest = new_forest()
    forest.fit(
        design[pretest_mask],
        target[pretest_mask],
        sample_weight=weight[pretest_mask],
    )
    forest_prediction = online_history_rate(panel)
    forest_prediction[
        coordinates[validation_mask, 0],
        coordinates[validation_mask, 1],
    ] = np.clip(
        forest_selection.predict(
            design[validation_mask]
        ),
        0.0,
        1.0,
    )
    forest_prediction[
        coordinates[test_mask, 0],
        coordinates[test_mask, 1],
    ] = np.clip(
        forest.predict(design[test_mask]),
        0.0,
        1.0,
    )
    predictions["RandomForest-AR"] = forest_prediction
    diagnostics["RandomForest-AR"] = {
        "estimators": config.random_forest_estimators,
        "min_samples_leaf": (
            config.random_forest_min_samples_leaf
        ),
    }
    return predictions, diagnostics


def run_rl4rs_forecasting(
    panel: RL4RSResponsePanel,
    item_info: RL4RSItemInfo,
    output_root: Path,
    config: RL4RSForecastConfig | None = None,
):
    import pandas as pd

    selected = (
        RL4RSForecastConfig()
        if config is None
        else config
    )
    output_root = Path(output_root)
    seasonal_period = infer_seasonal_period(panel)
    train_end, validation_end = temporal_split(
        panel.purchases.shape[0],
        selected,
    )
    started = perf_counter()
    predictions = baseline_predictions(
        panel,
        seasonal_period,
        selected.ewma_alpha,
    )
    ml_predictions, diagnostics = (
        _fit_ml_predictions(
            panel,
            item_info,
            selected,
            seasonal_period,
            train_end,
            validation_end,
        )
    )
    predictions.update(ml_predictions)
    table_rows = []
    for model, values in predictions.items():
        validation = prediction_metrics(
            panel,
            values,
            train_end,
            validation_end,
        )
        test = prediction_metrics(
            panel,
            values,
            validation_end,
            panel.purchases.shape[0],
        )
        table_rows.append(
            {
                "model": model,
                "training_mode": (
                    "trained"
                    if model
                    in {"Ridge-AR", "RandomForest-AR"}
                    else "baseline"
                ),
                "target": (
                    "exposure_conditioned_purchase_rate"
                ),
                "validation_exposure_weighted_mae": (
                    validation["exposure_weighted_mae"]
                ),
                **test,
            }
        )
    table = pd.DataFrame(table_rows).sort_values(
        "exposure_weighted_mae",
        kind="stable",
    )
    best_model = str(table.iloc[0]["model"])
    test_periods = np.arange(
        validation_end,
        panel.purchases.shape[0],
    )
    forecast_rows = []
    for model, values in predictions.items():
        for time_index in test_periods:
            forecast_rows.extend(
                {
                    "model": model,
                    "period_index": int(time_index),
                    "bin_start": int(
                        panel.bin_start[time_index]
                    ),
                    "item_id": int(item),
                    "prediction": float(
                        values[time_index, item_index]
                    ),
                    "exposures": int(
                        panel.exposures[
                            time_index,
                            item_index,
                        ]
                    ),
                    "purchases": int(
                        panel.purchases[
                            time_index,
                            item_index,
                        ]
                    ),
                }
                for item_index, item in enumerate(
                    panel.item_ids
                )
            )
    forecasts = pd.DataFrame(forecast_rows)
    table_path = (
        output_root
        / "tables"
        / "table2_rl4rs_prediction.csv"
    )
    forecast_path = (
        output_root
        / "forecasts"
        / "rl4rs_test_forecasts.csv"
    )
    audit_path = (
        output_root
        / "data_audits"
        / "rl4rs_prediction.json"
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    forecast_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    forecasts.to_csv(forecast_path, index=False)
    prediction_bundle_path = (
        output_root.parent.parent
        / "data"
        / "processed"
        / "rl4rs"
        / "forecast_prediction_cubes.npz"
    )
    prediction_bundle_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    np.savez(
        prediction_bundle_path,
        **{
            model.replace("-", "_").replace(".", "_"): values
            for model, values in predictions.items()
        },
    )
    audit = {
        "experiment": "RL4RS response forecasting",
        "target_definition": (
            "purchase probability conditional on logged exposure"
        ),
        "config": asdict(selected),
        "periods": int(panel.purchases.shape[0]),
        "bin_seconds": panel.bin_seconds,
        "seasonal_period": seasonal_period,
        "train_end": train_end,
        "validation_end": validation_end,
        "best_test_model_descriptive_only": best_model,
        "model_diagnostics": diagnostics,
        "prediction_bundle": str(prediction_bundle_path),
        "runtime_seconds": perf_counter() - started,
        "evidence_boundary": (
            "observational exposure-conditioned response; "
            "not exposure-free retail demand"
        ),
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return table, forecasts, predictions, audit


def _chronos_long_frame(
    panel: RL4RSResponsePanel,
):
    import pandas as pd

    filled, _ = _filled_rate(panel)
    periods, n_items = filled.shape
    timestamps = pd.to_datetime(
        panel.bin_start,
        unit="s",
        utc=True,
    ).tz_localize(None)
    return pd.DataFrame(
        {
            "item_id": np.tile(
                panel.item_ids,
                periods,
            ),
            "timestamp": np.repeat(
                timestamps.to_numpy(),
                n_items,
            ),
            "target": filled.reshape(-1),
            "period_index": np.repeat(
                np.arange(periods),
                n_items,
            ),
        }
    )


def _rolling_chronos_predictions(
    pipeline,
    panel: RL4RSResponsePanel,
    start: int,
    end: int,
) -> dict[float, np.ndarray]:
    long_frame = _chronos_long_frame(panel)
    result = {
        quantile: np.full(
            panel.purchases.shape,
            np.nan,
        )
        for quantile in RL4RS_CHRONOS_QUANTILES
    }
    for time_index in range(start, end):
        context = long_frame.loc[
            long_frame["period_index"] < time_index,
            ["item_id", "timestamp", "target"],
        ]
        predicted = pipeline.predict_df(
            context,
            prediction_length=1,
            quantile_levels=list(
                RL4RS_CHRONOS_QUANTILES
            ),
            batch_size=int(panel.item_ids.size),
            context_length=None,
            cross_learning=False,
            validate_inputs=True,
            freq=f"{panel.bin_seconds}s",
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
        ).sort_values("item_id", kind="stable")
        if not np.array_equal(
            predicted["item_id"].to_numpy(),
            panel.item_ids,
        ):
            raise ValueError(
                "Chronos predictions do not align with RL4RS items"
            )
        for quantile in RL4RS_CHRONOS_QUANTILES:
            result[quantile][time_index] = np.clip(
                predicted[str(quantile)].to_numpy(
                    dtype=float
                ),
                0.0,
                1.0,
            )
    return result


def select_chronos_quantile(
    panel: RL4RSResponsePanel,
    predictions: dict[float, np.ndarray],
    start: int,
    end: int,
) -> tuple[float, dict[float, float]]:
    scores = {
        quantile: prediction_metrics(
            panel,
            values,
            start,
            end,
        )["exposure_weighted_mae"]
        for quantile, values in predictions.items()
    }
    selected = min(
        scores,
        key=lambda quantile: (
            scores[quantile],
            abs(quantile - 0.5),
        ),
    )
    return float(selected), scores


def run_rl4rs_chronos(
    panel: RL4RSResponsePanel,
    output_root: Path,
    model_path: Path | None = None,
    model_cache_dir: Path | None = None,
    device: str = "cpu",
    config: RL4RSForecastConfig | None = None,
):
    import importlib.metadata

    import pandas as pd
    import torch
    from chronos import Chronos2Pipeline

    from .data_download import file_sha256

    selected_config = (
        RL4RSForecastConfig()
        if config is None
        else config
    )
    train_end, validation_end = temporal_split(
        panel.purchases.shape[0],
        selected_config,
    )
    source = (
        str(model_path)
        if model_path is not None
        else RL4RS_CHRONOS_MODEL_ID
    )
    load_arguments = {"device_map": device}
    if model_path is None:
        load_arguments["revision"] = (
            RL4RS_CHRONOS_MODEL_REVISION
        )
        if model_cache_dir is not None:
            load_arguments["cache_dir"] = str(
                model_cache_dir
            )
    else:
        load_arguments["local_files_only"] = True
    load_started = perf_counter()
    pipeline = Chronos2Pipeline.from_pretrained(
        source,
        **load_arguments,
    )
    load_seconds = perf_counter() - load_started
    validation_started = perf_counter()
    validation_predictions = (
        _rolling_chronos_predictions(
            pipeline,
            panel,
            train_end,
            validation_end,
        )
    )
    quantile, validation_scores = (
        select_chronos_quantile(
            panel,
            validation_predictions,
            train_end,
            validation_end,
        )
    )
    validation_seconds = (
        perf_counter() - validation_started
    )
    test_started = perf_counter()
    test_quantiles = _rolling_chronos_predictions(
        pipeline,
        panel,
        validation_end,
        panel.purchases.shape[0],
    )
    test_seconds = perf_counter() - test_started
    prediction = online_history_rate(panel)
    prediction[
        train_end:validation_end
    ] = validation_predictions[quantile][
        train_end:validation_end
    ]
    prediction[validation_end:] = (
        test_quantiles[quantile][validation_end:]
    )
    validation_metrics = prediction_metrics(
        panel,
        prediction,
        train_end,
        validation_end,
    )
    test_metrics = prediction_metrics(
        panel,
        prediction,
        validation_end,
        panel.purchases.shape[0],
    )
    row = {
        "model": "Chronos-2-small",
        "training_mode": "zero-shot",
        "target": (
            "exposure_conditioned_purchase_rate"
        ),
        "validation_exposure_weighted_mae": (
            validation_metrics[
                "exposure_weighted_mae"
            ]
        ),
        **test_metrics,
    }
    output_root = Path(output_root)
    table_path = (
        output_root
        / "tables"
        / "table2_rl4rs_prediction.csv"
    )
    existing = pd.read_csv(table_path)
    existing = existing.loc[
        existing["model"] != "Chronos-2-small"
    ]
    table = pd.concat(
        [existing, pd.DataFrame([row])],
        ignore_index=True,
    ).sort_values(
        "exposure_weighted_mae",
        kind="stable",
    )
    table.to_csv(table_path, index=False)
    forecast_path = (
        output_root
        / "forecasts"
        / "rl4rs_test_forecasts.csv"
    )
    forecasts = pd.read_csv(forecast_path)
    forecasts = forecasts.loc[
        forecasts["model"] != "Chronos-2-small"
    ]
    rows = []
    for time_index in range(
        validation_end,
        panel.purchases.shape[0],
    ):
        rows.extend(
            {
                "model": "Chronos-2-small",
                "period_index": int(time_index),
                "bin_start": int(
                    panel.bin_start[time_index]
                ),
                "item_id": int(item),
                "prediction": float(
                    prediction[time_index, item_index]
                ),
                "exposures": int(
                    panel.exposures[
                        time_index,
                        item_index,
                    ]
                ),
                "purchases": int(
                    panel.purchases[
                        time_index,
                        item_index,
                    ]
                ),
            }
            for item_index, item in enumerate(
                panel.item_ids
            )
        )
    forecasts = pd.concat(
        [forecasts, pd.DataFrame(rows)],
        ignore_index=True,
    )
    forecasts.to_csv(forecast_path, index=False)
    prediction_bundle_path = (
        output_root.parent.parent
        / "data"
        / "processed"
        / "rl4rs"
        / "forecast_prediction_cubes.npz"
    )
    stored_predictions = {}
    if prediction_bundle_path.exists():
        with np.load(prediction_bundle_path) as bundle:
            stored_predictions = {
                key: bundle[key]
                for key in bundle.files
            }
    stored_predictions["Chronos_2_small"] = prediction
    prediction_bundle_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    np.savez(
        prediction_bundle_path,
        **stored_predictions,
    )
    model_hash = None
    if model_path is not None:
        files = sorted(Path(model_path).rglob("*"))
        regular = [path for path in files if path.is_file()]
        model_hash = {
            str(path.relative_to(model_path)): (
                file_sha256(path)
            )
            for path in regular
        }
    audit = {
        "experiment": (
            "RL4RS Chronos-2-small rolling one-step forecast"
        ),
        "model_id": source,
        "model_revision": (
            RL4RS_CHRONOS_MODEL_REVISION
            if model_path is None
            else None
        ),
        "local_model_sha256": model_hash,
        "selected_validation_quantile": quantile,
        "validation_wmae_by_quantile": {
            str(key): value
            for key, value in validation_scores.items()
        },
        "load_seconds": load_seconds,
        "validation_seconds": validation_seconds,
        "test_seconds": test_seconds,
        "versions": {
            "chronos-forecasting": (
                importlib.metadata.version(
                    "chronos-forecasting"
                )
            ),
            "torch": torch.__version__,
        },
        "prediction_bundle": str(prediction_bundle_path),
    }
    audit_path = (
        output_root
        / "data_audits"
        / "rl4rs_chronos.json"
    )
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return table, forecasts, prediction, audit
