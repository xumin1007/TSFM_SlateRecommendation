from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from .e2 import (
    calibrated_prediction_ladder,
    generate_panel_records,
    make_panel_contexts,
    policy_reward_values,
    replace_context_predictions,
)
from .environment import Environment
from .formal import formal_sim_config
from .formal import build_formal_world_and_panel
from .interaction_policy import (
    LearnedInteractionPolicy,
    OracleInteractionPolicy,
    fit_interaction_surrogate,
)
from .oracle import ExactOraclePolicy
from .policies import (
    LoggingPolicy,
    TopKByScore,
    UniformPolicy,
)
from .candidates import sample_candidate_set
from .world import World, generate_world


E2_SEEDS = (101, 202, 303)
E2_GAMMA_VALUES = (0.0, 0.25, 0.5, 1.0)


def _cgpz_bridge_inputs(
    raw_path: Path,
    forecast_path: Path,
    table1_path: Path,
    config,
):
    import pandas as pd

    raw = pd.read_csv(
        raw_path,
        parse_dates=["week"],
    ).sort_values(["sku", "week"])
    train = (
        raw.groupby("sku", group_keys=False)
        .head(70)
        .copy()
    )
    test = (
        raw.groupby("sku", group_keys=False)
        .tail(30)
        .copy()
    )
    skus = sorted(raw["sku"].unique())
    if skus != list(range(1, 45)):
        raise ValueError(
            "CGPZ bridge expects SKUs 1 through 44"
        )
    weeks = sorted(test["week"].unique())
    truth = (
        test.pivot(
            index="week",
            columns="sku",
            values="weekly_sales",
        )
        .loc[weeks, skus]
        .to_numpy(dtype=float)
    )
    category_names = sorted(
        raw["functionality"].unique()
    )
    category_lookup = {
        name: index
        for index, name in enumerate(category_names)
    }
    static = (
        raw.groupby("sku")
        .first()
        .loc[skus]
    )
    categories = np.asarray(
        [
            category_lookup[value]
            for value in static["functionality"]
        ],
        dtype=int,
    )
    item_base = np.log1p(
        train.groupby("sku")[
            "weekly_sales"
        ]
        .mean()
        .loc[skus]
        .to_numpy(dtype=float)
    )
    prices = (
        test.groupby("sku")["price"]
        .mean()
        .loc[skus]
        .to_numpy(dtype=float)
    )
    generated = generate_world(
        config,
        n_items=44,
        n_users=1_000,
    )
    world = World(
        item_category=categories,
        item_factors=generated.item_factors,
        item_base_demand=item_base,
        prices=prices,
        user_segment=generated.user_segment,
        user_factors=generated.user_factors,
        w_cat=generated.w_cat,
        category_complement=(
            generated.category_complement
        ),
    )

    forecast_frame = pd.read_csv(
        forecast_path,
        parse_dates=["week"],
    )
    table1 = pd.read_csv(table1_path)
    predictions = {}
    metadata = {}
    identity = [
        "model",
        "lane",
        "training_mode",
    ]
    for keys, group in forecast_frame.groupby(
        identity,
        sort=False,
    ):
        model, lane, training_mode = keys
        method = (
            f"{model}|{lane}|{training_mode}"
        )
        matrix = (
            group.pivot(
                index="week",
                columns="sku",
                values="predicted",
            )
            .loc[weeks, skus]
            .to_numpy(dtype=float)
        )
        predictions[method] = np.maximum(
            matrix,
            0.0,
        )
        row = table1.loc[
            (table1["model"] == model)
            & (table1["lane"] == lane)
            & (
                table1["training_mode"]
                == training_mode
            )
        ].iloc[0]
        metadata[method] = {
            "model": model,
            "lane": lane,
            "training_mode": training_mode,
            "prediction_wmape": float(row["wmape"]),
            "prediction_r2": float(row["r2"]),
            "prediction_mae": float(row["mae"]),
        }
    return (
        world,
        truth,
        predictions,
        metadata,
        [str(week.date()) for week in weeks],
        category_names,
    )


def _value_summary(values: np.ndarray) -> tuple[float, float]:
    return (
        float(values.mean()),
        float(
            values.std(ddof=1)
            / np.sqrt(values.size)
        ),
    )


def _policy_row(
    metadata: dict,
    gamma0: float,
    seed: int,
    policy: str,
    values: np.ndarray,
    logger_value: float,
    oracle_value: float,
    evidence_source: str = "cgpz_semi_synthetic",
    M: int = 44,
    epsilon: float = 0.10,
    alpha: float = 0.35,
    response_temperature: float = 1.0,
) -> dict:
    value, standard_error = _value_summary(values)
    return {
        "evidence_source": evidence_source,
        "demand_model": metadata["model"],
        "lane": metadata["lane"],
        "training_mode": metadata["training_mode"],
        "prediction_wmape": metadata[
            "prediction_wmape"
        ],
        "prediction_r2": metadata["prediction_r2"],
        "prediction_mae": metadata[
            "prediction_mae"
        ],
        "policy": policy,
        "gamma0": gamma0,
        "M": M,
        "K": 3,
        "epsilon": epsilon,
        "alpha": alpha,
        "response_temperature": response_temperature,
        "seed": seed,
        "rollout_value": value,
        "rollout_standard_error": standard_error,
        "n_contexts": int(values.size),
        "uplift_vs_logger": value - logger_value,
        "relative_uplift_vs_logger": (
            (value - logger_value)
            / abs(logger_value)
        ),
        "exact_regret_M": oracle_value - value,
        "oracle_certificate": "exhaustive",
    }


def _add_advantage_columns(frame):
    import pandas as pd

    keys = [
        "evidence_source",
        "demand_model",
        "lane",
        "training_mode",
        "gamma0",
        "M",
        "epsilon",
        "alpha",
        "response_temperature",
        "seed",
    ]
    topk = (
        frame.loc[frame["policy"] == "Top-K"]
        .set_index(keys)["rollout_value"]
    )
    frame = frame.copy()
    frame["advantage_over_topk"] = [
        row.rollout_value
        - topk.loc[
            tuple(getattr(row, key) for key in keys)
        ]
        for row in frame.itertuples()
    ]
    baseline_keys = [
        key for key in keys if key != "gamma0"
    ] + ["policy"]
    baseline = (
        frame.loc[frame["gamma0"] == 0.0]
        .set_index(baseline_keys)[
            "advantage_over_topk"
        ]
    )
    frame["interaction_change"] = [
        row.advantage_over_topk
        - baseline.loc[
            tuple(
                getattr(row, key)
                for key in baseline_keys
            )
        ]
        for row in frame.itertuples()
    ]
    return pd.DataFrame(frame)


def _aggregate_e2(replicates):
    import pandas as pd

    group_columns = [
        "evidence_source",
        "demand_model",
        "lane",
        "training_mode",
        "policy",
        "gamma0",
        "M",
        "K",
        "epsilon",
        "alpha",
        "response_temperature",
        "oracle_certificate",
    ]
    rows = []
    for keys, group in replicates.groupby(
        group_columns,
        sort=False,
        dropna=False,
    ):
        row = dict(zip(group_columns, keys))
        row.update(
            {
                "prediction_wmape": float(
                    group[
                        "prediction_wmape"
                    ].mean()
                ),
                "prediction_r2": float(
                    group["prediction_r2"].mean()
                ),
                "prediction_mae": float(
                    group[
                        "prediction_mae"
                    ].mean()
                ),
                "rollout_value": float(
                    group["rollout_value"].mean()
                ),
                "seed_standard_error": float(
                    group["rollout_value"].std(
                        ddof=1
                    )
                    / np.sqrt(len(group))
                ),
                "mean_within_seed_standard_error": float(
                    group[
                        "rollout_standard_error"
                    ].mean()
                ),
                "uplift_vs_logger": float(
                    group[
                        "uplift_vs_logger"
                    ].mean()
                ),
                "relative_uplift_vs_logger": float(
                    group[
                        "relative_uplift_vs_logger"
                    ].mean()
                ),
                "exact_regret_M": float(
                    group["exact_regret_M"].mean()
                ),
                "advantage_over_topk": float(
                    group[
                        "advantage_over_topk"
                    ].mean()
                ),
                "interaction_change": float(
                    group[
                        "interaction_change"
                    ].mean()
                ),
                "n_seeds": int(len(group)),
                "contexts_per_seed": int(
                    group["n_contexts"].iloc[0]
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run_cgpz_bridge_e2(
    raw_path: Path,
    forecast_path: Path,
    table1_path: Path,
    output_root: Path,
):
    import pandas as pd

    output_root = Path(output_root)
    config = formal_sim_config()
    (
        world,
        truth,
        predictions,
        metadata,
        weeks,
        category_names,
    ) = _cgpz_bridge_inputs(
        raw_path,
        forecast_path,
        table1_path,
        config,
    )
    candidate_set = np.arange(44)
    rows = []
    surrogate_rows = []
    for seed in E2_SEEDS:
        base_contexts = make_panel_contexts(
            world,
            config,
            truth,
            truth,
            M=44,
            seed=seed,
            contexts_per_time=20,
            candidate_set=candidate_set,
        )
        for gamma0 in E2_GAMMA_VALUES:
            environment = Environment(
                world,
                config,
                M=44,
                K=3,
                gamma0=gamma0,
                regime="gmv",
            )
            uniform_values = policy_reward_values(
                world,
                config,
                base_contexts,
                UniformPolicy(3),
                K=3,
                gamma0=gamma0,
                seed=seed + 11,
            )
            logger_values = policy_reward_values(
                world,
                config,
                base_contexts,
                LoggingPolicy(config, 3),
                K=3,
                gamma0=gamma0,
                seed=seed + 17,
            )
            oracle_values = policy_reward_values(
                world,
                config,
                base_contexts,
                ExactOraclePolicy(environment),
                K=3,
                gamma0=gamma0,
                seed=seed + 23,
            )
            logger_value = float(
                logger_values.mean()
            )
            oracle_value = float(
                oracle_values.mean()
            )
            base_records = generate_panel_records(
                world,
                config,
                truth,
                truth,
                M=44,
                K=3,
                gamma0=gamma0,
                n_records=3_000,
                seed=(
                    seed
                    + int(gamma0 * 10_000)
                    + 50_000
                ),
                candidate_set=candidate_set,
            )
            for method, prediction in predictions.items():
                method_contexts = (
                    replace_context_predictions(
                        base_contexts,
                        prediction,
                        config,
                    )
                )
                record_contexts = (
                    replace_context_predictions(
                        [
                            record.ctx
                            for record in base_records
                        ],
                        prediction,
                        config,
                    )
                )
                method_records = [
                    replace(record, ctx=context)
                    for record, context in zip(
                        base_records,
                        record_contexts,
                    )
                ]
                surrogate = fit_interaction_surrogate(
                    world,
                    method_records,
                    K=3,
                    rho_pos=config.rho_pos,
                    n_folds=5,
                    fold_seed=seed,
                    ridge_penalty=1e-6,
                )
                policies = {
                    "Uniform": uniform_values,
                    "Logging-mu": logger_values,
                    "Top-K": policy_reward_values(
                        world,
                        config,
                        method_contexts,
                        TopKByScore(3),
                        K=3,
                        gamma0=gamma0,
                        seed=seed + 31,
                    ),
                    "InteractionAware-Learned": (
                        policy_reward_values(
                            world,
                            config,
                            method_contexts,
                            LearnedInteractionPolicy(
                                world,
                                K=3,
                                surrogate=surrogate,
                                rho_pos=(
                                    config.rho_pos
                                ),
                            ),
                            K=3,
                            gamma0=gamma0,
                            seed=seed + 37,
                        )
                    ),
                    "InteractionAware-Oracle": (
                        policy_reward_values(
                            world,
                            config,
                            method_contexts,
                            OracleInteractionPolicy(
                                world,
                                K=3,
                                gamma0=gamma0,
                                rho_pos=(
                                    config.rho_pos
                                ),
                                click_intercept=(
                                    config.click_intercept
                                ),
                                response_temperature=(
                                    config.response_temperature
                                ),
                                lambda_u=config.lambda_u,
                                tau_buy=config.tau_buy,
                                reward_regime=(
                                    config.reward_regime
                                ),
                            ),
                            K=3,
                            gamma0=gamma0,
                            seed=seed + 41,
                        )
                    ),
                    "oracle_M": oracle_values,
                }
                for policy_name, values in policies.items():
                    rows.append(
                        _policy_row(
                            metadata[method],
                            gamma0,
                            seed,
                            policy_name,
                            values,
                            logger_value,
                            oracle_value,
                        )
                    )
                surrogate_rows.append(
                    {
                        "method": method,
                        "gamma0": gamma0,
                        "seed": seed,
                        **asdict(surrogate),
                        "estimated_interaction_strength": (
                            surrogate.interaction_strength
                        ),
                    }
                )
            print(
                f"CGPZ bridge seed={seed} "
                f"gamma0={gamma0} complete",
                flush=True,
            )

    replicates = _add_advantage_columns(
        pd.DataFrame(rows)
    )
    table = _aggregate_e2(replicates)
    table_dir = output_root / "tables"
    replicate_dir = output_root / "replicates"
    diagnostic_dir = output_root / "diagnostics"
    audit_dir = output_root / "data_audits"
    for directory in (
        table_dir,
        replicate_dir,
        diagnostic_dir,
        audit_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
    replicates.to_csv(
        replicate_dir
        / "cgpz_bridge_policy_value.csv",
        index=False,
    )
    table.to_csv(
        table_dir
        / "table2_cgpz_bridge_policy_value.csv",
        index=False,
    )
    pd.DataFrame(surrogate_rows).to_csv(
        diagnostic_dir
        / "cgpz_bridge_interaction_surrogates.csv",
        index=False,
    )
    audit = {
        "experiment": "E2 CGPZ semi-synthetic bridge",
        "candidate_items": 44,
        "test_weeks": weeks,
        "users_per_week_per_seed": 20,
        "seeds": list(E2_SEEDS),
        "gamma0": list(E2_GAMMA_VALUES),
        "interaction_training_records_per_cell": (
            3_000
        ),
        "category_names": category_names,
        "price_role": (
            "fixed per-SKU mean test-window listed price "
            "inside the simulator response"
        ),
        "methods": metadata,
        "simulator_config": asdict(config),
        "evidence_boundary": (
            "semi-synthetic simulator-internal GMV; "
            "not real CGPZ deployment uplift"
        ),
    }
    (
        audit_dir / "cgpz_bridge_e2.json"
    ).write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return table, replicates, audit


def _pairwise_reversal_rate(
    forecast_error: np.ndarray,
    policy_value: np.ndarray,
) -> float:
    reversals = []
    for left in range(forecast_error.size):
        for right in range(
            left + 1,
            forecast_error.size,
        ):
            error_difference = (
                forecast_error[left]
                - forecast_error[right]
            )
            value_difference = (
                policy_value[left]
                - policy_value[right]
            )
            if (
                error_difference == 0.0
                or value_difference == 0.0
            ):
                continue
            reversals.append(
                error_difference
                * value_difference
                > 0.0
            )
    return float(np.mean(reversals))


def run_cgpz_bridge_sensitivity(
    raw_path: Path,
    forecast_path: Path,
    table1_path: Path,
    output_root: Path,
):
    import pandas as pd
    from scipy.stats import kendalltau, spearmanr

    output_root = Path(output_root)
    alpha_values = (0.20, 0.35, 0.50)
    temperature_values = (0.75, 1.0, 1.25)
    rows = []
    for alpha in alpha_values:
        for temperature in temperature_values:
            config = formal_sim_config(
                alpha=alpha,
                response_temperature=temperature,
            )
            (
                world,
                truth,
                predictions,
                metadata,
                _,
                _,
            ) = _cgpz_bridge_inputs(
                raw_path,
                forecast_path,
                table1_path,
                config,
            )
            candidate_set = np.arange(44)
            for seed in E2_SEEDS:
                base_contexts = make_panel_contexts(
                    world,
                    config,
                    truth,
                    truth,
                    M=44,
                    seed=seed,
                    contexts_per_time=20,
                    candidate_set=candidate_set,
                )
                for method, prediction in predictions.items():
                    contexts = (
                        replace_context_predictions(
                            base_contexts,
                            prediction,
                            config,
                        )
                    )
                    values = policy_reward_values(
                        world,
                        config,
                        contexts,
                        TopKByScore(3),
                        K=3,
                        gamma0=0.5,
                        seed=seed + 701,
                    )
                    rows.append(
                        {
                            "alpha": alpha,
                            "response_temperature": (
                                temperature
                            ),
                            "gamma0": 0.5,
                            "seed": seed,
                            "method": method,
                            **metadata[method],
                            "rollout_value": float(
                                values.mean()
                            ),
                            "rollout_standard_error": float(
                                values.std(ddof=1)
                                / np.sqrt(values.size)
                            ),
                        }
                    )
    replicates = pd.DataFrame(rows)
    aggregate = (
        replicates.groupby(
            [
                "alpha",
                "response_temperature",
                "gamma0",
                "method",
                "model",
                "lane",
                "training_mode",
                "prediction_wmape",
                "prediction_r2",
                "prediction_mae",
            ],
            as_index=False,
            sort=False,
        )
        .agg(
            rollout_value=(
                "rollout_value",
                "mean",
            ),
            seed_standard_error=(
                "rollout_value",
                lambda values: values.std(ddof=1)
                / np.sqrt(len(values)),
            ),
        )
    )
    baseline = (
        aggregate.loc[
            (aggregate["alpha"] == 0.35)
            & (
                aggregate[
                    "response_temperature"
                ]
                == 1.0
            )
        ]
        .set_index("method")["rollout_value"]
    )
    summary_rows = []
    for (
        alpha,
        temperature,
    ), group in aggregate.groupby(
        ["alpha", "response_temperature"],
        sort=True,
    ):
        error = group[
            "prediction_wmape"
        ].to_numpy(dtype=float)
        value = group[
            "rollout_value"
        ].to_numpy(dtype=float)
        common = group["method"].tolist()
        baseline_values = baseline.loc[
            common
        ].to_numpy(dtype=float)
        summary_rows.append(
            {
                "alpha": alpha,
                "response_temperature": temperature,
                "gamma0": 0.5,
                "spearman_forecast_quality_policy_value": float(
                    spearmanr(-error, value).statistic
                ),
                "kendall_forecast_quality_policy_value": float(
                    kendalltau(-error, value).statistic
                ),
                "forecast_to_policy_pairwise_reversal_rate": (
                    _pairwise_reversal_rate(
                        error,
                        value,
                    )
                ),
                "policy_ranking_flip_rate_vs_main": (
                    _pairwise_reversal_rate(
                        -baseline_values,
                        value,
                    )
                ),
                "best_policy_input": group.loc[
                    group["rollout_value"].idxmax(),
                    "method",
                ],
            }
        )
    summary = pd.DataFrame(summary_rows)
    diagnostic_dir = output_root / "diagnostics"
    replicate_dir = output_root / "replicates"
    diagnostic_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    replicate_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    replicates.to_csv(
        replicate_dir
        / "cgpz_bridge_sensitivity.csv",
        index=False,
    )
    aggregate.to_csv(
        diagnostic_dir
        / "cgpz_bridge_sensitivity_aggregate.csv",
        index=False,
    )
    summary.to_csv(
        diagnostic_dir
        / "cgpz_bridge_rank_stability.csv",
        index=False,
    )
    return aggregate, summary


def _prediction_diagnostics(
    truth: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    from sklearn.metrics import (
        mean_absolute_error,
        r2_score,
    )

    denominator = np.abs(truth).sum()
    return {
        "prediction_wmape": float(
            np.abs(truth - predicted).sum()
            / denominator
        ),
        "prediction_r2": float(
            r2_score(
                truth.ravel(),
                predicted.ravel(),
            )
        ),
        "prediction_mae": float(
            mean_absolute_error(
                truth.ravel(),
                predicted.ravel(),
            )
        ),
    }


def run_structural_e2(
    output_root: Path,
):
    import pandas as pd

    output_root = Path(output_root)
    rows = []
    surrogate_rows = []
    ladder_rows = []
    for seed in E2_SEEDS:
        base_config = formal_sim_config(
            master_seed=seed
        )
        world, panel, demand_config = (
            build_formal_world_and_panel(
                base_config
            )
        )
        predictions, ladder_diagnostics = (
            calibrated_prediction_ladder(
                panel.demand,
                {
                    "Chronos-native-error": (
                        0.5202030837714948
                    ),
                    "RF-history-error": (
                        0.6898657875882237
                    ),
                },
                seed=seed + 5_000,
            )
        )
        method_metadata = {
            method: {
                "model": method,
                "lane": (
                    "structural_error_control"
                ),
                "training_mode": (
                    "oracle"
                    if method == "oracle_demand"
                    else "calibrated-log-noise"
                ),
                **_prediction_diagnostics(
                    panel.demand,
                    prediction,
                ),
            }
            for method, prediction in predictions.items()
        }
        for method, diagnostics in (
            ladder_diagnostics.items()
        ):
            ladder_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    **diagnostics,
                }
            )

        for M in (20, 50):
            candidate_rng = np.random.default_rng(
                seed + 10_000 + M
            )
            candidate_sets = np.stack(
                [
                    sample_candidate_set(
                        world,
                        M,
                        candidate_rng,
                    )
                    for _ in range(
                        panel.demand.shape[0]
                    )
                ]
            )
            for epsilon in (0.10, 0.20):
                config = replace(
                    base_config,
                    epsilon=epsilon,
                )
                base_contexts = make_panel_contexts(
                    world,
                    config,
                    panel.demand,
                    panel.demand,
                    M=M,
                    seed=seed,
                    contexts_per_time=2,
                    candidate_sets=candidate_sets,
                )
                for gamma0 in E2_GAMMA_VALUES:
                    environment = Environment(
                        world,
                        config,
                        M=M,
                        K=3,
                        gamma0=gamma0,
                        regime="gmv",
                    )
                    uniform_values = (
                        policy_reward_values(
                            world,
                            config,
                            base_contexts,
                            UniformPolicy(3),
                            K=3,
                            gamma0=gamma0,
                            seed=seed + 101,
                        )
                    )
                    logger_values = (
                        policy_reward_values(
                            world,
                            config,
                            base_contexts,
                            LoggingPolicy(
                                config,
                                3,
                            ),
                            K=3,
                            gamma0=gamma0,
                            seed=seed + 107,
                        )
                    )
                    oracle_values = (
                        policy_reward_values(
                            world,
                            config,
                            base_contexts,
                            ExactOraclePolicy(
                                environment
                            ),
                            K=3,
                            gamma0=gamma0,
                            seed=seed + 109,
                        )
                    )
                    logger_value = float(
                        logger_values.mean()
                    )
                    oracle_value = float(
                        oracle_values.mean()
                    )
                    base_records = (
                        generate_panel_records(
                            world,
                            config,
                            panel.demand,
                            panel.demand,
                            M=M,
                            K=3,
                            gamma0=gamma0,
                            n_records=3_000,
                            seed=(
                                seed
                                + 20_000
                                + M * 100
                                + int(
                                    epsilon * 1_000
                                )
                                + int(
                                    gamma0 * 10_000
                                )
                            ),
                            candidate_sets=(
                                candidate_sets
                            ),
                        )
                    )
                    for (
                        method,
                        prediction,
                    ) in predictions.items():
                        contexts = (
                            replace_context_predictions(
                                base_contexts,
                                prediction,
                                config,
                            )
                        )
                        record_contexts = (
                            replace_context_predictions(
                                [
                                    record.ctx
                                    for record
                                    in base_records
                                ],
                                prediction,
                                config,
                            )
                        )
                        method_records = [
                            replace(
                                record,
                                ctx=context,
                            )
                            for record, context in zip(
                                base_records,
                                record_contexts,
                            )
                        ]
                        surrogate = (
                            fit_interaction_surrogate(
                                world,
                                method_records,
                                K=3,
                                rho_pos=(
                                    config.rho_pos
                                ),
                                n_folds=5,
                                fold_seed=seed,
                                ridge_penalty=1e-6,
                            )
                        )
                        policies = {
                            "Uniform": uniform_values,
                            "Logging-mu": logger_values,
                            "Top-K": (
                                policy_reward_values(
                                    world,
                                    config,
                                    contexts,
                                    TopKByScore(3),
                                    K=3,
                                    gamma0=gamma0,
                                    seed=seed + 113,
                                )
                            ),
                            "InteractionAware-Learned": (
                                policy_reward_values(
                                    world,
                                    config,
                                    contexts,
                                    LearnedInteractionPolicy(
                                        world,
                                        K=3,
                                        surrogate=surrogate,
                                        rho_pos=(
                                            config.rho_pos
                                        ),
                                    ),
                                    K=3,
                                    gamma0=gamma0,
                                    seed=seed + 127,
                                )
                            ),
                            "InteractionAware-Oracle": (
                                policy_reward_values(
                                    world,
                                    config,
                                    contexts,
                                    OracleInteractionPolicy(
                                        world,
                                        K=3,
                                        gamma0=gamma0,
                                        rho_pos=(
                                            config.rho_pos
                                        ),
                                        click_intercept=(
                                            config.click_intercept
                                        ),
                                        response_temperature=(
                                            config.response_temperature
                                        ),
                                        lambda_u=(
                                            config.lambda_u
                                        ),
                                        tau_buy=(
                                            config.tau_buy
                                        ),
                                        reward_regime=(
                                            config.reward_regime
                                        ),
                                    ),
                                    K=3,
                                    gamma0=gamma0,
                                    seed=seed + 131,
                                )
                            ),
                            "oracle_M": oracle_values,
                        }
                        for (
                            policy_name,
                            values,
                        ) in policies.items():
                            rows.append(
                                _policy_row(
                                    method_metadata[
                                        method
                                    ],
                                    gamma0,
                                    seed,
                                    policy_name,
                                    values,
                                    logger_value,
                                    oracle_value,
                                    evidence_source=(
                                        "formal_structural_dgp"
                                    ),
                                    M=M,
                                    epsilon=epsilon,
                                    alpha=config.alpha,
                                    response_temperature=(
                                        config.response_temperature
                                    ),
                                )
                            )
                        surrogate_rows.append(
                            {
                                "seed": seed,
                                "M": M,
                                "epsilon": epsilon,
                                "gamma0": gamma0,
                                "method": method,
                                **asdict(surrogate),
                                "estimated_interaction_strength": (
                                    surrogate.interaction_strength
                                ),
                            }
                        )
                    print(
                        f"structural seed={seed} M={M} "
                        f"epsilon={epsilon} "
                        f"gamma0={gamma0} complete",
                        flush=True,
                    )
    replicates = _add_advantage_columns(
        pd.DataFrame(rows)
    )
    table = _aggregate_e2(replicates)
    table_dir = output_root / "tables"
    replicate_dir = output_root / "replicates"
    diagnostic_dir = output_root / "diagnostics"
    audit_dir = output_root / "data_audits"
    for directory in (
        table_dir,
        replicate_dir,
        diagnostic_dir,
        audit_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
    table.to_csv(
        table_dir
        / "table2_structural_policy_value.csv",
        index=False,
    )
    replicates.to_csv(
        replicate_dir
        / "structural_policy_value.csv",
        index=False,
    )
    pd.DataFrame(surrogate_rows).to_csv(
        diagnostic_dir
        / "structural_interaction_surrogates.csv",
        index=False,
    )
    pd.DataFrame(ladder_rows).to_csv(
        diagnostic_dir
        / "structural_prediction_ladder.csv",
        index=False,
    )
    bridge_path = (
        table_dir
        / "table2_cgpz_bridge_policy_value.csv"
    )
    if not bridge_path.exists():
        raise FileNotFoundError(
            "run the CGPZ E2 bridge before structural E2"
        )
    combined = pd.concat(
        [
            pd.read_csv(bridge_path),
            table,
        ],
        ignore_index=True,
    )
    combined.to_csv(
        table_dir
        / "table2_simulator_policy_value.csv",
        index=False,
    )
    audit = {
        "experiment": "E2 formal structural DGP",
        "seeds": list(E2_SEEDS),
        "M": [20, 50],
        "K": 3,
        "epsilon": [0.10, 0.20],
        "gamma0": list(E2_GAMMA_VALUES),
        "contexts_per_seed_cell": 200,
        "context_construction": (
            "two users per each of 100 weeks; "
            "one shared candidate set per week"
        ),
        "interaction_training_records_per_cell": (
            3_000
        ),
        "demand_config": asdict(demand_config),
        "evidence_boundary": (
            "formal structural simulator-internal GMV"
        ),
    }
    (
        audit_dir / "structural_e2.json"
    ).write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return table, replicates, combined, audit
