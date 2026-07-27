from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .candidates import sample_candidate_set
from .e2 import (
    calibrated_prediction_ladder,
    generate_panel_records,
    make_panel_contexts,
    policy_reward_values,
)
from .formal import (
    build_formal_world_and_panel,
    formal_sim_config,
)
from .interaction_policy import (
    SequentialScorePolicy,
    fit_interaction_surrogate,
    public_relation_matrix,
)
from .ope import (
    cross_fitted_dr,
    ips,
    snips,
)
from .policies import LoggingPolicy


@dataclass(frozen=True)
class E3Config:
    repetitions: int = 30
    target_training_rows: int = 3_000
    evaluation_log_rows: int = 3_000
    rollout_contexts: int = 20_000
    n_folds: int = 5
    ridge_penalty: float = 1e-6
    dr_policy_samples: int = 8
    kl_contexts: int = 1_000
    confidence_level: float = 0.95


E3_CELLS = (
    {
        "cell": "main",
        "M": 20,
        "epsilon": 0.10,
    },
    {
        "cell": "overlap_pressure",
        "M": 50,
        "epsilon": 0.01,
    },
)


def e3_slate_features(
    world,
    context,
    slate,
) -> np.ndarray:
    slate = np.asarray(slate, dtype=int)
    local = {
        int(item): index
        for index, item in enumerate(context.R)
    }
    try:
        positions = np.asarray(
            [local[int(item)] for item in slate],
            dtype=int,
        )
    except KeyError as error:
        raise ValueError(
            "slate item outside candidate set"
        ) from error
    logging_scores = context.scores[positions]
    policy_scores = (
        context.scores[positions]
        if context.policy_scores is None
        else context.policy_scores[positions]
    )
    log_prices = np.log(world.prices[slate])
    relation = public_relation_matrix(
        world,
        context.R,
    )
    pair_values = []
    for left in range(slate.size):
        for right in range(left + 1, slate.size):
            pair_values.append(
                relation[
                    positions[left],
                    positions[right],
                ]
            )
    summary = np.asarray(
        [
            logging_scores.sum(),
            policy_scores.sum(),
            log_prices.sum(),
            np.mean(pair_values),
        ],
        dtype=float,
    )
    return np.concatenate(
        [
            logging_scores,
            policy_scores,
            log_prices,
            np.asarray(pair_values, dtype=float),
            summary,
        ]
    )


def _coverage_interval(
    successes: int,
    trials: int,
    confidence_level: float,
) -> tuple[float, float]:
    from scipy.stats import beta

    alpha = 1.0 - confidence_level
    lower = (
        0.0
        if successes == 0
        else float(
            beta.ppf(
                alpha / 2,
                successes,
                trials - successes + 1,
            )
        )
    )
    upper = (
        1.0
        if successes == trials
        else float(
            beta.ppf(
                1 - alpha / 2,
                successes + 1,
                trials - successes,
            )
        )
    )
    return lower, upper


def _target_logger_kl(
    target,
    logger,
    contexts,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    values = []
    for context in contexts:
        slate = target.sample(context, rng)
        values.append(
            target.log_probability(
                slate,
                context,
            )
            - logger.log_probability(
                slate,
                context,
            )
        )
    return float(np.mean(values))


def _estimator_row(
    cell: dict,
    repetition: int,
    target_name: str,
    estimator_name: str,
    estimate,
    reference_value: float,
    reference_standard_error: float,
    logger_kl: float,
    interaction_strength: float,
) -> dict:
    combined_standard_error = float(
        np.sqrt(
            estimate.standard_error**2
            + reference_standard_error**2
        )
    )
    covered = bool(
        abs(estimate.value - reference_value)
        <= 1.96 * combined_standard_error
    )
    return {
        **cell,
        "gamma0": 0.5,
        "K": 3,
        "repetition": repetition,
        "target_policy": target_name,
        "estimator": estimator_name,
        "rollout_reference": reference_value,
        "reference_standard_error": (
            reference_standard_error
        ),
        "estimate": estimate.value,
        "estimate_standard_error": (
            estimate.standard_error
        ),
        "ci_low": estimate.ci_low,
        "ci_high": estimate.ci_high,
        "error": estimate.value - reference_value,
        "covered": covered,
        "ci_width": (
            estimate.ci_high - estimate.ci_low
        ),
        "ess": estimate.weights.ess,
        "nonzero_weight_fraction": (
            estimate.weights.nonzero_fraction
        ),
        "maximum_weight": estimate.weights.maximum,
        "weight_q50": (
            estimate.weights.quantiles[0.5]
        ),
        "weight_q90": (
            estimate.weights.quantiles[0.9]
        ),
        "weight_q95": (
            estimate.weights.quantiles[0.95]
        ),
        "weight_q99": (
            estimate.weights.quantiles[0.99]
        ),
        "weight_q999": (
            estimate.weights.quantiles[0.999]
        ),
        "target_logger_kl": logger_kl,
        "learned_interaction_strength": (
            interaction_strength
        ),
        "failure": False,
        "failure_message": "",
    }


def _aggregate_e3(
    replicates,
    config: E3Config,
):
    import pandas as pd

    rows = []
    grouping = [
        "cell",
        "M",
        "epsilon",
        "gamma0",
        "K",
        "target_policy",
        "estimator",
    ]
    for keys, group in replicates.groupby(
        grouping,
        sort=False,
        dropna=False,
    ):
        details = dict(zip(grouping, keys))
        successful = group.loc[~group["failure"]]
        trials = len(successful)
        successes = int(
            successful["covered"].sum()
        )
        coverage = (
            successes / trials
            if trials
            else float("nan")
        )
        if trials:
            coverage_low, coverage_high = (
                _coverage_interval(
                    successes,
                    trials,
                    config.confidence_level,
                )
            )
        else:
            coverage_low = coverage_high = (
                float("nan")
            )
        rows.append(
            {
                **details,
                "rollout_reference": float(
                    successful[
                        "rollout_reference"
                    ].mean()
                ),
                "estimate": float(
                    successful["estimate"].mean()
                ),
                "bias": float(
                    successful["error"].mean()
                ),
                "rmse": float(
                    np.sqrt(
                        np.mean(
                            successful["error"] ** 2
                        )
                    )
                ),
                "coverage": coverage,
                "coverage_ci_low": coverage_low,
                "coverage_ci_high": coverage_high,
                "coverage_gate_passed": bool(
                    coverage_low
                    <= 0.95
                    <= coverage_high
                ),
                "mean_ci_width": float(
                    successful["ci_width"].mean()
                ),
                "mean_ess": float(
                    successful["ess"].mean()
                ),
                "mean_nonzero_weight_fraction": float(
                    successful[
                        "nonzero_weight_fraction"
                    ].mean()
                ),
                "mean_maximum_weight": float(
                    successful[
                        "maximum_weight"
                    ].mean()
                ),
                "mean_target_logger_kl": float(
                    successful[
                        "target_logger_kl"
                    ].mean()
                ),
                "failure_rate": float(
                    group["failure"].mean()
                ),
                "successful_repetitions": trials,
                "planned_repetitions": (
                    config.repetitions
                ),
                "evaluation_log_rows": (
                    config.evaluation_log_rows
                ),
            }
        )
    return pd.DataFrame(rows)


def run_structural_e3(
    output_root: Path,
    run_config: E3Config | None = None,
):
    import pandas as pd

    selected = (
        E3Config()
        if run_config is None
        else run_config
    )
    output_root = Path(output_root)
    rows = []
    training_rows = []
    for cell_index, cell in enumerate(E3_CELLS):
        config = formal_sim_config(
            master_seed=12345,
            epsilon=cell["epsilon"],
        )
        world, panel, _ = (
            build_formal_world_and_panel(config)
        )
        predictions, prediction_diagnostics = (
            calibrated_prediction_ladder(
                panel.demand,
                {
                    "RL4RS-validation-error": (
                        0.0578482567679464
                    )
                },
                seed=12_345,
            )
        )
        prediction = predictions[
            "RL4RS-validation-error"
        ]
        M = cell["M"]
        for repetition in range(
            selected.repetitions
        ):
            repetition_seed = (
                1_000_000 * (cell_index + 1)
                + repetition * 10_000
                + 12345
            )
            candidate_rng = np.random.default_rng(
                repetition_seed + 1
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
            training_records = (
                generate_panel_records(
                    world,
                    config,
                    panel.demand,
                    prediction,
                    M=M,
                    K=3,
                    gamma0=0.5,
                    n_records=(
                        selected.target_training_rows
                    ),
                    seed=repetition_seed + 101,
                    candidate_sets=candidate_sets,
                )
            )
            surrogate = fit_interaction_surrogate(
                world,
                training_records,
                K=3,
                rho_pos=config.rho_pos,
                n_folds=selected.n_folds,
                fold_seed=repetition_seed + 103,
                ridge_penalty=(
                    selected.ridge_penalty
                ),
            )
            logger = LoggingPolicy(config, 3)
            targets = {
                "Logging-mu-null": logger,
                "Stochastic-TopK": (
                    SequentialScorePolicy(
                        K=3,
                        temperature=1.0,
                    )
                ),
                "Stochastic-InteractionAware": (
                    SequentialScorePolicy(
                        K=3,
                        temperature=1.0,
                        world=world,
                        interaction_strength=(
                            surrogate.interaction_strength
                        ),
                    )
                ),
            }
            evaluation_records = (
                generate_panel_records(
                    world,
                    config,
                    panel.demand,
                    prediction,
                    M=M,
                    K=3,
                    gamma0=0.5,
                    n_records=(
                        selected.evaluation_log_rows
                    ),
                    seed=repetition_seed + 201,
                    candidate_sets=candidate_sets,
                )
            )
            rollout_contexts = make_panel_contexts(
                world,
                config,
                panel.demand,
                prediction,
                M=M,
                seed=repetition_seed + 301,
                n_contexts=(
                    selected.rollout_contexts
                ),
                candidate_sets=candidate_sets,
            )
            kl_contexts = rollout_contexts[
                : selected.kl_contexts
            ]
            feature_fn = (
                lambda context, slate: (
                    e3_slate_features(
                        world,
                        context,
                        slate,
                    )
                )
            )
            training_rows.append(
                {
                    **cell,
                    "repetition": repetition,
                    **asdict(surrogate),
                    "estimated_interaction_strength": (
                        surrogate.interaction_strength
                    ),
                }
            )
            for target_index, (
                target_name,
                target,
            ) in enumerate(targets.items()):
                reference_values = (
                    policy_reward_values(
                        world,
                        config,
                        rollout_contexts,
                        target,
                        K=3,
                        gamma0=0.5,
                        seed=(
                            repetition_seed
                            + 401
                            + target_index
                        ),
                    )
                )
                reference_value = float(
                    reference_values.mean()
                )
                reference_standard_error = float(
                    reference_values.std(ddof=1)
                    / np.sqrt(
                        reference_values.size
                    )
                )
                logger_kl = _target_logger_kl(
                    target,
                    logger,
                    kl_contexts,
                    seed=(
                        repetition_seed
                        + 501
                        + target_index
                    ),
                )
                estimators = (
                    ("IPS", lambda: ips(
                        evaluation_records,
                        target,
                    )),
                    ("SNIPS", lambda: snips(
                        evaluation_records,
                        target,
                    )),
                    (
                        "DR",
                        lambda: cross_fitted_dr(
                            evaluation_records,
                            target,
                            feature_fn=feature_fn,
                            n_folds=(
                                selected.n_folds
                            ),
                            fold_seed=(
                                repetition_seed
                                + 601
                                + target_index
                            ),
                            ridge_penalty=(
                                selected.ridge_penalty
                            ),
                            n_policy_samples=(
                                selected.dr_policy_samples
                            ),
                        ),
                    ),
                )
                for estimator_name, estimator in estimators:
                    try:
                        estimate = estimator()
                        rows.append(
                            _estimator_row(
                                cell,
                                repetition,
                                target_name,
                                estimator_name,
                                estimate,
                                reference_value,
                                reference_standard_error,
                                logger_kl,
                                (
                                    surrogate.interaction_strength
                                ),
                            )
                        )
                    except Exception as error:
                        rows.append(
                            {
                                **cell,
                                "gamma0": 0.5,
                                "K": 3,
                                "repetition": (
                                    repetition
                                ),
                                "target_policy": (
                                    target_name
                                ),
                                "estimator": (
                                    estimator_name
                                ),
                                "rollout_reference": (
                                    reference_value
                                ),
                                "reference_standard_error": (
                                    reference_standard_error
                                ),
                                "target_logger_kl": (
                                    logger_kl
                                ),
                                "learned_interaction_strength": (
                                    surrogate.interaction_strength
                                ),
                                "failure": True,
                                "failure_message": str(
                                    error
                                ),
                            }
                        )
            print(
                f"E3 cell={cell['cell']} "
                f"repetition={repetition + 1}/"
                f"{selected.repetitions} complete",
                flush=True,
            )
            del rollout_contexts
            del evaluation_records
            del training_records

    replicates = pd.DataFrame(rows)
    table = _aggregate_e3(
        replicates,
        selected,
    )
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
        / "table5_structural_ope.csv",
        index=False,
    )
    replicates.to_csv(
        replicate_dir
        / "simulator_ope.csv",
        index=False,
    )
    pd.DataFrame(training_rows).to_csv(
        diagnostic_dir
        / "e3_interaction_training.csv",
        index=False,
    )
    audit = {
        "experiment": "E3 simulator OPE",
        "config": asdict(selected),
        "cells": list(E3_CELLS),
        "prediction_control": (
            prediction_diagnostics[
                "RL4RS-validation-error"
            ]
        ),
        "prediction_error_definition": (
            "RL4RS RandomForest held-out purchase-count WMAPE, "
            "used as a synthetic forecast-noise control"
        ),
        "target_policy_training": (
            "independent training log per repetition"
        ),
        "weight_clipping": None,
        "evidence_boundary": (
            "ordered-slate OPE inside the formal simulator"
        ),
    }
    (
        audit_dir / "structural_e3.json"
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
