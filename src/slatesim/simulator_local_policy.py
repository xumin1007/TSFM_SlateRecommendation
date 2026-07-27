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
)
from .exposure import examination_probs
from .formal import (
    build_formal_world_and_panel,
    formal_sim_config,
)
from .interaction_policy import (
    _slate_feature_matrix,
    enumerate_local_slates,
    fit_interaction_surrogate,
)
from .response import expected_reward


LOCAL_POLICY_BETAS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0)


@dataclass(frozen=True)
class SimulatorLocalPolicyConfig:
    repetitions: int = 20
    policy_training_rows: int = 2_000
    evaluation_rows: int = 3_000
    rollout_contexts: int = 10_000
    M: int = 10
    K: int = 3
    gamma0: float = 0.5
    epsilon: float = 0.10
    n_folds: int = 5
    ridge_penalty: float = 1e-6


def exact_logger_probabilities(
    scores: np.ndarray,
    local_slates: np.ndarray,
    epsilon: float,
    temperature: float,
) -> np.ndarray:
    """Enumerate the slate-level PL/uniform logging distribution."""
    logits = np.asarray(scores, dtype=float) / temperature
    slates = np.asarray(local_slates, dtype=int)
    shifted = logits - logits.max()
    exponentiated = np.exp(shifted)
    total = float(exponentiated.sum())
    first = exponentiated[slates[:, 0]]
    second = exponentiated[slates[:, 1]]
    third = exponentiated[slates[:, 2]]
    pl = (
        first
        / total
        * second
        / (total - first)
        * third
        / (total - first - second)
    )
    uniform = 1.0 / slates.shape[0]
    probabilities = (
        (1.0 - epsilon) * pl + epsilon * uniform
    )
    return probabilities / probabilities.sum()


def exponential_tilt_probabilities(
    logger_probabilities: np.ndarray,
    q_values: np.ndarray,
    betas: tuple[float, ...] = LOCAL_POLICY_BETAS,
) -> tuple[np.ndarray, float, float]:
    """Paper-style advantage tilt with a context-scale normalization."""
    logger = np.asarray(logger_probabilities, dtype=float)
    q = np.asarray(q_values, dtype=float)
    q_mean = float(np.sum(logger * q))
    q_sd = float(
        np.sqrt(
            np.sum(logger * np.square(q - q_mean))
        )
    )
    scale = max(q_sd, 1e-8)
    advantage = (q - q_mean) / scale
    beta_values = np.asarray(betas, dtype=float)
    log_unnormalized = (
        np.log(logger)[None, :]
        + advantage[None, :] / beta_values[:, None]
    )
    log_unnormalized -= log_unnormalized.max(
        axis=1,
        keepdims=True,
    )
    target = np.exp(log_unnormalized)
    target /= target.sum(axis=1, keepdims=True)
    return target, q_mean, scale


def _q_values(
    world,
    context,
    local_slates: np.ndarray,
    examination: np.ndarray,
    surrogate,
) -> np.ndarray:
    features = _slate_feature_matrix(
        world,
        context,
        local_slates,
        examination,
    )
    coefficients = np.asarray(
        [
            surrogate.base_coefficient,
            surrogate.price_coefficient,
            surrogate.pair_coefficient,
        ]
    )
    return surrogate.intercept + features @ coefficients


def _policy_arrays(
    world,
    context,
    local_slates: np.ndarray,
    examination: np.ndarray,
    surrogate,
    epsilon: float,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    logger = exact_logger_probabilities(
        context.scores,
        local_slates,
        epsilon,
        temperature,
    )
    q_values = _q_values(
        world,
        context,
        local_slates,
        examination,
        surrogate,
    )
    targets, q_mu, q_scale = (
        exponential_tilt_probabilities(
            logger,
            q_values,
        )
    )
    return logger, targets, q_values, q_mu, q_scale


def _local_slate_index(
    slate: np.ndarray,
    candidates: np.ndarray,
    slate_lookup: dict[tuple[int, ...], int],
) -> int:
    positions = {
        int(item): index
        for index, item in enumerate(candidates)
    }
    local = tuple(
        positions[int(item)] for item in slate
    )
    return slate_lookup[local]


def _distance_arrays(
    logger: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    log_ratio = np.log(targets / logger[None, :])
    kl = np.sum(targets * log_ratio, axis=1)
    mixture = 0.5 * (
        targets + logger[None, :]
    )
    js = 0.5 * (
        np.sum(
            targets * np.log(targets / mixture),
            axis=1,
        )
        + np.sum(
            logger[None, :]
            * np.log(logger[None, :] / mixture),
            axis=1,
        )
    )
    total_variation = 0.5 * np.sum(
        np.abs(targets - logger[None, :]),
        axis=1,
    )
    return kl, js, total_variation


def _evaluation_statistics(
    world,
    records,
    local_slates: np.ndarray,
    examination: np.ndarray,
    surrogate,
    config,
) -> dict[str, np.ndarray]:
    beta_count = len(LOCAL_POLICY_BETAS)
    n = len(records)
    rewards = np.asarray(
        [record.reward for record in records],
        dtype=float,
    )
    weights = np.empty((beta_count, n), dtype=float)
    q_logged = np.empty(n, dtype=float)
    q_mu = np.empty(n, dtype=float)
    q_pi = np.empty((beta_count, n), dtype=float)
    kl = np.empty((beta_count, n), dtype=float)
    js = np.empty((beta_count, n), dtype=float)
    tv = np.empty((beta_count, n), dtype=float)
    q_scale = np.empty(n, dtype=float)
    slate_lookup = {
        tuple(row.tolist()): index
        for index, row in enumerate(local_slates)
    }
    for index, record in enumerate(records):
        (
            logger,
            targets,
            q_values,
            q_mu[index],
            q_scale[index],
        ) = _policy_arrays(
            world,
            record.ctx,
            local_slates,
            examination,
            surrogate,
            config.epsilon,
            config.temperature,
        )
        logged_index = _local_slate_index(
            record.slate,
            record.ctx.R,
            slate_lookup,
        )
        weights[:, index] = (
            targets[:, logged_index]
            / logger[logged_index]
        )
        q_logged[index] = q_values[logged_index]
        q_pi[:, index] = targets @ q_values
        kl[:, index], js[:, index], tv[:, index] = (
            _distance_arrays(logger, targets)
        )
    return {
        "rewards": rewards,
        "weights": weights,
        "q_logged": q_logged,
        "q_mu": q_mu,
        "q_pi": q_pi,
        "q_scale": q_scale,
        "kl": kl,
        "js": js,
        "tv": tv,
    }


def _rollout_reference(
    world,
    contexts,
    local_slates: np.ndarray,
    examination: np.ndarray,
    surrogate,
    config,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    beta_count = len(LOCAL_POLICY_BETAS)
    differences = np.empty(
        (beta_count, len(contexts)),
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    for index, context in enumerate(contexts):
        logger, targets, _, _, _ = _policy_arrays(
            world,
            context,
            local_slates,
            examination,
            surrogate,
            config.epsilon,
            config.temperature,
        )
        logger_index = int(
            rng.choice(
                local_slates.shape[0],
                p=logger,
            )
        )
        logger_slate = context.R[
            local_slates[logger_index]
        ]
        logger_reward = expected_reward(
            world,
            logger_slate,
            context.log_demand,
            context.pref_row,
            examination,
            config,
            0.5,
            config.reward_regime,
        )
        for beta_index in range(beta_count):
            target_index = int(
                rng.choice(
                    local_slates.shape[0],
                    p=targets[beta_index],
                )
            )
            target_slate = context.R[
                local_slates[target_index]
            ]
            target_reward = expected_reward(
                world,
                target_slate,
                context.log_demand,
                context.pref_row,
                examination,
                config,
                0.5,
                config.reward_regime,
            )
            differences[beta_index, index] = (
                target_reward - logger_reward
            )
    means = differences.mean(axis=1)
    standard_errors = differences.std(
        axis=1,
        ddof=1,
    ) / np.sqrt(differences.shape[1])
    return means, standard_errors


def _estimator_results(
    statistics: dict[str, np.ndarray],
    references: np.ndarray,
    reference_standard_errors: np.ndarray,
    repetition: int,
) -> list[dict]:
    rewards = statistics["rewards"]
    logger_value = float(rewards.mean())
    rows = []
    for beta_index, beta in enumerate(
        LOCAL_POLICY_BETAS
    ):
        weights = statistics["weights"][beta_index]
        q_gain = (
            statistics["q_pi"][beta_index]
            - statistics["q_mu"]
        )
        residual = (
            rewards - statistics["q_logged"]
        )
        ips_scores = (weights - 1.0) * rewards
        snips_target = float(
            np.sum(weights * rewards)
            / np.sum(weights)
        )
        snips_estimate = snips_target - logger_value
        snips_scores = (
            weights
            / weights.mean()
            * (rewards - snips_target)
            - (rewards - logger_value)
            + snips_estimate
        )
        dr_scores = q_gain + (weights - 1.0) * residual
        estimators = (
            ("Delta-IPS", ips_scores),
            ("Delta-SNIPS", snips_scores),
            ("Delta-DR", dr_scores),
        )
        reference = float(references[beta_index])
        reference_se = float(
            reference_standard_errors[beta_index]
        )
        square_sum = float(np.square(weights).sum())
        ess = (
            float(weights.sum() ** 2 / square_sum)
            if square_sum > 0.0
            else 0.0
        )
        mean_kl = float(
            statistics["kl"][beta_index].mean()
        )
        lpi_objective = float(
            np.mean(
                q_gain
                - beta
                * statistics["q_scale"]
                * statistics["kl"][beta_index]
            )
        )
        for estimator, scores in estimators:
            estimate = float(scores.mean())
            standard_error = float(
                scores.std(ddof=1)
                / np.sqrt(scores.size)
            )
            combined_se = float(
                np.sqrt(
                    standard_error**2
                    + reference_se**2
                )
            )
            rows.append(
                {
                    "repetition": repetition,
                    "beta": beta,
                    "estimator": estimator,
                    "rollout_reference_gain": reference,
                    "reference_standard_error": reference_se,
                    "estimate_incremental_gmv": estimate,
                    "estimate_standard_error": standard_error,
                    "ci_low": estimate
                    - 1.96 * standard_error,
                    "ci_high": estimate
                    + 1.96 * standard_error,
                    "error": estimate - reference,
                    "covered": bool(
                        abs(estimate - reference)
                        <= 1.96 * combined_se
                    ),
                    "mean_weight": float(weights.mean()),
                    "ess": ess,
                    "ess_fraction": ess / weights.size,
                    "maximum_weight": float(weights.max()),
                    "weight_q999": float(
                        np.quantile(weights, 0.999)
                    ),
                    "exact_kl": mean_kl,
                    "exact_js": float(
                        statistics["js"][
                            beta_index
                        ].mean()
                    ),
                    "exact_total_variation": float(
                        statistics["tv"][
                            beta_index
                        ].mean()
                    ),
                    "estimated_q_gain": float(
                        q_gain.mean()
                    ),
                    "estimated_lpi_objective": (
                        lpi_objective
                    ),
                }
            )
    return rows


def _aggregate(replicates):
    import pandas as pd
    from scipy.stats import beta as beta_distribution

    rows = []
    for (beta, estimator), group in replicates.groupby(
        ["beta", "estimator"],
        sort=True,
    ):
        successes = int(group["covered"].sum())
        trials = len(group)
        coverage_low = (
            0.0
            if successes == 0
            else float(
                beta_distribution.ppf(
                    0.025,
                    successes,
                    trials - successes + 1,
                )
            )
        )
        coverage_high = (
            1.0
            if successes == trials
            else float(
                beta_distribution.ppf(
                    0.975,
                    successes + 1,
                    trials - successes,
                )
            )
        )
        rows.append(
            {
                "beta": beta,
                "estimator": estimator,
                "rollout_reference_gain": float(
                    group[
                        "rollout_reference_gain"
                    ].mean()
                ),
                "estimate_incremental_gmv": float(
                    group[
                        "estimate_incremental_gmv"
                    ].mean()
                ),
                "bias": float(group["error"].mean()),
                "rmse": float(
                    np.sqrt(
                        np.mean(np.square(group["error"]))
                    )
                ),
                "coverage": float(
                    group["covered"].mean()
                ),
                "coverage_ci_low": coverage_low,
                "coverage_ci_high": coverage_high,
                "nominal_coverage_in_interval": bool(
                    coverage_low <= 0.95 <= coverage_high
                ),
                "mean_estimate_standard_error": float(
                    group[
                        "estimate_standard_error"
                    ].mean()
                ),
                "mean_weight": float(
                    group["mean_weight"].mean()
                ),
                "mean_ess_fraction": float(
                    group["ess_fraction"].mean()
                ),
                "mean_maximum_weight": float(
                    group["maximum_weight"].mean()
                ),
                "mean_weight_q999": float(
                    group["weight_q999"].mean()
                ),
                "exact_kl": float(
                    group["exact_kl"].mean()
                ),
                "exact_js": float(
                    group["exact_js"].mean()
                ),
                "exact_total_variation": float(
                    group[
                        "exact_total_variation"
                    ].mean()
                ),
                "estimated_q_gain": float(
                    group["estimated_q_gain"].mean()
                ),
                "estimated_lpi_objective": float(
                    group[
                        "estimated_lpi_objective"
                    ].mean()
                ),
                "successful_repetitions": len(group),
            }
        )
    return pd.DataFrame(rows)


def run_simulator_local_policy_experiment(
    output_root: Path,
    run_config: SimulatorLocalPolicyConfig | None = None,
):
    import pandas as pd

    selected = (
        SimulatorLocalPolicyConfig()
        if run_config is None
        else run_config
    )
    output_root = Path(output_root)
    config = formal_sim_config(
        master_seed=12345,
        epsilon=selected.epsilon,
    )
    world, panel, _ = build_formal_world_and_panel(config)
    predictions, prediction_audit = (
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
    prediction = predictions["RL4RS-validation-error"]
    local_slates = enumerate_local_slates(
        selected.M,
        selected.K,
    )
    examination = examination_probs(
        selected.K,
        config.rho_pos,
    )
    rows = []
    training_rows = []
    for repetition in range(selected.repetitions):
        seed = 10_000_000 + repetition * 100_000
        candidate_rng = np.random.default_rng(seed + 1)
        candidate_sets = np.stack(
            [
                sample_candidate_set(
                    world,
                    selected.M,
                    candidate_rng,
                )
                for _ in range(panel.demand.shape[0])
            ]
        )
        training_records = generate_panel_records(
            world,
            config,
            panel.demand,
            prediction,
            M=selected.M,
            K=selected.K,
            gamma0=selected.gamma0,
            n_records=selected.policy_training_rows,
            seed=seed + 101,
            candidate_sets=candidate_sets,
        )
        surrogate = fit_interaction_surrogate(
            world,
            training_records,
            K=selected.K,
            rho_pos=config.rho_pos,
            n_folds=selected.n_folds,
            fold_seed=seed + 103,
            ridge_penalty=selected.ridge_penalty,
        )
        evaluation_records = generate_panel_records(
            world,
            config,
            panel.demand,
            prediction,
            M=selected.M,
            K=selected.K,
            gamma0=selected.gamma0,
            n_records=selected.evaluation_rows,
            seed=seed + 201,
            candidate_sets=candidate_sets,
        )
        statistics = _evaluation_statistics(
            world,
            evaluation_records,
            local_slates,
            examination,
            surrogate,
            config,
        )
        rollout_contexts = make_panel_contexts(
            world,
            config,
            panel.demand,
            prediction,
            M=selected.M,
            seed=seed + 301,
            n_contexts=selected.rollout_contexts,
            candidate_sets=candidate_sets,
        )
        references, reference_standard_errors = (
            _rollout_reference(
                world,
                rollout_contexts,
                local_slates,
                examination,
                surrogate,
                config,
                seed + 401,
            )
        )
        rows.extend(
            _estimator_results(
                statistics,
                references,
                reference_standard_errors,
                repetition,
            )
        )
        training_rows.append(
            {
                "repetition": repetition,
                **asdict(surrogate),
            }
        )
        print(
            "local simulator repetition "
            f"{repetition + 1}/"
            f"{selected.repetitions} complete",
            flush=True,
        )
    replicates = pd.DataFrame(rows)
    table = _aggregate(replicates)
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
        directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(
        table_dir
        / "table8_simulator_local_policy.csv",
        index=False,
    )
    replicates.to_csv(
        replicate_dir
        / "simulator_local_policy.csv",
        index=False,
    )
    pd.DataFrame(training_rows).to_csv(
        diagnostic_dir
        / "simulator_local_policy_training.csv",
        index=False,
    )
    audit = {
        "experiment": (
            "RL4RS-calibrated simulator local-policy OPE"
        ),
        "config": asdict(selected),
        "betas": list(LOCAL_POLICY_BETAS),
        "ordered_slates_enumerated": int(
            local_slates.shape[0]
        ),
        "policy": (
            "mu times exp(standardized Qhat advantage / beta)"
        ),
        "prediction_control": prediction_audit[
            "RL4RS-validation-error"
        ],
        "reward_surrogate_training": (
            "independent past logging-policy records"
        ),
        "coverage_definition": (
            "95% normal interval with OPE and finite-rollout "
            "reference standard errors combined"
        ),
        "evidence_boundary": (
            "simulator-internal truth under the "
            "RL4RS-calibrated structural DGP"
        ),
    }
    (
        audit_dir / "simulator_local_policy.json"
    ).write_text(
        json.dumps(audit, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return table, replicates, audit
