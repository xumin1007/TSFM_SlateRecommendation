from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .local_policy import (
    LocalPolicyGate,
    empirical_policy_distance,
    local_policy_gate,
    paired_incremental_estimates,
)
from .rl4rs import (
    RL4RSItemInfo,
    RL4RSResponsePanel,
    RL4RSSlateLog,
    sequential_slate_step_probabilities,
)
from .rl4rs_ope import (
    _score_cube,
    fit_interaction_strength,
    item_pair_similarity,
    log_period_indices,
    logged_rewards,
)


RL4RS_LOCAL_ALPHAS = (
    0.0,
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.50,
    1.0,
)


def _endpoint_step_probabilities(
    log: RL4RSSlateLog,
    periods: np.ndarray,
    scores: np.ndarray,
    item_info: RL4RSItemInfo,
    temperature: float,
    pair_matrix: np.ndarray | None,
    interaction_strength: float,
) -> np.ndarray:
    probabilities = np.empty(
        (len(log), 9),
        dtype=float,
    )
    for index, (slate, period) in enumerate(
        zip(log.exposed_items, periods)
    ):
        probabilities[index] = (
            sequential_slate_step_probabilities(
                slate,
                scores[period],
                item_info,
                temperature=temperature,
                pair_matrix=pair_matrix,
                interaction_strength=(
                    interaction_strength
                ),
            )
        )
    return probabilities


def _local_weights(
    behavior_step: np.ndarray,
    endpoint_step: np.ndarray,
    alpha: float,
    mixture_mode: str,
) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    step_ratio = endpoint_step / behavior_step
    endpoint_ratio = np.prod(step_ratio, axis=1)
    if mixture_mode == "slate":
        return (
            1.0 - alpha + alpha * endpoint_ratio
        )
    if mixture_mode == "step":
        return np.prod(
            1.0 - alpha + alpha * step_ratio,
            axis=1,
        )
    raise ValueError("unknown local mixture mode")


def run_rl4rs_local_policy_experiment(
    log: RL4RSSlateLog,
    behavior_step_probabilities: np.ndarray,
    panel: RL4RSResponsePanel,
    predictions: np.ndarray,
    item_info: RL4RSItemInfo,
    test_start: int,
    output_root: Path,
    gate: LocalPolicyGate | None = None,
):
    import pandas as pd

    selected_gate = (
        LocalPolicyGate() if gate is None else gate
    )
    periods_all = log_period_indices(log, panel)
    test_mask = periods_all >= test_start
    periods = periods_all[test_mask]
    test_log = RL4RSSlateLog(
        timestamp=log.timestamp[test_mask],
        session_id=log.session_id[test_mask],
        sequence_id=log.sequence_id[test_mask],
        exposed_items=log.exposed_items[test_mask],
        feedback=log.feedback[test_mask],
        behavior_policy_id=(
            log.behavior_policy_id[test_mask]
        ),
    )
    behavior_step = np.asarray(
        behavior_step_probabilities[test_mask],
        dtype=float,
    )
    rewards = logged_rewards(test_log, item_info)
    forecast_scores = _score_cube(
        predictions,
        item_info,
    )
    pair = item_pair_similarity(item_info)
    interaction = fit_interaction_strength(
        log,
        panel,
        predictions,
        item_info,
        training_end=test_start,
    )
    endpoint_specs = (
        (
            "Forecast-PL",
            1.0,
            None,
            0.0,
        ),
        (
            "Forecast-PL",
            2.0,
            None,
            0.0,
        ),
        (
            "Interaction-PL",
            1.0,
            pair,
            interaction["interaction_strength"],
        ),
        (
            "Interaction-PL",
            2.0,
            pair,
            interaction["interaction_strength"],
        ),
    )
    rows = []
    endpoint_audit = {}
    for endpoint_index, (
        policy,
        temperature,
        pair_matrix,
        interaction_strength,
    ) in enumerate(endpoint_specs):
        endpoint_step = _endpoint_step_probabilities(
            test_log,
            periods,
            forecast_scores,
            item_info,
            temperature,
            pair_matrix,
            interaction_strength,
        )
        endpoint_key = f"{policy}|T={temperature:g}"
        endpoint_audit[endpoint_key] = {
            "zero_step_probability_fraction": float(
                np.mean(endpoint_step == 0.0)
            ),
            "zero_joint_probability_fraction": float(
                np.mean(
                    np.prod(endpoint_step, axis=1)
                    == 0.0
                )
            ),
        }
        for mixture_mode in ("slate", "step"):
            for alpha_index, alpha in enumerate(
                RL4RS_LOCAL_ALPHAS
            ):
                weights = _local_weights(
                    behavior_step,
                    endpoint_step,
                    alpha,
                    mixture_mode,
                )
                metrics = empirical_policy_distance(
                    weights
                )
                admissible, gate_failures = (
                    local_policy_gate(
                        metrics,
                        selected_gate,
                    )
                )
                estimates = (
                    paired_incremental_estimates(
                        rewards,
                        weights,
                        periods,
                        bootstrap_repetitions=2_000,
                        bootstrap_seed=(
                            12345
                            + endpoint_index * 100_000
                            + (
                                10_000
                                if mixture_mode == "step"
                                else 0
                            )
                            + alpha_index
                        ),
                    )
                )
                estimate_lookup = {
                    estimate["estimator"]: estimate[
                        "estimate_incremental_gmv"
                    ]
                    for estimate in estimates
                }
                estimator_gap = abs(
                    estimate_lookup["Delta-IPS"]
                    - estimate_lookup["Delta-SNIPS"]
                )
                first_moment_gmv_offset = (
                    (metrics["mean_weight"] - 1.0)
                    * float(rewards.mean())
                )
                improvement = bool(
                    admissible
                    and all(
                        estimate[
                            "positive_cluster_lcb"
                        ]
                        and estimate[
                            "positive_bootstrap_lcb"
                        ]
                        for estimate in estimates
                    )
                )
                for estimate in estimates:
                    rows.append(
                        {
                            "endpoint_policy": policy,
                            "endpoint_temperature": temperature,
                            "mixture_mode": mixture_mode,
                            "alpha": alpha,
                            **metrics,
                            "logger_mean_gmv": float(
                                rewards.mean()
                            ),
                            "first_moment_gmv_offset": (
                                first_moment_gmv_offset
                            ),
                            "absolute_ips_snips_gap": (
                                estimator_gap
                            ),
                            "diagnostic_gate_passed": (
                                admissible
                            ),
                            "gate_failures": "|".join(
                                gate_failures
                            ),
                            **estimate,
                            "conditional_dual_positive_lcb": (
                                improvement
                            ),
                            "causal_improvement_supported": (
                                False
                            ),
                        }
                    )
    table = pd.DataFrame(rows)
    output_root = Path(output_root)
    table_path = (
        output_root
        / "tables"
        / "table7_rl4rs_local_policy.csv"
    )
    audit_path = (
        output_root
        / "data_audits"
        / "rl4rs_local_policy.json"
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    audit = {
        "experiment": "RL4RS local-policy neighbourhood",
        "reference_paper": (
            "Liang and Vlassis, Local Policy Improvement "
            "for Recommender Systems, arXiv:2212.11431v2"
        ),
        "test_rows": int(test_mask.sum()),
        "active_test_periods": int(
            np.unique(periods).size
        ),
        "alphas": list(RL4RS_LOCAL_ALPHAS),
        "mixture_modes": ["slate", "step"],
        "endpoints": endpoint_audit,
        "interaction_fit": interaction,
        "gate": asdict(selected_gate),
        "estimand": (
            "incremental page GMV relative to the logger"
        ),
        "uncertainty": (
            "20-active-day cluster sandwich with "
            "Student-t(19) critical value and "
            "2000-replicate day-cluster bootstrap"
        ),
        "evidence_boundary": (
            "official checkpoint reconstruction rather "
            "than known randomized assignment probability"
        ),
    }
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return table, audit
