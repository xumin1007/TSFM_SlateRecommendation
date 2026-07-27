from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import logit

from .ope import (
    dr_from_arrays,
    ips_from_arrays,
    snips_from_arrays,
    weight_diagnostics,
)
from .rl4rs import (
    greedy_sequential_slate,
    RL4RSItemInfo,
    RL4RSResponsePanel,
    RL4RSSlateLog,
    sample_sequential_slate,
    sequential_slate_log_probability,
)


@dataclass(frozen=True)
class RL4RSOPEConfig:
    temperatures: tuple[float, ...] = (0.5, 1.0, 2.0)
    minimum_ess: float = 400.0
    minimum_ess_fraction: float = 0.01
    target_mc_slates: int = 128
    diagnostic_weight_caps: tuple[float, ...] = (
        10.0,
        100.0,
    )
    maximum_interaction_training_rows: int = 200_000
    random_seed: int = 12345


def log_period_indices(
    log: RL4RSSlateLog,
    panel: RL4RSResponsePanel,
) -> np.ndarray:
    origin = int(panel.bin_start[0])
    indices = (
        (log.timestamp - origin) // panel.bin_seconds
    ).astype(int)
    if (
        (indices < 0).any()
        or (indices >= panel.bin_start.size).any()
    ):
        raise ValueError(
            "RL4RS log timestamps fall outside response panel"
        )
    return indices


def joint_log_probability(
    step_probabilities: np.ndarray,
) -> np.ndarray:
    values = np.asarray(step_probabilities, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != 9
        or not np.isfinite(values).all()
        or (values <= 0.0).any()
        or (values > 1.0).any()
    ):
        raise ValueError(
            "behavior step probabilities must be N by 9 "
            "and lie in (0, 1]"
        )
    return np.log(values).sum(axis=1)


def item_pair_similarity(
    item_info: RL4RSItemInfo,
) -> np.ndarray:
    vectors = np.asarray(
        item_info.item_vectors,
        dtype=float,
    )
    norms = np.linalg.norm(vectors, axis=1)
    normalized = np.divide(
        vectors,
        norms[:, None],
        out=np.zeros_like(vectors),
        where=norms[:, None] > 0.0,
    )
    compact = normalized @ normalized.T
    maximum = int(item_info.item_ids.max())
    result = np.zeros(
        (maximum + 1, maximum + 1),
        dtype=float,
    )
    result[
        np.ix_(item_info.item_ids, item_info.item_ids)
    ] = compact
    np.fill_diagonal(result, 0.0)
    return result


def _score_cube(
    predictions: np.ndarray,
    item_info: RL4RSItemInfo,
) -> np.ndarray:
    values = np.asarray(predictions, dtype=float)
    if values.shape[1] != item_info.item_ids.size:
        raise ValueError(
            "forecast item dimension does not match metadata"
        )
    maximum = int(item_info.item_ids.max())
    result = np.zeros(
        (values.shape[0], maximum + 1),
        dtype=float,
    )
    result[:, item_info.item_ids] = logit(
        np.clip(values, 1e-5, 1.0 - 1e-5)
    )
    return result


def fit_interaction_strength(
    log: RL4RSSlateLog,
    panel: RL4RSResponsePanel,
    predictions: np.ndarray,
    item_info: RL4RSItemInfo,
    training_end: int,
    maximum_rows: int = 200_000,
) -> dict:
    period = log_period_indices(log, panel)
    eligible = np.flatnonzero(period < training_end)
    if eligible.size == 0:
        raise ValueError("no pre-test RL4RS rows")
    if eligible.size > maximum_rows:
        selection = np.linspace(
            0,
            eligible.size - 1,
            maximum_rows,
            dtype=int,
        )
        eligible = eligible[selection]
    pair = item_pair_similarity(item_info)
    item_index = np.full(
        int(item_info.item_ids.max()) + 1,
        -1,
        dtype=int,
    )
    item_index[item_info.item_ids] = np.arange(
        item_info.item_ids.size
    )
    slates = log.exposed_items[eligible]
    predicted = predictions[
        period[eligible, None],
        item_index[slates],
    ]
    feedback = log.feedback[eligible].astype(float)
    feature = np.empty_like(feedback, dtype=float)
    for position in range(9):
        other = np.delete(slates, position, axis=1)
        feature[:, position] = pair[
            slates[:, position, None],
            other,
        ].mean(axis=1)
    x = feature.reshape(-1)
    y = (feedback - predicted).reshape(-1)
    x_centered = x - x.mean()
    probability_coefficient = float(
        np.dot(x_centered, y)
        / (np.dot(x_centered, x_centered) + 1e-6)
    )
    mean_logit_slope = float(
        np.mean(
            np.clip(
                predicted * (1.0 - predicted),
                1e-4,
                None,
            )
        )
    )
    raw_logit_coefficient = (
        probability_coefficient / mean_logit_slope
    )
    coefficient = float(
        np.clip(raw_logit_coefficient, -5.0, 5.0)
    )
    return {
        "training_rows": int(eligible.size),
        "item_observations": int(x.size),
        "mean_pair_similarity": float(x.mean()),
        "probability_scale_coefficient": (
            probability_coefficient
        ),
        "raw_logit_coefficient": float(
            raw_logit_coefficient
        ),
        "interaction_strength": coefficient,
        "coefficient_bound": [-5.0, 5.0],
    }


def logged_rewards(
    log: RL4RSSlateLog,
    item_info: RL4RSItemInfo,
) -> np.ndarray:
    price = np.zeros(
        int(item_info.item_ids.max()) + 1,
        dtype=float,
    )
    price[item_info.item_ids] = item_info.prices
    return np.sum(
        price[log.exposed_items] * log.feedback,
        axis=1,
    )


def _logged_q(
    log: RL4RSSlateLog,
    period: np.ndarray,
    predictions: np.ndarray,
    item_info: RL4RSItemInfo,
) -> np.ndarray:
    item_index = np.full(
        int(item_info.item_ids.max()) + 1,
        -1,
        dtype=int,
    )
    item_index[item_info.item_ids] = np.arange(
        item_info.item_ids.size
    )
    prices = np.zeros(item_index.size, dtype=float)
    prices[item_info.item_ids] = item_info.prices
    return np.sum(
        prices[log.exposed_items]
        * predictions[
            period[:, None],
            item_index[log.exposed_items],
        ],
        axis=1,
    )


def _target_q_by_period(
    score_cube: np.ndarray,
    predictions: np.ndarray,
    item_info: RL4RSItemInfo,
    periods: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
    samples: int,
    pair_matrix: np.ndarray | None,
    interaction_strength: float,
) -> dict[int, float]:
    item_index = np.full(
        int(item_info.item_ids.max()) + 1,
        -1,
        dtype=int,
    )
    item_index[item_info.item_ids] = np.arange(
        item_info.item_ids.size
    )
    prices = np.zeros(item_index.size, dtype=float)
    prices[item_info.item_ids] = item_info.prices
    result = {}
    for period in np.unique(periods):
        values = []
        for _ in range(samples):
            slate = sample_sequential_slate(
                score_cube[period],
                item_info,
                rng,
                temperature=temperature,
                pair_matrix=pair_matrix,
                interaction_strength=(
                    interaction_strength
                ),
            )
            values.append(
                np.sum(
                    prices[slate]
                    * predictions[
                        period,
                        item_index[slate],
                    ]
                )
            )
        result[int(period)] = float(np.mean(values))
    return result


def _estimate_rows(
    policy: str,
    temperature: float | None,
    rewards: np.ndarray,
    behavior_probability: np.ndarray,
    target_probability: np.ndarray,
    q_logged: np.ndarray,
    q_target: np.ndarray,
    config: RL4RSOPEConfig,
) -> list[dict]:
    estimates = {
        "IPS": ips_from_arrays(
            rewards,
            behavior_probability,
            target_probability,
        ),
        "SNIPS": snips_from_arrays(
            rewards,
            behavior_probability,
            target_probability,
        ),
        "DR": dr_from_arrays(
            rewards,
            behavior_probability,
            target_probability,
            q_logged,
            q_target,
        ),
    }
    rows = []
    for estimator, estimate in estimates.items():
        ess_fraction = estimate.weights.ess / estimate.n
        identified = bool(
            estimate.weights.ess >= config.minimum_ess
            and ess_fraction
            >= config.minimum_ess_fraction
        )
        rows.append(
            {
                "policy": policy,
                "temperature": temperature,
                "estimator": estimator,
                "estimate": estimate.value,
                "standard_error": estimate.standard_error,
                "ci_low": estimate.ci_low,
                "ci_high": estimate.ci_high,
                "n": estimate.n,
                "ess": estimate.weights.ess,
                "ess_fraction": ess_fraction,
                "nonzero_weight_fraction": (
                    estimate.weights.nonzero_fraction
                ),
                "maximum_weight": (
                    estimate.weights.maximum
                ),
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
                "identification_status": (
                    "identified_by_prespecified_gate"
                    if identified
                    else "not_identified_by_log"
                ),
            }
        )
    return rows


def _capped_estimate_rows(
    policy: str,
    temperature: float,
    cap: float,
    rewards: np.ndarray,
    behavior_probability: np.ndarray,
    target_probability: np.ndarray,
    q_logged: np.ndarray,
    q_target: np.ndarray,
) -> list[dict]:
    weights = np.minimum(
        target_probability / behavior_probability,
        cap,
    )
    diagnostics = weight_diagnostics(weights)
    specifications = {}
    ips_scores = weights * rewards
    specifications["IPS"] = (
        float(ips_scores.mean()),
        ips_scores,
    )
    weight_sum = float(weights.sum())
    if weight_sum > 0.0:
        snips_value = float(
            np.sum(weights * rewards) / weight_sum
        )
        snips_scores = (
            snips_value
            + weights
            * (rewards - snips_value)
            / float(weights.mean())
        )
        specifications["SNIPS"] = (
            snips_value,
            snips_scores,
        )
    dr_scores = (
        q_target + weights * (rewards - q_logged)
    )
    specifications["DR"] = (
        float(dr_scores.mean()),
        dr_scores,
    )
    rows = []
    for estimator, (estimate, scores) in (
        specifications.items()
    ):
        standard_error = float(
            scores.std(ddof=1) / np.sqrt(scores.size)
        )
        rows.append(
            {
                "policy": policy,
                "temperature": temperature,
                "weight_cap": cap,
                "estimator": estimator,
                "estimate": estimate,
                "standard_error": standard_error,
                "ci_low": estimate
                - 1.96 * standard_error,
                "ci_high": estimate
                + 1.96 * standard_error,
                "n": int(scores.size),
                "ess": diagnostics.ess,
                "ess_fraction": (
                    diagnostics.ess / scores.size
                ),
                "nonzero_weight_fraction": (
                    diagnostics.nonzero_fraction
                ),
                "maximum_weight": diagnostics.maximum,
                "sensitivity_only": True,
            }
        )
    return rows


def run_rl4rs_slate_ope(
    log: RL4RSSlateLog,
    behavior_step_probabilities: np.ndarray,
    panel: RL4RSResponsePanel,
    predictions: np.ndarray,
    item_info: RL4RSItemInfo,
    test_start: int,
    output_root: Path,
    config: RL4RSOPEConfig | None = None,
):
    import pandas as pd

    selected = (
        RL4RSOPEConfig()
        if config is None
        else config
    )
    if behavior_step_probabilities.shape != (
        len(log),
        9,
    ):
        raise ValueError(
            "behavior probabilities do not align with log"
        )
    period_all = log_period_indices(log, panel)
    test_mask = period_all >= test_start
    if not test_mask.any():
        raise ValueError("RL4RS test window is empty")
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
    period = period_all[test_mask]
    behavior_log = joint_log_probability(
        behavior_step_probabilities[test_mask]
    )
    behavior_probability = np.exp(behavior_log)
    rewards = logged_rewards(test_log, item_info)
    q_logged = _logged_q(
        test_log,
        period,
        predictions,
        item_info,
    )
    interaction = fit_interaction_strength(
        log,
        panel,
        predictions,
        item_info,
        training_end=test_start,
        maximum_rows=(
            selected.maximum_interaction_training_rows
        ),
    )
    pair = item_pair_similarity(item_info)
    forecast_scores = _score_cube(
        predictions,
        item_info,
    )
    uniform_scores = np.zeros_like(forecast_scores)
    rows = []
    capped_rows = []
    # Exact null: use the same reconstructed behavior probability.
    rows.extend(
        _estimate_rows(
            "Logging-mu-null",
            None,
            rewards,
            behavior_probability,
            behavior_probability.copy(),
            q_logged,
            q_logged,
            selected,
        )
    )
    policy_specs = (
        ("Uniform-PL", uniform_scores, None, 0.0),
        ("Forecast-PL", forecast_scores, None, 0.0),
        (
            "Interaction-PL",
            forecast_scores,
            pair,
            interaction["interaction_strength"],
        ),
    )
    for policy_index, (
        policy_name,
        scores,
        pair_matrix,
        interaction_strength,
    ) in enumerate(policy_specs):
        for temperature_index, temperature in enumerate(
            selected.temperatures
        ):
            target_log = np.asarray(
                [
                    sequential_slate_log_probability(
                        slate,
                        scores[time_index],
                        item_info,
                        temperature=temperature,
                        pair_matrix=pair_matrix,
                        interaction_strength=(
                            interaction_strength
                        ),
                    )
                    for slate, time_index in zip(
                        test_log.exposed_items,
                        period,
                    )
                ]
            )
            target_probability = np.exp(target_log)
            rng = np.random.default_rng(
                selected.random_seed
                + 10_000 * policy_index
                + 100 * temperature_index
            )
            q_period = _target_q_by_period(
                scores,
                predictions,
                item_info,
                period,
                temperature,
                rng,
                selected.target_mc_slates,
                pair_matrix,
                interaction_strength,
            )
            q_target = np.asarray(
                [q_period[int(value)] for value in period]
            )
            rows.extend(
                _estimate_rows(
                    policy_name,
                    temperature,
                    rewards,
                    behavior_probability,
                    target_probability,
                    q_logged,
                    q_target,
                    selected,
                )
            )
            for cap in selected.diagnostic_weight_caps:
                capped_rows.extend(
                    _capped_estimate_rows(
                        policy_name,
                        temperature,
                        cap,
                        rewards,
                        behavior_probability,
                        target_probability,
                        q_logged,
                        q_target,
                    )
                )
    table = pd.DataFrame(rows)
    capped_table = pd.DataFrame(capped_rows)
    output_root = Path(output_root)
    table_path = (
        output_root
        / "tables"
        / "table3_rl4rs_slate_ope.csv"
    )
    diagnostic_path = (
        output_root
        / "data_audits"
        / "rl4rs_ope.json"
    )
    capped_path = (
        output_root
        / "diagnostics"
        / "rl4rs_capped_ope_sensitivity.csv"
    )
    recommendation_path = (
        output_root
        / "diagnostics"
        / "rl4rs_deterministic_recommendations.csv"
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    capped_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    table.to_csv(table_path, index=False)
    capped_table.to_csv(capped_path, index=False)

    item_index = np.full(
        int(item_info.item_ids.max()) + 1,
        -1,
        dtype=int,
    )
    item_index[item_info.item_ids] = np.arange(
        item_info.item_ids.size
    )
    prices = np.zeros(item_index.size, dtype=float)
    prices[item_info.item_ids] = item_info.prices
    recommendation_rows = []
    recommendation_specs = (
        ("Forecast-TopK", forecast_scores, None, 0.0),
        (
            "Interaction-TopK",
            forecast_scores,
            pair,
            interaction["interaction_strength"],
        ),
    )
    for time_index in np.unique(period):
        period_slates = test_log.exposed_items[
            period == time_index
        ]
        for (
            policy_name,
            scores,
            pair_matrix,
            interaction_strength,
        ) in recommendation_specs:
            slate = greedy_sequential_slate(
                scores[time_index],
                item_info,
                pair_matrix=pair_matrix,
                interaction_strength=interaction_strength,
            )
            recommendation_rows.append(
                {
                    "policy": policy_name,
                    "period_index": int(time_index),
                    "bin_start": int(
                        panel.bin_start[time_index]
                    ),
                    **{
                        f"item_{position + 1}": int(item)
                        for position, item in enumerate(slate)
                    },
                    "predicted_page_gmv": float(
                        np.sum(
                            prices[slate]
                            * predictions[
                                time_index,
                                item_index[slate],
                            ]
                        )
                    ),
                    "exact_logged_matches": int(
                        np.all(
                            period_slates == slate[None, :],
                            axis=1,
                        ).sum()
                    ),
                }
            )
    pd.DataFrame(recommendation_rows).to_csv(
        recommendation_path,
        index=False,
    )
    audit = {
        "experiment": "RL4RS full-slate OPE",
        "test_rows": int(test_mask.sum()),
        "test_start_period": int(test_start),
        "joint_behavior_log_probability": {
            "minimum": float(behavior_log.min()),
            "median": float(np.median(behavior_log)),
            "maximum": float(behavior_log.max()),
        },
        "interaction_fit": interaction,
        "official_propensity_definition": (
            "product of nine checkpoint-reconstructed, "
            "official layer-slice-normalized conditional "
            "probabilities; no newly trained propensity model"
        ),
        "gate": {
            "minimum_ess": selected.minimum_ess,
            "minimum_ess_fraction": (
                selected.minimum_ess_fraction
            ),
        },
        "identified_policy_temperature_pairs": (
            table.loc[
                table["identification_status"]
                == "identified_by_prespecified_gate",
                ["policy", "temperature"],
            ]
            .drop_duplicates()
            .to_dict(orient="records")
        ),
        "capped_weight_sensitivity": {
            "caps": list(
                selected.diagnostic_weight_caps
            ),
            "path": str(capped_path),
            "primary_analysis": False,
        },
        "deterministic_recommendations": {
            "path": str(recommendation_path),
            "rows": len(recommendation_rows),
            "exact_logged_matches": int(
                sum(
                    row["exact_logged_matches"]
                    for row in recommendation_rows
                )
            ),
            "ope_interpretation": (
                "recommendation/replay diagnostic only; "
                "not assigned IPS estimates"
            ),
        },
        "evidence_boundary": (
            "checkpoint-reconstructed propensities are not "
            "known randomized assignment probabilities"
        ),
    }
    diagnostic_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return table, audit
