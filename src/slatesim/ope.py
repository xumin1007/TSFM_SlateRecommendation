from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WeightDiagnostics:
    ess: float
    nonzero_fraction: float
    maximum: float
    quantiles: dict[float, float]


@dataclass(frozen=True)
class OPEEstimate:
    value: float
    standard_error: float
    ci_low: float
    ci_high: float
    n: int
    weights: WeightDiagnostics


def importance_weights(
    records,
    target_policy,
) -> np.ndarray:
    if not records:
        raise ValueError("records must be non-empty")

    values = []
    for record in records:
        propensity = float(record.propensity)
        if (
            not np.isfinite(propensity)
            or propensity <= 0.0
            or propensity > 1.0
        ):
            raise ValueError(
                "logging propensities must be finite and in (0, 1]"
            )
        target_log_probability = float(
            target_policy.log_probability(
                record.slate,
                record.ctx,
            )
        )
        if np.isnan(target_log_probability):
            raise ValueError(
                "target log probabilities must not be NaN"
            )
        if target_log_probability == -np.inf:
            values.append(0.0)
            continue
        if not np.isfinite(target_log_probability):
            raise ValueError(
                "target log probabilities must be finite or -inf"
            )
        values.append(
            np.exp(
                target_log_probability
                - np.log(propensity)
            )
        )

    weights = np.asarray(values, dtype=float)
    if not np.isfinite(weights).all():
        raise ValueError(
            "importance weights must be finite"
        )
    return weights


def weight_diagnostics(
    weights: np.ndarray,
) -> WeightDiagnostics:
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError(
            "weights must be a non-empty one-dimensional array"
        )
    weight_sum = float(weights.sum())
    square_sum = float(np.square(weights).sum())
    ess = (
        weight_sum * weight_sum / square_sum
        if square_sum > 0.0
        else 0.0
    )
    levels = (0.5, 0.9, 0.95, 0.99, 0.999)
    return WeightDiagnostics(
        ess=float(ess),
        nonzero_fraction=float(
            np.mean(weights > 0.0)
        ),
        maximum=float(weights.max()),
        quantiles={
            level: float(np.quantile(weights, level))
            for level in levels
        },
    )


def _estimate_from_scores(
    scores: np.ndarray,
    weights: np.ndarray,
    value: float | None = None,
) -> OPEEstimate:
    scores = np.asarray(scores, dtype=float)
    if (
        scores.ndim != 1
        or scores.size == 0
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "estimator scores must be finite and non-empty"
        )
    point = (
        float(scores.mean())
        if value is None
        else float(value)
    )
    standard_error = float(
        scores.std(ddof=1) / np.sqrt(scores.size)
    )
    return OPEEstimate(
        value=point,
        standard_error=standard_error,
        ci_low=point - 1.96 * standard_error,
        ci_high=point + 1.96 * standard_error,
        n=int(scores.size),
        weights=weight_diagnostics(weights),
    )


def importance_weights_from_probabilities(
    behavior_probability,
    target_probability,
) -> np.ndarray:
    behavior = np.asarray(
        behavior_probability,
        dtype=float,
    )
    target = np.asarray(
        target_probability,
        dtype=float,
    )
    if (
        behavior.ndim != 1
        or target.shape != behavior.shape
        or behavior.size == 0
    ):
        raise ValueError(
            "behavior and target probabilities must be "
            "non-empty one-dimensional arrays of equal length"
        )
    if (
        not np.isfinite(behavior).all()
        or (behavior <= 0.0).any()
        or (behavior > 1.0).any()
    ):
        raise ValueError(
            "behavior probabilities must be finite and in (0, 1]"
        )
    if (
        not np.isfinite(target).all()
        or (target < 0.0).any()
        or (target > 1.0).any()
    ):
        raise ValueError(
            "target probabilities must be finite and in [0, 1]"
        )
    weights = target / behavior
    if not np.isfinite(weights).all():
        raise ValueError(
            "importance weights must be finite"
        )
    return weights


def _array_rewards(
    rewards,
    expected_shape,
) -> np.ndarray:
    values = np.asarray(rewards, dtype=float)
    if (
        values.shape != expected_shape
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "rewards must be finite and match probability shape"
        )
    return values


def ips_from_arrays(
    rewards,
    behavior_probability,
    target_probability,
) -> OPEEstimate:
    weights = importance_weights_from_probabilities(
        behavior_probability,
        target_probability,
    )
    reward_values = _array_rewards(
        rewards,
        weights.shape,
    )
    return _estimate_from_scores(
        weights * reward_values,
        weights,
    )


def snips_from_arrays(
    rewards,
    behavior_probability,
    target_probability,
) -> OPEEstimate:
    weights = importance_weights_from_probabilities(
        behavior_probability,
        target_probability,
    )
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        raise ValueError(
            "SNIPS is undefined when all target weights are zero"
        )
    reward_values = _array_rewards(
        rewards,
        weights.shape,
    )
    point = float(
        np.sum(weights * reward_values) / weight_sum
    )
    influence = (
        weights
        * (reward_values - point)
        / float(weights.mean())
    )
    return _estimate_from_scores(
        point + influence,
        weights,
        value=point,
    )


def dr_from_arrays(
    rewards,
    behavior_probability,
    target_probability,
    q_logged,
    q_target,
) -> OPEEstimate:
    weights = importance_weights_from_probabilities(
        behavior_probability,
        target_probability,
    )
    reward_values = _array_rewards(
        rewards,
        weights.shape,
    )
    logged_predictions = np.asarray(
        q_logged,
        dtype=float,
    )
    target_predictions = np.asarray(
        q_target,
        dtype=float,
    )
    if (
        logged_predictions.shape != weights.shape
        or target_predictions.shape != weights.shape
        or not np.isfinite(logged_predictions).all()
        or not np.isfinite(target_predictions).all()
    ):
        raise ValueError(
            "DR predictions must be finite and match probability shape"
        )
    scores = (
        target_predictions
        + weights
        * (reward_values - logged_predictions)
    )
    return _estimate_from_scores(
        scores,
        weights,
    )


def ips(
    records,
    target_policy,
) -> OPEEstimate:
    weights = importance_weights(
        records,
        target_policy,
    )
    rewards = np.asarray(
        [record.reward for record in records],
        dtype=float,
    )
    return _estimate_from_scores(
        weights * rewards,
        weights,
    )


def snips(
    records,
    target_policy,
) -> OPEEstimate:
    weights = importance_weights(
        records,
        target_policy,
    )
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        raise ValueError(
            "SNIPS is undefined when all target weights are zero"
        )
    rewards = np.asarray(
        [record.reward for record in records],
        dtype=float,
    )
    point = float(
        np.sum(weights * rewards) / weight_sum
    )
    mean_weight = float(weights.mean())
    influence = (
        weights * (rewards - point) / mean_weight
    )
    pseudo_scores = point + influence
    return _estimate_from_scores(
        pseudo_scores,
        weights,
        value=point,
    )


def dr_from_predictions(
    records,
    target_policy,
    q_logged,
    q_target,
) -> OPEEstimate:
    weights = importance_weights(
        records,
        target_policy,
    )
    rewards = np.asarray(
        [record.reward for record in records],
        dtype=float,
    )
    logged_predictions = np.asarray(
        q_logged,
        dtype=float,
    )
    target_predictions = np.asarray(
        q_target,
        dtype=float,
    )
    expected_shape = rewards.shape
    if (
        logged_predictions.shape != expected_shape
        or target_predictions.shape != expected_shape
        or not np.isfinite(logged_predictions).all()
        or not np.isfinite(target_predictions).all()
    ):
        raise ValueError(
            "DR predictions must be finite and match record count"
        )
    scores = (
        target_predictions
        + weights * (rewards - logged_predictions)
    )
    return _estimate_from_scores(
        scores,
        weights,
    )


def default_slate_features(
    context,
    slate,
) -> np.ndarray:
    local_position = {
        int(item): index
        for index, item in enumerate(context.R)
    }
    try:
        scores = np.asarray(
            [
                context.scores[
                    local_position[int(item)]
                ]
                for item in np.asarray(slate)
            ],
            dtype=float,
        )
    except KeyError as error:
        raise ValueError(
            "slate contains an item outside the candidate set"
        ) from error

    pair_products = [
        scores[left] * scores[right]
        for left in range(scores.size)
        for right in range(left + 1, scores.size)
    ]
    summary = np.asarray(
        [
            scores.sum(),
            scores.mean(),
            scores.std(),
            scores.min(),
            scores.max(),
        ]
    )
    return np.concatenate(
        [
            scores,
            np.square(scores),
            summary,
            np.asarray(pair_products),
        ]
    )


def _design_matrix(
    features: np.ndarray,
) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    return np.column_stack(
        [
            np.ones(features.shape[0]),
            features,
        ]
    )


def _fit_ridge(
    features: np.ndarray,
    rewards: np.ndarray,
    penalty: float,
) -> np.ndarray:
    design = _design_matrix(features)
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0.0
    return np.linalg.solve(
        design.T @ design + regularizer,
        design.T @ rewards,
    )


def _predict_ridge(
    features: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray:
    return _design_matrix(features) @ coefficients


def cross_fitted_dr(
    records,
    target_policy,
    feature_fn=default_slate_features,
    n_folds: int = 5,
    fold_seed: int = 12345,
    ridge_penalty: float = 1e-6,
    n_policy_samples: int = 128,
) -> OPEEstimate:
    n = len(records)
    if n < n_folds or n_folds < 2:
        raise ValueError(
            "cross-fitting requires at least two folds "
            "and one record per fold"
        )
    if ridge_penalty < 0.0:
        raise ValueError(
            "ridge_penalty must be non-negative"
        )
    if n_policy_samples < 1:
        raise ValueError(
            "n_policy_samples must be positive"
        )

    rewards = np.asarray(
        [record.reward for record in records],
        dtype=float,
    )
    logged_features = np.stack(
        [
            feature_fn(record.ctx, record.slate)
            for record in records
        ]
    )
    if not np.isfinite(logged_features).all():
        raise ValueError(
            "reward-model features must be finite"
        )

    assignment_rng = np.random.default_rng(
        fold_seed
    )
    permutation = assignment_rng.permutation(n)
    fold_ids = np.empty(n, dtype=int)
    fold_ids[permutation] = (
        np.arange(n) % n_folds
    )

    q_logged = np.empty(n, dtype=float)
    q_target = np.empty(n, dtype=float)
    for fold in range(n_folds):
        held_out = np.flatnonzero(fold_ids == fold)
        training = np.flatnonzero(fold_ids != fold)
        coefficients = _fit_ridge(
            logged_features[training],
            rewards[training],
            ridge_penalty,
        )
        q_logged[held_out] = _predict_ridge(
            logged_features[held_out],
            coefficients,
        )

        policy_rng = np.random.default_rng(
            fold_seed + 1_000_003 * (fold + 1)
        )
        for index in held_out:
            context = records[index].ctx
            target_features = np.stack(
                [
                    feature_fn(
                        context,
                        target_policy.sample(
                            context,
                            policy_rng,
                        ),
                    )
                    for _ in range(n_policy_samples)
                ]
            )
            q_target[index] = float(
                _predict_ridge(
                    target_features,
                    coefficients,
                ).mean()
            )

    return dr_from_predictions(
        records,
        target_policy,
        q_logged=q_logged,
        q_target=q_target,
    )
