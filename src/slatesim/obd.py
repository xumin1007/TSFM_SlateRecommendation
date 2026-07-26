from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .ope import (
    dr_from_arrays,
    importance_weights_from_probabilities,
    ips_from_arrays,
    snips_from_arrays,
)

REQUIRED_COLUMNS = (
    "item_id",
    "position",
    "click",
    "propensity_score",
)


@dataclass(frozen=True)
class OBDCalibrationConfig:
    repetitions: int = 100
    sample_size: int = 50_000
    n_folds: int = 5
    random_seed: int = 12345
    ridge_penalty: float = 1e-6
    confidence_level: float = 0.95


def audit_campaign(
    behavior,
    reference,
    campaign: str,
) -> dict:
    for name, frame in (
        ("behavior", behavior),
        ("reference", reference),
    ):
        missing = set(REQUIRED_COLUMNS) - set(
            frame.columns
        )
        if missing:
            raise ValueError(
                f"{name} data missing columns: "
                f"{sorted(missing)}"
            )
        if len(frame) == 0:
            raise ValueError(
                f"{name} data must be non-empty"
            )

    behavior_probability = behavior[
        "propensity_score"
    ].to_numpy(dtype=float)
    reference_probability = reference[
        "propensity_score"
    ].to_numpy(dtype=float)
    if (
        not np.isfinite(behavior_probability).all()
        or (behavior_probability <= 0.0).any()
        or (behavior_probability > 1.0).any()
    ):
        raise ValueError(
            "behavior propensities must be finite "
            "and in (0, 1]"
        )
    if (
        not np.isfinite(reference_probability).all()
        or (reference_probability <= 0.0).any()
        or (reference_probability > 1.0).any()
    ):
        raise ValueError(
            "reference propensities must be finite "
            "and in (0, 1]"
        )

    target_probability = float(
        np.median(reference_probability)
    )
    if not np.allclose(
        reference_probability,
        target_probability,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "random-policy propensities are not constant"
        )
    n_actions = int(round(1.0 / target_probability))
    if not np.isclose(
        target_probability,
        1.0 / n_actions,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "random-policy propensity is not reciprocal "
            "of an integer action count"
        )

    for name, frame in (
        ("behavior", behavior),
        ("reference", reference),
    ):
        actions = frame["item_id"].to_numpy(
            dtype=int
        )
        positions = frame["position"].to_numpy(
            dtype=int
        )
        rewards = frame["click"].to_numpy(
            dtype=float
        )
        if (
            actions.min() < 0
            or actions.max() >= n_actions
        ):
            raise ValueError(
                f"{name} action outside [0, {n_actions})"
            )
        if not set(np.unique(positions)).issubset(
            {1, 2, 3}
        ):
            raise ValueError(
                f"{name} position outside {{1, 2, 3}}"
            )
        if not set(np.unique(rewards)).issubset(
            {0.0, 1.0}
        ):
            raise ValueError(
                f"{name} click outside {{0, 1}}"
            )

    reference_rewards = reference[
        "click"
    ].to_numpy(dtype=float)
    reference_standard_error = float(
        reference_rewards.std(ddof=1)
        / np.sqrt(reference_rewards.size)
    )
    return {
        "campaign": campaign,
        "behavior_rows": int(len(behavior)),
        "reference_rows": int(len(reference)),
        "n_actions": n_actions,
        "target_probability": target_probability,
        "behavior_action_min": int(
            behavior["item_id"].min()
        ),
        "behavior_action_max": int(
            behavior["item_id"].max()
        ),
        "positions": sorted(
            int(value)
            for value in behavior[
                "position"
            ].unique()
        ),
        "reference_value": float(
            reference_rewards.mean()
        ),
        "reference_standard_error": (
            reference_standard_error
        ),
    }


def _obd_feature_matrix(
    actions: np.ndarray,
    positions: np.ndarray,
    n_actions: int,
):
    from scipy.sparse import csr_matrix

    n = actions.size
    rows = np.repeat(np.arange(n), 2)
    columns = np.concatenate(
        [
            actions,
            n_actions + positions - 1,
        ]
    ).reshape(2, n).T.ravel()
    values = np.ones(rows.size, dtype=float)
    return csr_matrix(
        (
            values,
            (rows, columns),
        ),
        shape=(n, n_actions + 3),
    )


def cross_fitted_obd_dr(
    actions,
    positions,
    rewards,
    behavior_probability,
    target_probability,
    n_actions: int,
    n_folds: int = 5,
    fold_seed: int = 12345,
    ridge_penalty: float = 1e-6,
):
    from sklearn.linear_model import Ridge

    action_values = np.asarray(
        actions,
        dtype=int,
    )
    position_values = np.asarray(
        positions,
        dtype=int,
    )
    reward_values = np.asarray(
        rewards,
        dtype=float,
    )
    n = action_values.size
    if (
        position_values.shape != (n,)
        or reward_values.shape != (n,)
    ):
        raise ValueError(
            "OBD arrays must have equal one-dimensional shapes"
        )
    if (
        n < n_folds
        or n_folds < 2
        or n_actions < 1
    ):
        raise ValueError(
            "invalid cross-fitting or action count"
        )
    if (
        action_values.min() < 0
        or action_values.max() >= n_actions
        or not set(np.unique(position_values)).issubset(
            {1, 2, 3}
        )
    ):
        raise ValueError(
            "OBD actions or positions out of range"
        )

    weights = importance_weights_from_probabilities(
        behavior_probability,
        target_probability,
    )
    if weights.shape != (n,):
        raise ValueError(
            "probability arrays must match OBD rows"
        )
    target = np.asarray(
        target_probability,
        dtype=float,
    )
    expected_target_probability = 1.0 / n_actions
    if not np.allclose(
        target,
        expected_target_probability,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(
            "OBD DR currently requires a uniform target policy"
        )

    features = _obd_feature_matrix(
        action_values,
        position_values,
        n_actions,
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
        held_out = np.flatnonzero(
            fold_ids == fold
        )
        training = np.flatnonzero(
            fold_ids != fold
        )
        model = Ridge(
            alpha=ridge_penalty,
            fit_intercept=True,
            solver="lsqr",
            tol=1e-8,
        )
        model.fit(
            features[training],
            reward_values[training],
        )
        q_logged[held_out] = model.predict(
            features[held_out]
        )
        action_mean = float(
            np.mean(model.coef_[:n_actions])
        )
        position_coefficients = model.coef_[
            n_actions:
        ]
        q_target[held_out] = (
            float(model.intercept_)
            + action_mean
            + position_coefficients[
                position_values[held_out] - 1
            ]
        )

    return dr_from_arrays(
        reward_values,
        behavior_probability,
        target_probability,
        q_logged=q_logged,
        q_target=q_target,
    )


def read_obd_frame(path: str | Path):
    import pandas as pd

    return pd.read_csv(
        path,
        usecols=list(REQUIRED_COLUMNS),
        dtype={
            "item_id": "int16",
            "position": "int8",
            "click": "int8",
            "propensity_score": "float64",
        },
    )


def _campaign_seed(
    root_seed: int,
    campaign: str,
) -> int:
    digest = sha256(
        f"{root_seed}:{campaign}".encode()
    ).digest()
    return int.from_bytes(
        digest[:8],
        "little",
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


def calibrate_campaign(
    behavior,
    reference,
    campaign: str,
    config: OBDCalibrationConfig,
):
    import pandas as pd

    audit = audit_campaign(
        behavior,
        reference,
        campaign,
    )
    if len(behavior) < config.sample_size:
        raise ValueError(
            f"{campaign} has fewer than "
            f"{config.sample_size} behavior rows"
        )

    actions = behavior["item_id"].to_numpy(
        dtype=int,
        copy=False,
    )
    positions = behavior["position"].to_numpy(
        dtype=int,
        copy=False,
    )
    rewards = behavior["click"].to_numpy(
        dtype=float,
        copy=False,
    )
    behavior_probability = behavior[
        "propensity_score"
    ].to_numpy(dtype=float, copy=False)
    target_probability_value = audit[
        "target_probability"
    ]
    reference_value = audit["reference_value"]
    reference_standard_error = audit[
        "reference_standard_error"
    ]
    z_value = 1.96

    random = np.random.default_rng(
        _campaign_seed(
            config.random_seed,
            campaign,
        )
    )
    rows = []
    for repetition in range(config.repetitions):
        selected = random.choice(
            len(behavior),
            size=config.sample_size,
            replace=False,
        )
        sample_rewards = rewards[selected]
        sample_behavior_probability = (
            behavior_probability[selected]
        )
        sample_target_probability = np.full(
            config.sample_size,
            target_probability_value,
        )
        estimators = {
            "IPS": ips_from_arrays(
                sample_rewards,
                sample_behavior_probability,
                sample_target_probability,
            ),
            "SNIPS": snips_from_arrays(
                sample_rewards,
                sample_behavior_probability,
                sample_target_probability,
            ),
            "DR": cross_fitted_obd_dr(
                actions[selected],
                positions[selected],
                sample_rewards,
                sample_behavior_probability,
                sample_target_probability,
                n_actions=audit["n_actions"],
                n_folds=config.n_folds,
                fold_seed=(
                    config.random_seed + repetition
                ),
                ridge_penalty=(
                    config.ridge_penalty
                ),
            ),
        }
        for estimator_name, estimate in (
            estimators.items()
        ):
            error = (
                estimate.value - reference_value
            )
            combined_standard_error = float(
                np.sqrt(
                    estimate.standard_error**2
                    + reference_standard_error**2
                )
            )
            rows.append(
                {
                    "campaign": campaign,
                    "behavior_policy": "bts",
                    "target_policy": "random",
                    "repetition": repetition,
                    "estimator": estimator_name,
                    "on_policy_reference": (
                        reference_value
                    ),
                    "reference_se": (
                        reference_standard_error
                    ),
                    "estimate": estimate.value,
                    "standard_error": (
                        estimate.standard_error
                    ),
                    "ci_low": estimate.ci_low,
                    "ci_high": estimate.ci_high,
                    "error": error,
                    "combined_standard_error": (
                        combined_standard_error
                    ),
                    "covered": bool(
                        abs(error)
                        <= z_value
                        * combined_standard_error
                    ),
                    "ess": estimate.weights.ess,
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
                        estimate.weights.quantiles[
                            0.999
                        ]
                    ),
                    "failure": False,
                }
            )

    replicate_frame = pd.DataFrame(rows)
    summaries = []
    for estimator_name, group in (
        replicate_frame.groupby(
            "estimator",
            sort=True,
        )
    ):
        errors = group["error"].to_numpy(
            dtype=float
        )
        coverage_count = int(
            group["covered"].sum()
        )
        coverage = (
            coverage_count / len(group)
        )
        coverage_low, coverage_high = (
            _coverage_interval(
                coverage_count,
                len(group),
                config.confidence_level,
            )
        )
        summaries.append(
            {
                "campaign": campaign,
                "behavior_policy": "bts",
                "target_policy": "random",
                "estimator": estimator_name,
                "on_policy_reference": (
                    reference_value
                ),
                "reference_se": (
                    reference_standard_error
                ),
                "estimate": float(
                    group["estimate"].mean()
                ),
                "bias": float(errors.mean()),
                "rmse": float(
                    np.sqrt(np.mean(np.square(errors)))
                ),
                "coverage": float(coverage),
                "coverage_ci_low": coverage_low,
                "coverage_ci_high": coverage_high,
                "coverage_gate_passed": bool(
                    coverage_low
                    <= config.confidence_level
                    <= coverage_high
                ),
                "mean_ci_width": float(
                    (
                        group["ci_high"]
                        - group["ci_low"]
                    ).mean()
                ),
                "mean_ess": float(
                    group["ess"].mean()
                ),
                "mean_maximum_weight": float(
                    group["maximum_weight"].mean()
                ),
                "failure_rate": float(
                    group["failure"].mean()
                ),
                "repetitions": config.repetitions,
                "sample_size": config.sample_size,
            }
        )
    return (
        pd.DataFrame(summaries),
        replicate_frame,
        audit,
    )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)
    return digest.hexdigest()


def run_obd_calibration(
    data_root: str | Path,
    output_root: str | Path,
    config: OBDCalibrationConfig | None = None,
    archive_path: str | Path | None = None,
) -> tuple:
    import pandas as pd

    selected_config = (
        OBDCalibrationConfig()
        if config is None
        else config
    )
    data_root = Path(data_root)
    output_root = Path(output_root)
    table_dir = output_root / "tables"
    replicate_dir = output_root / "replicates"
    audit_dir = output_root / "data_audits"
    table_dir.mkdir(parents=True, exist_ok=True)
    replicate_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    audit_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    replicates = []
    campaign_audits = []
    for campaign in ("all", "men", "women"):
        behavior_path = (
            data_root
            / "bts"
            / campaign
            / f"{campaign}.csv"
        )
        reference_path = (
            data_root
            / "random"
            / campaign
            / f"{campaign}.csv"
        )
        raw_columns = list(
            pd.read_csv(
                behavior_path,
                nrows=0,
            ).columns
        )
        behavior = read_obd_frame(behavior_path)
        reference = read_obd_frame(reference_path)
        summary, replicate, audit = (
            calibrate_campaign(
                behavior,
                reference,
                campaign,
                selected_config,
            )
        )
        summaries.append(summary)
        replicates.append(replicate)
        audit.update(
            {
                "behavior_path": str(
                    behavior_path
                ),
                "reference_path": str(
                    reference_path
                ),
                "parsed_columns": list(
                    behavior.columns
                ),
                "raw_column_count": len(
                    raw_columns
                ),
                "user_feature_columns": [
                    column
                    for column in raw_columns
                    if column.startswith(
                        "user_feature_"
                    )
                ],
                "user_item_affinity_count": sum(
                    column.startswith(
                        "user-item_affinity_"
                    )
                    for column in raw_columns
                ),
            }
        )
        campaign_audits.append(audit)
        del behavior
        del reference

    summary_frame = pd.concat(
        summaries,
        ignore_index=True,
    )
    replicate_frame = pd.concat(
        replicates,
        ignore_index=True,
    )
    summary_path = (
        table_dir
        / "table4_obd_calibration.csv"
    )
    replicate_path = (
        replicate_dir
        / "obd_calibration.csv"
    )
    summary_frame.to_csv(
        summary_path,
        index=False,
    )
    replicate_frame.to_csv(
        replicate_path,
        index=False,
    )

    audit_document = {
        "dataset": "Open Bandit Dataset",
        "version": (
            data_root / "VERSION"
        ).read_text().strip(),
        "retrieved_on": "2026-07-26",
        "source_url": (
            "https://research.zozo.com/"
            "data_release/open_bandit_dataset.zip"
        ),
        "license": "CC BY 4.0",
        "config": asdict(selected_config),
        "campaigns": campaign_audits,
        "evidence_boundary": (
            "one-step scalar OPE calibration; "
            "not ordered-slate validation"
        ),
    }
    if archive_path is not None:
        archive = Path(archive_path)
        audit_document["archive"] = {
            "path": str(archive),
            "bytes": archive.stat().st_size,
            "sha256": _file_sha256(archive),
        }
    audit_path = audit_dir / "obd.json"
    audit_path.write_text(
        json.dumps(
            audit_document,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return (
        summary_frame,
        replicate_frame,
        audit_document,
    )
