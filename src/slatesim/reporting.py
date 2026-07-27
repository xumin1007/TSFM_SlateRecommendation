from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"not a serialized boolean: {value}")


def _finite(
    rows: list[dict[str, str]],
    columns: tuple[str, ...],
) -> bool:
    return all(
        math.isfinite(float(row[column]))
        for row in rows
        for column in columns
    )


def _policy_order_is_valid(
    rows: list[dict[str, str]],
) -> bool:
    group_columns = (
        "evidence_source",
        "demand_model",
        "lane",
        "training_mode",
        "gamma0",
        "M",
        "K",
        "epsilon",
        "alpha",
        "response_temperature",
    )
    groups: dict[tuple[str, ...], dict[str, float]] = {}
    for row in rows:
        key = tuple(row[column] for column in group_columns)
        groups.setdefault(key, {})[row["policy"]] = float(
            row["rollout_value"]
        )
    required = {
        "InteractionAware-Learned",
        "InteractionAware-Oracle",
        "oracle_M",
    }
    if not groups or any(
        not required.issubset(values)
        for values in groups.values()
    ):
        return False
    tolerance = 1e-10
    return all(
        values["InteractionAware-Learned"]
        <= values["InteractionAware-Oracle"] + tolerance
        and values["InteractionAware-Oracle"]
        <= values["oracle_M"] + tolerance
        for values in groups.values()
    )


def validate_v1_artifacts(artifact_root: Path) -> dict:
    """Validate the RL4RS-primary V1 result bundle."""
    artifact_root = Path(artifact_root)
    table_dir = artifact_root / "tables"
    tables = {
        "table1": _read_csv(
            table_dir / "table1_rl4rs_data_audit.csv"
        ),
        "table2": _read_csv(
            table_dir / "table2_rl4rs_prediction.csv"
        ),
        "table3": _read_csv(
            table_dir / "table3_rl4rs_slate_ope.csv"
        ),
        "table4": _read_csv(
            table_dir
            / "table4_structural_policy_value.csv"
        ),
        "table5": _read_csv(
            table_dir / "table5_structural_ope.csv"
        ),
        "table6": _read_csv(
            table_dir / "table6_obd_calibration.csv"
        ),
    }
    table_rows = {
        name: len(rows) for name, rows in tables.items()
    }
    data_rows = tables["table1"]
    prediction_rows = tables["table2"]
    rl4rs_ope_rows = tables["table3"]
    policy_rows = tables["table4"]
    structural_ope_rows = tables["table5"]
    obd_rows = tables["table6"]

    capped_rows = _read_csv(
        artifact_root
        / "diagnostics"
        / "rl4rs_capped_ope_sensitivity.csv"
    )
    recommendation_rows = _read_csv(
        artifact_root
        / "diagnostics"
        / "rl4rs_deterministic_recommendations.csv"
    )
    propensity = _read_json(
        artifact_root
        / "data_audits"
        / "rl4rs_propensity.json"
    )
    formal = _read_json(
        artifact_root
        / "data_audits"
        / "formal_dgp.json"
    )

    logger_null = [
        row
        for row in rl4rs_ope_rows
        if row["policy"] == "Logging-mu-null"
    ]
    new_policy_rows = [
        row
        for row in rl4rs_ope_rows
        if row["policy"] != "Logging-mu-null"
    ]
    structural_null = [
        row
        for row in structural_ope_rows
        if row["target_policy"] == "Logging-mu-null"
    ]
    all_campaign = [
        row for row in obd_rows if row["campaign"] == "all"
    ]
    men_campaign = [
        row for row in obd_rows if row["campaign"] == "men"
    ]
    women_campaign = [
        row
        for row in obd_rows
        if row["campaign"] == "women"
    ]

    expected_negative_results = {
        "rl4rs_new_policies_identified": any(
            row["identification_status"]
            == "identified_by_prespecified_gate"
            for row in new_policy_rows
        ),
        "obd_all_campaign_coverage_gate": all(
            _as_bool(row["coverage_gate_passed"])
            for row in all_campaign
        ),
        "obd_women_campaign_coverage_gate": all(
            _as_bool(row["coverage_gate_passed"])
            for row in women_campaign
        ),
    }

    checks = {
        "expected_table_rows": table_rows
        == {
            "table1": 2,
            "table2": 7,
            "table3": 30,
            "table4": 288,
            "table5": 18,
            "table6": 9,
        },
        "rl4rs_data_audit_complete": (
            {row["dataset"] for row in data_rows}
            == {"Slate-SL", "Slate-RL"}
            and all(int(row["unique_items"]) == 283 for row in data_rows)
            and _finite(
                data_rows,
                (
                    "rows",
                    "feedback_rate",
                    "mean_logged_page_gmv",
                ),
            )
        ),
        "official_propensity_reconstructed": (
            int(propensity["rows"]) == 937_949
            and int(propensity["steps"]) == 9
            and propensity["checkpoint_output_actions"] == 382
            and "no replacement model was trained"
            in propensity["probability_reconstruction"]
        ),
        "prediction_rows_complete": (
            {row["model"] for row in prediction_rows}
            == {
                "Historical-Mean",
                "Last",
                "Seasonal-Naive-7",
                "EWMA-0.30",
                "Ridge-AR",
                "RandomForest-AR",
                "Chronos-2-small",
            }
            and _finite(
                prediction_rows,
                (
                    "validation_exposure_weighted_mae",
                    "exposure_weighted_mae",
                    "exposure_weighted_rmse",
                    "brier_score",
                    "count_wmape",
                ),
            )
        ),
        "rl4rs_logger_null_is_exact": (
            len(logger_null) == 3
            and all(
                abs(float(row["ess"]) - 106_430.0)
                < 1e-8
                and abs(float(row["maximum_weight"]) - 1.0)
                < 1e-12
                and row["identification_status"]
                == "identified_by_prespecified_gate"
                for row in logger_null
            )
        ),
        "rl4rs_overlap_failure_retained": (
            len(new_policy_rows) == 27
            and all(
                row["identification_status"]
                == "not_identified_by_log"
                for row in new_policy_rows
            )
        ),
        "rl4rs_sensitivity_separate": (
            len(capped_rows) == 54
            and all(
                _as_bool(row["sensitivity_only"])
                for row in capped_rows
            )
            and {float(row["weight_cap"]) for row in capped_rows}
            == {10.0, 100.0}
        ),
        "rl4rs_recommendations_are_diagnostic": (
            len(recommendation_rows) > 0
            and all(
                int(row["exact_logged_matches"]) == 0
                for row in recommendation_rows
            )
        ),
        "formal_calibration_passed": (
            formal["all_passed"] is True
            and all(
                formal["demand_checks"].values()
            )
            and all(
                formal["response_calibration"][
                    "checks"
                ].values()
            )
        ),
        "structural_policy_complete": (
            len(policy_rows) == 288
            and all(int(row["n_seeds"]) == 3 for row in policy_rows)
            and _finite(
                policy_rows,
                (
                    "rollout_value",
                    "seed_standard_error",
                    "exact_regret_M",
                ),
            )
        ),
        "structural_policy_order_valid": (
            _policy_order_is_valid(policy_rows)
            and all(
                float(row["exact_regret_M"]) >= -1e-10
                for row in policy_rows
            )
        ),
        "structural_ope_complete": (
            len(structural_ope_rows) == 18
            and all(
                float(row["failure_rate"]) == 0.0
                and int(row["successful_repetitions"]) == 30
                and int(row["planned_repetitions"]) == 30
                for row in structural_ope_rows
            )
        ),
        "structural_logger_null_is_exact": (
            len(structural_null) == 6
            and all(
                abs(float(row["mean_ess"]) - 3_000.0)
                < 1e-8
                and abs(
                    float(row["mean_maximum_weight"]) - 1.0
                )
                < 1e-12
                and abs(
                    float(row["mean_target_logger_kl"])
                )
                < 1e-12
                for row in structural_null
            )
        ),
        "obd_completed_without_runtime_failures": (
            all(
                float(row["failure_rate"]) == 0.0
                and int(row["repetitions"]) == 100
                for row in obd_rows
            )
        ),
        "obd_expected_gate_pattern_retained": (
            len(all_campaign) == 3
            and len(men_campaign) == 3
            and len(women_campaign) == 3
            and all(
                not _as_bool(row["coverage_gate_passed"])
                for row in all_campaign + women_campaign
            )
            and all(
                _as_bool(row["coverage_gate_passed"])
                for row in men_campaign
            )
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "table_rows": table_rows,
        "expected_negative_results": (
            expected_negative_results
        ),
    }
