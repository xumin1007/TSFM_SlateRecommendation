from __future__ import annotations

import csv
import math
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"not a serialized boolean: {value}")


def _finite(rows: list[dict[str, str]], columns: tuple[str, ...]) -> bool:
    return all(
        math.isfinite(float(row[column]))
        for row in rows
        for column in columns
    )


def _policy_order_is_valid(rows: list[dict[str, str]]) -> bool:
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
        not required.issubset(values) for values in groups.values()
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
    """Validate the committed V1 tables and declared negative results."""
    table_dir = artifact_root / "tables"
    tables = {
        "table1": _read_csv(
            table_dir / "table1_cgpz_prediction.csv"
        ),
        "table2": _read_csv(
            table_dir / "table2_simulator_policy_value.csv"
        ),
        "table3": _read_csv(
            table_dir / "table3_simulator_ope.csv"
        ),
        "table4": _read_csv(
            table_dir / "table4_obd_calibration.csv"
        ),
    }
    table_rows = {
        name: len(rows) for name, rows in tables.items()
    }
    table1 = tables["table1"]
    table2 = tables["table2"]
    table3 = tables["table3"]
    table4 = tables["table4"]

    sensitivity = _read_csv(
        artifact_root
        / "diagnostics"
        / "cgpz_bridge_rank_stability.csv"
    )
    all_campaign = [
        row for row in table4 if row["campaign"] == "all"
    ]
    women_campaign = [
        row for row in table4 if row["campaign"] == "women"
    ]
    men_campaign = [
        row for row in table4 if row["campaign"] == "men"
    ]
    null_rows = [
        row
        for row in table3
        if row["target_policy"] == "Logging-mu-null"
    ]
    bridge_rows = [
        row
        for row in table2
        if row["evidence_source"] == "cgpz_semi_synthetic"
    ]
    structural_rows = [
        row
        for row in table2
        if row["evidence_source"] == "formal_structural_dgp"
    ]

    expected_negative_results = {
        "obd_all_campaign_coverage_gate": all(
            _as_bool(row["coverage_gate_passed"])
            for row in all_campaign
        ),
        "obd_women_campaign_coverage_gate": all(
            _as_bool(row["coverage_gate_passed"])
            for row in women_campaign
        ),
        "bridge_rank_stable_across_sensitivity_grid": (
            len({row["best_policy_input"] for row in sensitivity})
            == 1
            and all(
                float(
                    row[
                        "spearman_forecast_quality_policy_value"
                    ]
                )
                > 0
                for row in sensitivity
            )
        ),
    }

    checks = {
        "expected_table_rows": table_rows
        == {
            "table1": 8,
            "table2": 480,
            "table3": 18,
            "table4": 9,
        },
        "prediction_rows_complete": (
            all(row["status"] == "ok" for row in table1)
            and {row["model"] for row in table1}
            >= {
                "Last",
                "Seasonal-Naive-4",
                "MA-4",
                "ETS-damped",
                "RandomForest",
                "Chronos-2-small",
            }
            and _finite(table1, ("wmape", "r2", "mae"))
        ),
        "policy_evidence_split_complete": (
            len(bridge_rows) == 192
            and len(structural_rows) == 288
            and all(int(row["n_seeds"]) == 3 for row in table2)
        ),
        "policy_values_finite": _finite(
            table2,
            (
                "rollout_value",
                "seed_standard_error",
                "exact_regret_M",
            ),
        ),
        "policy_regret_nonnegative": all(
            float(row["exact_regret_M"]) >= -1e-10
            for row in table2
        ),
        "learned_oracle_exact_order": _policy_order_is_valid(
            table2
        ),
        "simulator_ope_completed": (
            all(float(row["failure_rate"]) == 0.0 for row in table3)
            and all(
                row["successful_repetitions"]
                == row["planned_repetitions"]
                for row in table3
            )
            and all(
                _as_bool(row["coverage_gate_passed"])
                for row in table3
            )
        ),
        "simulator_null_is_exact": all(
            abs(float(row["mean_ess"]) - 3000.0) < 1e-9
            and abs(float(row["mean_maximum_weight"]) - 1.0)
            < 1e-12
            and abs(float(row["mean_target_logger_kl"]))
            < 1e-12
            for row in null_rows
        )
        and len(null_rows) == 6,
        "obd_completed_without_runtime_failures": (
            all(float(row["failure_rate"]) == 0.0 for row in table4)
            and all(int(row["repetitions"]) == 100 for row in table4)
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
        "bridge_sensitivity_failure_retained": (
            expected_negative_results[
                "bridge_rank_stable_across_sensitivity_grid"
            ]
            is False
            and any(
                float(
                    row[
                        "spearman_forecast_quality_policy_value"
                    ]
                )
                <= 0
                for row in sensitivity
            )
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "table_rows": table_rows,
        "expected_negative_results": expected_negative_results,
    }
