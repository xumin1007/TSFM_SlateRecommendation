from pathlib import Path

from slatesim.reporting import validate_v1_artifacts


def test_committed_v1_artifacts_pass_cross_table_validation():
    artifact_root = (
        Path(__file__).parents[1] / "artifacts" / "v1"
    )

    result = validate_v1_artifacts(artifact_root)

    assert result["passed"] is True
    assert result["table_rows"] == {
        "table1": 8,
        "table2": 480,
        "table3": 18,
        "table4": 9,
    }
    assert result["expected_negative_results"] == {
        "obd_all_campaign_coverage_gate": False,
        "obd_women_campaign_coverage_gate": False,
        "bridge_rank_stable_across_sensitivity_grid": False,
    }
