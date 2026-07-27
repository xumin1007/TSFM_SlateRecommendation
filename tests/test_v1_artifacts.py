from pathlib import Path

from slatesim.reporting import validate_v1_artifacts


def test_committed_v1_artifacts_pass_cross_table_validation():
    artifact_root = (
        Path(__file__).parents[1] / "artifacts" / "v1"
    )

    result = validate_v1_artifacts(artifact_root)

    assert result["passed"] is True
    assert result["table_rows"] == {
        "table1": 2,
        "table2": 7,
        "table3": 30,
        "table4": 288,
        "table5": 18,
        "table6": 9,
    }
    assert result["expected_negative_results"] == {
        "rl4rs_new_policies_identified": False,
        "obd_all_campaign_coverage_gate": False,
        "obd_women_campaign_coverage_gate": False,
    }
