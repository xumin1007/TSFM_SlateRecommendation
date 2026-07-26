from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from slatesim.e2_experiment import _aggregate_e2


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    arguments = parser.parse_args()
    root = arguments.output_root

    bridge = pd.read_csv(
        root
        / "replicates"
        / "cgpz_bridge_policy_value.csv"
    )
    structural = pd.read_csv(
        root
        / "replicates"
        / "structural_policy_value.csv"
    )
    bridge_table = _aggregate_e2(bridge)
    structural_table = _aggregate_e2(structural)
    bridge_table.to_csv(
        root
        / "tables"
        / "table2_cgpz_bridge_policy_value.csv",
        index=False,
    )
    structural_table.to_csv(
        root
        / "tables"
        / "table2_structural_policy_value.csv",
        index=False,
    )
    pd.concat(
        [bridge_table, structural_table],
        ignore_index=True,
    ).to_csv(
        root
        / "tables"
        / "table2_simulator_policy_value.csv",
        index=False,
    )
    print(
        "bridge rows:",
        len(bridge_table),
        "structural rows:",
        len(structural_table),
    )


if __name__ == "__main__":
    main()
