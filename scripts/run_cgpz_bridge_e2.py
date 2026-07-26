from argparse import ArgumentParser
from pathlib import Path

from slatesim.e2_experiment import run_cgpz_bridge_e2


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw/cgpz/data_raw.csv"),
    )
    parser.add_argument(
        "--forecasts",
        type=Path,
        default=Path(
            "artifacts/v1/forecasts/"
            "cgpz_test_forecasts.csv"
        ),
    )
    parser.add_argument(
        "--table1",
        type=Path,
        default=Path(
            "artifacts/v1/tables/"
            "table1_cgpz_prediction.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    arguments = parser.parse_args()

    table, _, _ = run_cgpz_bridge_e2(
        arguments.raw,
        arguments.forecasts,
        arguments.table1,
        arguments.output_root,
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
