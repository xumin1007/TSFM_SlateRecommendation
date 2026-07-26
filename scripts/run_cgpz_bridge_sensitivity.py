from argparse import ArgumentParser
from pathlib import Path

from slatesim.e2_experiment import (
    run_cgpz_bridge_sensitivity,
)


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

    _, summary = run_cgpz_bridge_sensitivity(
        arguments.raw,
        arguments.forecasts,
        arguments.table1,
        arguments.output_root,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
