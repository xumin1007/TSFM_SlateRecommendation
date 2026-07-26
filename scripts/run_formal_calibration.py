from argparse import ArgumentParser
from pathlib import Path

from slatesim.formal import run_formal_calibration


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/v1/data_audits/formal_dgp.json"
        ),
    )
    arguments = parser.parse_args()

    audit = run_formal_calibration(
        arguments.output
    )
    print(
        "demand:",
        audit["demand_checks"],
    )
    print(
        "response:",
        audit["response_calibration"]["checks"],
    )
    print("all_passed:", audit["all_passed"])


if __name__ == "__main__":
    main()
