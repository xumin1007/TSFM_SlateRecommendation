from argparse import ArgumentParser
from pathlib import Path

from slatesim.obd import run_obd_calibration


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            "data/raw/obd/open_bandit_dataset"
        ),
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(
            "data/raw/obd/"
            "open_bandit_dataset.zip"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    arguments = parser.parse_args()

    summary, _, _ = run_obd_calibration(
        data_root=arguments.data_root,
        output_root=arguments.output_root,
        archive_path=arguments.archive,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
