from argparse import ArgumentParser
from pathlib import Path

from slatesim.cgpz import run_classical_cgpz


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw/cgpz/data_raw.csv"),
    )
    parser.add_argument(
        "--processed",
        type=Path,
        default=Path(
            "data/raw/cgpz/data_processed.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    arguments = parser.parse_args()

    table, _, _, _ = run_classical_cgpz(
        raw_path=arguments.raw,
        processed_path=arguments.processed,
        output_root=arguments.output_root,
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
