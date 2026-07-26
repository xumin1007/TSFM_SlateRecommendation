from argparse import ArgumentParser
from pathlib import Path

from slatesim.e2_experiment import run_structural_e2


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    arguments = parser.parse_args()

    table, _, _, _ = run_structural_e2(
        arguments.output_root
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
