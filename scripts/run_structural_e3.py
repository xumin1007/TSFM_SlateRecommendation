from argparse import ArgumentParser
from pathlib import Path

from slatesim.e3_experiment import (
    E3Config,
    run_structural_e3,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=30,
    )
    arguments = parser.parse_args()

    table, _, _ = run_structural_e3(
        arguments.output_root,
        E3Config(
            repetitions=arguments.repetitions
        ),
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
