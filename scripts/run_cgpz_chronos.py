from argparse import ArgumentParser
from pathlib import Path

from slatesim.cgpz import run_chronos_cgpz


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/raw/cgpz/data_raw.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
    )
    parser.add_argument(
        "--model-cache-dir",
        type=Path,
        default=Path("data/models/huggingface"),
    )
    parser.add_argument(
        "--device",
        default="cpu",
    )
    arguments = parser.parse_args()

    table, _, _, _, _ = run_chronos_cgpz(
        raw_path=arguments.raw,
        output_root=arguments.output_root,
        model_path=arguments.model_path,
        model_cache_dir=arguments.model_cache_dir,
        device=arguments.device,
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
