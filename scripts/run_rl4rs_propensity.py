from argparse import ArgumentParser
from pathlib import Path

from slatesim.rl4rs import load_rl4rs_item_info
from slatesim.rl4rs_propensity import (
    reconstruct_official_propensities,
)


def main() -> None:
    parser = ArgumentParser()
    raw_root = Path(
        "data/raw/rl4rs/extracted/"
        "rl4rs_benchmark_materials/raw_data"
    )
    parser.add_argument(
        "--raw-log",
        type=Path,
        default=raw_root / "rl4rs_dataset_a_sl.csv",
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=raw_root / "item_info.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "data/raw/rl4rs/checkpoint/"
            "rl4rs_benchmark_materials/ope/"
            "logged_policy.h5"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/rl4rs/"
            "slate_sl_behavior_probabilities.npz"
        ),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path(
            "artifacts/v1/data_audits/"
            "rl4rs_propensity.json"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4_096,
    )
    arguments = parser.parse_args()
    probabilities, audit = (
        reconstruct_official_propensities(
            arguments.raw_log,
            load_rl4rs_item_info(arguments.items),
            arguments.checkpoint,
            arguments.output,
            arguments.audit,
            arguments.batch_size,
        )
    )
    print("shape:", probabilities.shape)
    print("step:", audit["step_probability"])
    print("joint:", audit["joint_log_probability"])


if __name__ == "__main__":
    main()
