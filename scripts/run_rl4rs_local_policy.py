from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from slatesim.rl4rs import (
    load_response_panel_npz,
    load_rl4rs_item_info,
    load_rl4rs_slate_npz,
)
from slatesim.rl4rs_forecasting import (
    RL4RSForecastConfig,
    temporal_split,
)
from slatesim.rl4rs_local_policy import (
    run_rl4rs_local_policy_experiment,
)


def _bundle_key(model: str) -> str:
    return model.replace("-", "_").replace(".", "_")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("data/processed/rl4rs"),
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=Path(
            "data/raw/rl4rs/extracted/"
            "rl4rs_benchmark_materials/raw_data/"
            "item_info.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    arguments = parser.parse_args()

    forecast_table = pd.read_csv(
        arguments.output_root
        / "tables"
        / "table2_rl4rs_prediction.csv"
    )
    selected = forecast_table.sort_values(
        "validation_exposure_weighted_mae",
        kind="stable",
    ).iloc[0]
    with np.load(
        arguments.processed_root
        / "forecast_prediction_cubes.npz"
    ) as bundle:
        predictions = bundle[
            _bundle_key(str(selected["model"]))
        ]
    with np.load(
        arguments.processed_root
        / "slate_sl_behavior_probabilities.npz"
    ) as bundle:
        behavior = bundle["step_probabilities"]
    panel = load_response_panel_npz(
        arguments.processed_root
        / "slate_sl_response_panel.npz"
    )
    _, test_start = temporal_split(
        panel.purchases.shape[0],
        RL4RSForecastConfig(),
    )
    table, audit = run_rl4rs_local_policy_experiment(
        load_rl4rs_slate_npz(
            arguments.processed_root
            / "slate_sl_compact.npz"
        ),
        behavior,
        panel,
        predictions,
        load_rl4rs_item_info(arguments.items),
        test_start,
        arguments.output_root,
    )
    summary = (
        table.groupby(
            [
                "endpoint_policy",
                "endpoint_temperature",
                "mixture_mode",
                "alpha",
            ],
            as_index=False,
        )
        .agg(
            ess_fraction=("ess_fraction", "first"),
            mean_weight=("mean_weight", "first"),
            js=("self_normalized_js", "first"),
            diagnostic_gate=(
                "diagnostic_gate_passed",
                "first",
            ),
            conditional_positive_lcb=(
                "conditional_dual_positive_lcb",
                "first",
            ),
        )
    )
    print(summary.to_string(index=False))
    print(audit)


if __name__ == "__main__":
    main()
