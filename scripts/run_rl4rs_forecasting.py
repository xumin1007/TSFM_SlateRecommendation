from argparse import ArgumentParser
from pathlib import Path

from slatesim.rl4rs import (
    load_response_panel_npz,
    load_rl4rs_item_info,
)
from slatesim.rl4rs_forecasting import (
    run_rl4rs_chronos,
    run_rl4rs_forecasting,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path(
            "data/processed/rl4rs/"
            "slate_sl_response_panel.npz"
        ),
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
    parser.add_argument(
        "--chronos",
        action="store_true",
    )
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=Path("data/models"),
    )
    arguments = parser.parse_args()
    panel = load_response_panel_npz(arguments.panel)
    item_info = load_rl4rs_item_info(arguments.items)
    if arguments.chronos:
        table, _, _, audit = run_rl4rs_chronos(
            panel,
            arguments.output_root,
            model_cache_dir=arguments.model_cache,
        )
        print(table.to_string(index=False))
        print(audit)
    else:
        table, _, _, audit = run_rl4rs_forecasting(
            panel,
            item_info,
            arguments.output_root,
        )
        print(table.to_string(index=False))
        print(audit)


if __name__ == "__main__":
    main()
