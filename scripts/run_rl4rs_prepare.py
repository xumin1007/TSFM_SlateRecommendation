from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd

from slatesim.data_download import file_sha256
from slatesim.rl4rs import (
    audit_rl4rs_slate,
    build_response_panel,
    load_rl4rs_item_info,
    load_rl4rs_slate,
    save_response_panel_npz,
    save_rl4rs_slate_npz,
)
from slatesim.rl4rs_calibration import (
    write_rl4rs_calibration,
)
from slatesim.rl4rs_forecasting import (
    RL4RSForecastConfig,
    temporal_split,
)
from slatesim.rl4rs_ope import logged_rewards


def main() -> None:
    parser = ArgumentParser()
    root = Path(
        "data/raw/rl4rs/extracted/"
        "rl4rs_benchmark_materials/raw_data"
    )
    parser.add_argument(
        "--sl",
        type=Path,
        default=root / "rl4rs_dataset_a_sl.csv",
    )
    parser.add_argument(
        "--rl",
        type=Path,
        default=root / "rl4rs_dataset_a_rl.csv",
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=root / "item_info.csv",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("data/processed/rl4rs"),
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(
            "data/raw/rl4rs/"
            "rl4rs_benchmark_materials.tar.bz2"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    arguments = parser.parse_args()

    item_info = load_rl4rs_item_info(arguments.items)
    datasets = {
        "Slate-SL": load_rl4rs_slate(arguments.sl),
        "Slate-RL": load_rl4rs_slate(arguments.rl),
    }
    rows = []
    audits = {}
    for name, log in datasets.items():
        audit = audit_rl4rs_slate(log, item_info)
        audit["mean_logged_page_gmv"] = float(
            logged_rewards(log, item_info).mean()
        )
        audit["source_file_sha256"] = file_sha256(
            arguments.sl if name == "Slate-SL" else arguments.rl
        )
        audits[name] = audit
        rows.append({"dataset": name, **audit})
        save_rl4rs_slate_npz(
            log,
            arguments.processed_root
            / (
                "slate_sl_compact.npz"
                if name == "Slate-SL"
                else "slate_rl_compact.npz"
            ),
        )

    panel = build_response_panel(
        datasets["Slate-SL"],
        item_info,
    )
    save_response_panel_npz(
        panel,
        arguments.processed_root
        / "slate_sl_response_panel.npz",
    )
    _, validation_end = temporal_split(
        panel.purchases.shape[0],
        RL4RSForecastConfig(),
    )
    calibration = write_rl4rs_calibration(
        panel,
        item_info,
        validation_end,
        arguments.output_root
        / "data_audits"
        / "rl4rs_temporal_calibration.json",
    )
    audits["response_panel"] = {
        "periods": int(panel.purchases.shape[0]),
        "items": int(panel.purchases.shape[1]),
        "bin_seconds": panel.bin_seconds,
        "timestamp_min": int(panel.bin_start.min()),
        "timestamp_max": int(panel.bin_start.max()),
        "exposures": int(panel.exposures.sum()),
        "purchases": int(panel.purchases.sum()),
        "purchase_rate": float(
            panel.purchases.sum()
            / panel.exposures.sum()
        ),
        "zero_purchase_item_period_fraction": float(
            (panel.purchases == 0).mean()
        ),
        "calibration_training_end": validation_end,
    }
    audits["item_info_sha256"] = file_sha256(
        arguments.items
    )
    if arguments.archive.exists():
        audits["official_reproduction_archive"] = {
            "path": str(arguments.archive),
            "bytes": arguments.archive.stat().st_size,
            "sha256": file_sha256(arguments.archive),
            "source": (
                "RL4RS official reproduction materials"
            ),
        }
    audits["temporal_calibration"] = calibration[
        "calibration"
    ]
    audit_path = (
        arguments.output_root
        / "data_audits"
        / "rl4rs.json"
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audits, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    table_path = (
        arguments.output_root
        / "tables"
        / "table1_rl4rs_data_audit.csv"
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table_path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(audits["response_panel"], indent=2))


if __name__ == "__main__":
    main()
