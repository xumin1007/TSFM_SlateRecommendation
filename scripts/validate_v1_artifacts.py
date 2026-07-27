#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from slatesim.reporting import validate_v1_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the six committed RL4RS-primary "
            "V1 result tables."
        )
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    args = parser.parse_args()
    result = validate_v1_artifacts(args.artifact_root)
    audit_path = (
        args.artifact_root
        / "data_audits"
        / "v1_validation.json"
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(result, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
