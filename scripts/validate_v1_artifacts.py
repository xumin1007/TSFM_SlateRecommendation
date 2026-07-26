#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from slatesim.reporting import validate_v1_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the four committed V1 result tables."
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("artifacts/v1"),
    )
    args = parser.parse_args()
    result = validate_v1_artifacts(args.artifact_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
