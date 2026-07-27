from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git(*arguments: str) -> str:
    return subprocess.run(
        ("git", *arguments),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> None:
    document = {
        "created_on": "2026-07-26",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git": {
            "branch": _git("branch", "--show-current"),
            "head": _git("rev-parse", "HEAD"),
            "worktree_clean": not bool(
                _git("status", "--porcelain")
            ),
        },
        "packages": {
            package: _version(package)
            for package in (
                "chronos-forecasting",
                "h5py",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "torch",
                "transformers",
            )
        },
    }
    destination = Path(
        "artifacts/v1/data_audits/software_versions.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(document, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(document, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
