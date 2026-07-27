from pathlib import Path

from slatesim.simulator_local_policy import (
    run_simulator_local_policy_experiment,
)


def main() -> None:
    table, _, audit = (
        run_simulator_local_policy_experiment(
            Path("artifacts/v1")
        )
    )
    print(table.to_string(index=False))
    print(audit)


if __name__ == "__main__":
    main()
