from argparse import ArgumentParser

from slatesim.data_download import (
    V1_DOWNLOADS,
    prepare_v1_data,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=tuple(V1_DOWNLOADS),
        default=tuple(V1_DOWNLOADS),
    )
    arguments = parser.parse_args()

    paths = prepare_v1_data(
        tuple(arguments.datasets)
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
