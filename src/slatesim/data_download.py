from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile


@dataclass(frozen=True)
class DownloadSpec:
    name: str
    url: str
    destination: Path
    sha256: str


V1_DOWNLOADS = {
    "obd": DownloadSpec(
        name="Open Bandit Dataset 1.0",
        url=(
            "https://research.zozo.com/data_release/"
            "open_bandit_dataset.zip"
        ),
        destination=Path(
            "data/raw/obd/open_bandit_dataset.zip"
        ),
        sha256=(
            "e8ec18196582a5937381a1776382ca940689b90a18d2dcd"
            "1fb635be6df614d78"
        ),
    ),
    "cgpz_raw": DownloadSpec(
        name="CGPZ raw retail data",
        url="https://demandprediction.github.io/data_raw.csv",
        destination=Path("data/raw/cgpz/data_raw.csv"),
        sha256=(
            "c9dd3d74260d68c6c2fbe14e01bea2ad4633dc31cb322f"
            "636e3b0378213a23f5"
        ),
    ),
    "cgpz_processed": DownloadSpec(
        name="CGPZ processed retail data",
        url=(
            "https://demandprediction.github.io/"
            "data_processed.csv"
        ),
        destination=Path(
            "data/raw/cgpz/data_processed.csv"
        ),
        sha256=(
            "8ec955b4e0bba6d25a5f40dc662ff9881eebe6e3ca9640"
            "6cd6383ee8b0e69a6b"
        ),
    ),
}


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(
            lambda: source.read(chunk_size),
            b"",
        ):
            digest.update(chunk)
    return digest.hexdigest()


def verify_download(spec: DownloadSpec) -> None:
    destination = Path(spec.destination)
    if not destination.is_file():
        raise FileNotFoundError(destination)
    actual = file_sha256(destination)
    if actual != spec.sha256:
        raise ValueError(
            f"{spec.name} checksum mismatch: "
            f"expected {spec.sha256}, got {actual}"
        )


def download(spec: DownloadSpec) -> Path:
    destination = Path(spec.destination)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    if destination.exists():
        verify_download(spec)
        return destination

    partial = destination.with_suffix(
        destination.suffix + ".part"
    )
    with urlopen(spec.url) as response, partial.open(
        "wb"
    ) as target:
        shutil.copyfileobj(
            response,
            target,
            length=1 << 20,
        )
    partial.replace(destination)
    verify_download(spec)
    return destination


def extract_obd(archive: Path, destination: Path) -> Path:
    destination = Path(destination).resolve()
    marker = destination / "VERSION"
    if marker.exists():
        return destination
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (
                destination.parent / member.filename
            ).resolve()
            if (
                destination.parent not in target.parents
                and target != destination.parent
            ):
                raise ValueError(
                    "archive contains an unsafe path"
                )
        bundle.extractall(destination.parent)
    if not marker.exists():
        raise ValueError(
            "OBD archive extraction did not create VERSION"
        )
    return destination


def prepare_v1_data(
    selected: tuple[str, ...] = tuple(V1_DOWNLOADS),
) -> dict[str, Path]:
    paths = {
        key: download(V1_DOWNLOADS[key])
        for key in selected
    }
    if "obd" in paths:
        paths["obd_root"] = extract_obd(
            paths["obd"],
            Path(
                "data/raw/obd/open_bandit_dataset"
            ),
        )
    return paths
