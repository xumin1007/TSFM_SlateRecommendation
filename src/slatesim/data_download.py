from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5, sha256
from pathlib import Path
import shutil
from tarfile import open as open_tar
from urllib.request import urlopen
from zipfile import ZipFile


@dataclass(frozen=True)
class DownloadSpec:
    name: str
    url: str
    destination: Path
    sha256: str | None = None
    md5: str | None = None
    size_bytes: int | None = None


V1_DOWNLOADS = {
    "rl4rs": DownloadSpec(
        name="RL4RS Dataset 1.0",
        url=(
            "https://zenodo.org/api/records/6622390/files/"
            "rl4rs-dataset.tar.gz/content"
        ),
        destination=Path(
            "data/raw/rl4rs/rl4rs-dataset.tar.gz"
        ),
        md5="a9fe3e7045b66c4ee3ee708afbf5c363",
        size_bytes=1_978_389_921,
    ),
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
}


LEGACY_DOWNLOADS = {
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


ALL_DOWNLOADS = {
    **V1_DOWNLOADS,
    **LEGACY_DOWNLOADS,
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


def file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = md5()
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
    if (
        spec.size_bytes is not None
        and destination.stat().st_size != spec.size_bytes
    ):
        raise ValueError(
            f"{spec.name} size mismatch: expected "
            f"{spec.size_bytes}, got "
            f"{destination.stat().st_size}"
        )
    if spec.sha256 is not None:
        actual = file_sha256(destination)
        if actual != spec.sha256:
            raise ValueError(
                f"{spec.name} checksum mismatch: "
                f"expected {spec.sha256}, got {actual}"
            )
    elif spec.md5 is not None:
        actual = file_md5(destination)
        if actual != spec.md5:
            raise ValueError(
                f"{spec.name} checksum mismatch: "
                f"expected {spec.md5}, got {actual}"
            )
    else:
        raise ValueError(
            f"{spec.name} has no frozen checksum"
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


def extract_rl4rs(
    archive: Path,
    destination: Path,
) -> Path:
    destination = Path(destination).resolve()
    marker = destination / "item_info.csv"
    if marker.exists():
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    with open_tar(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            parts = Path(member.name).parts
            if ".." in parts or Path(member.name).is_absolute():
                raise ValueError(
                    "archive contains an unsafe path"
                )
            target = (destination / member.name).resolve()
            if (
                destination not in target.parents
                and target != destination
            ):
                raise ValueError(
                    "archive contains an unsafe path"
                )
        bundle.extractall(destination)
    candidates = list(destination.rglob("item_info.csv"))
    if len(candidates) != 1:
        raise ValueError(
            "RL4RS archive did not expose one item_info.csv"
        )
    root = candidates[0].parent
    expected = {
        "item_info.csv",
        "rl4rs_dataset_a_sl.csv",
        "rl4rs_dataset_a_rl.csv",
    }
    if not expected.issubset(
        {path.name for path in root.iterdir()}
    ):
        raise ValueError(
            "RL4RS archive is missing Slate files"
        )
    return root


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
    if "rl4rs" in paths:
        paths["rl4rs_root"] = extract_rl4rs(
            paths["rl4rs"],
            Path("data/raw/rl4rs/extracted"),
        )
    return paths
