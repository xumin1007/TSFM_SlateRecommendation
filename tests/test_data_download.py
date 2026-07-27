from hashlib import md5, sha256
from pathlib import Path

import pytest

from slatesim.data_download import (
    DownloadSpec,
    V1_DOWNLOADS,
    file_md5,
    file_sha256,
    verify_download,
)


def test_v1_default_downloads_exclude_cgpz() -> None:
    assert set(V1_DOWNLOADS) == {"rl4rs", "obd"}


def test_file_sha256_and_verify_download(tmp_path: Path) -> None:
    destination = tmp_path / "sample.csv"
    payload = b"week,sku,sales\n1,1,2\n"
    destination.write_bytes(payload)
    expected = sha256(payload).hexdigest()
    spec = DownloadSpec(
        name="sample",
        url="https://example.com/sample.csv",
        destination=destination,
        sha256=expected,
    )

    assert file_sha256(destination) == expected
    verify_download(spec)


def test_verify_download_rejects_wrong_checksum(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "sample.csv"
    destination.write_text("unexpected", encoding="utf-8")
    spec = DownloadSpec(
        name="sample",
        url="https://example.com/sample.csv",
        destination=destination,
        sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="checksum"):
        verify_download(spec)


def test_md5_and_frozen_size_are_supported(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "archive.tar.gz"
    payload = b"official dataset payload"
    destination.write_bytes(payload)
    expected = md5(payload).hexdigest()
    spec = DownloadSpec(
        name="sample archive",
        url="https://example.com/archive.tar.gz",
        destination=destination,
        md5=expected,
        size_bytes=len(payload),
    )

    assert file_md5(destination) == expected
    verify_download(spec)
