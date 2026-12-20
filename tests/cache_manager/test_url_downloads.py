# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for datasets whose raw files are downloaded from their original host.

``_FakeHost`` stands in for the network, so no test makes a request.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import urllib.error
import zipfile
from email.message import Message
from pathlib import Path
from typing import Iterator

import pytest
from pydantic import ValidationError

from src.data import downloads
from src.data.cache_manager import CacheManager
from src.data.dataset_configs import register_dataset
from src.data.loader_registry import reset_registry
from src.data.models import DatasetConfig, DatasetSourceType, RemoteFile

HOST = "https://data.example.org"


class _FakeHost:
    """Serves bytes by URL, optionally failing the first requests for one."""

    def __init__(self) -> None:
        self.content: dict[str, bytes] = {}
        self.failures: dict[str, list[Exception]] = {}
        self.requests: list[str] = []

    def add(self, name: str, content: bytes) -> str:
        url = f"{HOST}/{name}"
        self.content[url] = content
        return url

    def open(self, url: str) -> io.BytesIO:
        self.requests.append(url)
        if self.failures.get(url):
            raise self.failures[url].pop(0)
        return io.BytesIO(self.content[url])


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(HOST, code, "failed", Message(), None)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _zip(members: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return buffer.getvalue()


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> _FakeHost:
    fake = _FakeHost()
    monkeypatch.setattr(downloads, "_open_url", fake.open)
    monkeypatch.setattr(downloads, "RETRY_WAIT_SECONDS", 0)
    return fake


@pytest.fixture
def manager(tmp_path: Path) -> Iterator[CacheManager]:
    yield CacheManager(cache_root=str(tmp_path))
    reset_registry()


def _config(*files: RemoteFile) -> DatasetConfig:
    """A URL dataset, registered as ``example`` so its cache path resolves."""
    config = DatasetConfig(
        source=DatasetSourceType.URL,
        downloads=list(files),
        url="https://example.org/dataset",
        description="example",
        citation="example",
        cache_path="example",
    )
    register_dataset("example", config)
    return config


def _remote(host: _FakeHost, path: str, content: bytes, **kwargs) -> RemoteFile:
    url = host.add(path, content)
    return RemoteFile(url=url, path=path, sha256=_sha256(content), **kwargs)


def _tree(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def test_downloads_files_into_raw(host: _FakeHost, manager: CacheManager):
    config = _config(
        _remote(host, "info.csv", b"a,b"), _remote(host, "001/cgm.csv", b"1,2")
    )

    raw = manager.ensure_raw_data("example", config)

    assert (raw / "info.csv").read_bytes() == b"a,b"
    assert (raw / "001" / "cgm.csv").read_bytes() == b"1,2"
    assert _tree(raw) == ["001", "001/cgm.csv", "info.csv"]


def test_rerun_makes_no_requests(host: _FakeHost, manager: CacheManager):
    config = _config(_remote(host, "info.csv", b"a,b"))
    manager.ensure_raw_data("example", config)
    host.requests.clear()

    manager.ensure_raw_data("example", config)

    assert host.requests == []


def test_only_missing_files_are_fetched(host: _FakeHost, manager: CacheManager):
    config = _config(_remote(host, "a.csv", b"a"), _remote(host, "b.csv", b"b"))
    raw = manager.ensure_raw_data("example", config)
    (raw / "b.csv").unlink()
    host.requests.clear()

    manager.ensure_raw_data("example", config)

    assert host.requests == [f"{HOST}/b.csv"]
    assert (raw / "b.csv").read_bytes() == b"b"


def test_checksum_mismatch_leaves_nothing_behind(
    host: _FakeHost, manager: CacheManager
):
    good = _remote(host, "a.csv", b"a")
    changed = _remote(host, "b.csv", b"b")
    host.content[changed.url] = b"changed upstream"

    with pytest.raises(RuntimeError, match="checksum") as error:
        manager.ensure_raw_data("example", _config(good, changed))

    assert changed.url in str(error.value)
    raw = manager.get_absolute_path_by_type("example", "raw")
    assert _tree(raw) == ["a.csv"]


def test_transient_failures_are_retried(host: _FakeHost, manager: CacheManager):
    file = _remote(host, "a.csv", b"a")
    host.failures[file.url] = [
        _http_error(505),
        TimeoutError("slow"),
        http.client.IncompleteRead(b""),
    ]

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "a.csv").read_bytes() == b"a"
    assert len(host.requests) == 4


def test_truncated_download_is_retried(
    host: _FakeHost, manager: CacheManager, monkeypatch: pytest.MonkeyPatch
):
    """A connection that closes early can look like a short but complete file."""
    file = _remote(host, "a.csv", b"complete")
    truncated = [io.BytesIO(b"comp")]
    monkeypatch.setattr(
        downloads,
        "_open_url",
        lambda url: truncated.pop() if truncated else host.open(url),
    )

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "a.csv").read_bytes() == b"complete"


def test_required_file_that_no_download_provides_is_reported(
    host: _FakeHost, manager: CacheManager
):
    config = _config(_remote(host, "a.csv", b"a")).model_copy(
        update={"required_files": ["codebook.csv"]}
    )

    with pytest.raises(RuntimeError, match="codebook.csv"):
        manager.ensure_raw_data("example", config)


def test_directory_in_place_of_a_file_is_not_a_download(
    host: _FakeHost, manager: CacheManager
):
    config = _config(_remote(host, "a.csv", b"a"))
    raw = manager.get_absolute_path_by_type("example", "raw")
    (raw / "a.csv").mkdir(parents=True)

    with pytest.raises(RuntimeError) as error:
        manager.ensure_raw_data("example", config)

    assert str(raw / "a.csv") in str(error.value)


def test_permanent_failure_is_not_retried_and_explains_manual_download(
    host: _FakeHost, manager: CacheManager
):
    file = _remote(host, "a.csv", b"a")
    host.failures[file.url] = [_http_error(403)] * 5

    with pytest.raises(RuntimeError) as error:
        manager.ensure_raw_data("example", _config(file))

    raw = manager.get_absolute_path_by_type("example", "raw")
    assert len(host.requests) == 1
    assert file.url in str(error.value)
    assert str(raw / "a.csv") in str(error.value)
    assert _tree(raw) == []


def test_retries_are_bounded(host: _FakeHost, manager: CacheManager):
    file = _remote(host, "a.csv", b"a")
    host.failures[file.url] = [_http_error(503)] * 50

    with pytest.raises(RuntimeError, match="503"):
        manager.ensure_raw_data("example", _config(file))

    assert len(host.requests) == downloads.MAX_ATTEMPTS


def test_archive_member_is_extracted(host: _FakeHost, manager: CacheManager):
    content = _zip({"S1/case  1.csv": "x", "S1/info.txt": "y", "__MACOSX/junk": "z"})
    file = _remote(host, "S1", content, archive=True)

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "S1" / "case  1.csv").read_text() == "x"
    assert _tree(raw) == ["S1", "S1/case  1.csv", "S1/info.txt"]


@pytest.mark.parametrize(
    "member", ["../escape.txt", "/escape.txt", "S1/../../e.txt", "C:/e.txt"]
)
def test_archive_members_cannot_leave_the_dataset(
    host: _FakeHost, manager: CacheManager, tmp_path: Path, member: str
):
    file = _remote(host, "S1", _zip({"S1/a": "x", member: "bad"}), archive=True)

    with pytest.raises(RuntimeError, match="unsafe path"):
        manager.ensure_raw_data("example", _config(file))

    raw = manager.get_absolute_path_by_type("example", "raw")
    assert _tree(raw) == []
    assert not list(tmp_path.rglob("e*.txt"))


@pytest.mark.parametrize(
    ("header_offset", "value", "reason"),
    [(8, 1, "encrypted"), (10, 99, "compression method")],
)
def test_archive_that_python_cannot_unpack_explains_manual_download(
    host: _FakeHost, manager: CacheManager, header_offset: int, value: int, reason: str
):
    content = bytearray(_zip({"S1/a": "x"}))
    content[content.index(b"PK\x01\x02") + header_offset] = value
    file = _remote(host, "S1", bytes(content), archive=True)

    with pytest.raises(RuntimeError, match=reason) as error:
        manager.ensure_raw_data("example", _config(file))

    raw = manager.get_absolute_path_by_type("example", "raw")
    assert file.url in str(error.value)
    assert str(raw / "S1") in str(error.value)


def test_archive_without_the_expected_member_fails(
    host: _FakeHost, manager: CacheManager
):
    file = _remote(host, "S1", _zip({"other/a": "x"}), archive=True)

    with pytest.raises(RuntimeError, match="does not contain 'S1'"):
        manager.ensure_raw_data("example", _config(file))


@pytest.mark.parametrize(
    "path", ["", ".", "/abs.csv", "../up.csv", "a/../../b", "a\\b", "C:/a"]
)
def test_remote_file_path_must_stay_inside_raw(path: str):
    with pytest.raises(ValidationError):
        RemoteFile(url=f"{HOST}/a", path=path, sha256="0" * 64)


@pytest.mark.parametrize(
    "field", [{"url": "http://data.example.org/a"}, {"sha256": "abc"}]
)
def test_remote_file_requires_https_and_a_sha256(field: dict[str, str]):
    valid = {"url": f"{HOST}/a", "path": "a", "sha256": "0" * 64}
    RemoteFile(**valid)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RemoteFile(**{**valid, **field})  # type: ignore[arg-type]


def test_url_source_and_downloads_go_together():
    common = {
        "url": "https://example.org",
        "description": "example",
        "citation": "example",
    }
    file = RemoteFile(url=f"{HOST}/a", path="a", sha256="0" * 64)

    with pytest.raises(ValidationError, match="downloads"):
        DatasetConfig(source=DatasetSourceType.URL, **common)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="downloads"):
        DatasetConfig(
            source=DatasetSourceType.MANUAL,
            downloads=[file],
            **common,  # type: ignore[arg-type]
        )
    nested = file.model_copy(update={"path": "a/b"})
    with pytest.raises(ValidationError, match="overlap"):
        DatasetConfig(
            source=DatasetSourceType.URL,
            downloads=[nested, file],
            **common,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="overlap"):
        DatasetConfig(
            source=DatasetSourceType.URL,
            downloads=[file, file],
            **common,  # type: ignore[arg-type]
        )
