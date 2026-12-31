# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for datasets whose raw files are downloaded from their original host.

``_FakeHost`` stands in for the network, so no test makes a request.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import threading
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


class _FakeResponse(io.BytesIO):
    """A response body with the status and headers ``downloads`` looks at.

    ``fails_after`` makes the connection drop once that many bytes were read.
    """

    def __init__(
        self,
        body: bytes,
        status: int = 200,
        headers: dict[str, str] | None = None,
        fails_after: int | None = None,
    ) -> None:
        super().__init__(body)
        self.status = status
        self.headers = headers or {}
        self.fails_after = fails_after

    def read(self, size: int | None = -1) -> bytes:
        if self.fails_after is None:
            return super().read(size)
        if self.tell() >= self.fails_after:
            raise ConnectionResetError("connection dropped")
        return super().read(self.fails_after - self.tell())


class _FakeHost:
    """Serves bytes by URL, optionally failing the first requests for one.

    ``failures`` lists, per URL, what goes wrong with its next requests: an
    exception to raise, the number of bytes sent before the connection drops,
    or None for a request that is answered in full. ``ranges=False`` is a host that ignores range requests and always
    sends the whole file.
    """

    def __init__(self) -> None:
        self.content: dict[str, bytes] = {}
        self.failures: dict[str, list[Exception | int | None]] = {}
        self.ranges = True
        self.requests: list[str] = []
        self.starts: list[int] = []

    def add(self, name: str, content: bytes) -> str:
        url = f"{HOST}/{name}"
        self.content[url] = content
        return url

    def open(self, url: str, start: int = 0) -> _FakeResponse:
        self.requests.append(url)
        self.starts.append(start)
        failure = self.failures[url].pop(0) if self.failures.get(url) else None
        if isinstance(failure, Exception):
            raise failure
        content = self.content[url]
        if not start or not self.ranges:
            headers = {"Content-Length": str(len(content))}
            return _FakeResponse(content, 200, headers, failure)
        if start >= len(content):
            raise _http_error(416)
        headers = {"Content-Range": f"bytes {start}-{len(content) - 1}/{len(content)}"}
        return _FakeResponse(content[start:], 206, headers, failure)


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


def _dataset_tree(raw: Path) -> list[str]:
    """What the dataset's folder holds, apart from ``processed/`` (the lock)."""
    return [path for path in _tree(raw.parent) if path.split("/")[0] != "processed"]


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
    assert _dataset_tree(raw) == ["raw", "raw/a.csv"]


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
        lambda url, start=0: truncated.pop() if truncated else host.open(url, start),
    )

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "a.csv").read_bytes() == b"complete"


def test_connection_that_closes_early_resumes_when_the_host_states_the_size(
    host: _FakeHost, manager: CacheManager, monkeypatch: pytest.MonkeyPatch
):
    file = _remote(host, "a.csv", b"complete")
    short = [_FakeResponse(b"comp", 200, {"Content-Length": "8"})]
    monkeypatch.setattr(
        downloads,
        "_open_url",
        lambda url, start=0: short.pop() if short else host.open(url, start),
    )

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "a.csv").read_bytes() == b"complete"
    assert host.starts == [4]


def test_dropped_connection_resumes_where_it_stopped(
    host: _FakeHost, manager: CacheManager
):
    file = _remote(host, "001/acc.csv", b"0123456789")
    host.failures[file.url] = [4, 3]

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "001" / "acc.csv").read_bytes() == b"0123456789"
    assert host.starts == [0, 4, 7]
    assert _dataset_tree(raw) == ["raw", "raw/001", "raw/001/acc.csv"]


def test_progress_does_not_use_up_the_attempts(host: _FakeHost, manager: CacheManager):
    """A large file on a poor connection finishes if every attempt adds bytes."""
    content = bytes(range(40))
    file = _remote(host, "a.csv", content)
    host.failures[file.url] = [2] * (3 * downloads.MAX_ATTEMPTS)

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "a.csv").read_bytes() == content
    assert len(host.requests) == 3 * downloads.MAX_ATTEMPTS + 1


def test_failed_run_keeps_the_partial_file_for_the_next_run(
    host: _FakeHost, manager: CacheManager
):
    file = _remote(host, "a.csv", b"0123456789")
    config = _config(file)
    host.failures[file.url] = [6, *[_http_error(503)] * downloads.MAX_ATTEMPTS]

    with pytest.raises(RuntimeError, match="Run it again to resume"):
        manager.ensure_raw_data("example", config)

    raw = manager.get_absolute_path_by_type("example", "raw")
    assert _tree(raw) == []
    partial = raw.parent / downloads.PARTIAL_DIRNAME / "a.csv"
    assert partial.read_bytes() == b"012345"

    host.starts.clear()
    manager.ensure_raw_data("example", config)

    assert host.starts == [6]
    assert (raw / "a.csv").read_bytes() == b"0123456789"
    assert _dataset_tree(raw) == ["raw", "raw/a.csv"]


def test_host_that_sends_another_range_restarts_the_file(
    host: _FakeHost, manager: CacheManager, monkeypatch: pytest.MonkeyPatch
):
    file = _remote(host, "a.csv", b"0123456789")
    wrong = [_FakeResponse(b"89", 206, {"Content-Range": "bytes 8-9/10"})]
    host.failures[file.url] = [4]

    def open_url(url: str, start: int = 0) -> _FakeResponse:
        if start and wrong:
            host.starts.append(start)
            return wrong.pop()
        return host.open(url, start)

    monkeypatch.setattr(downloads, "_open_url", open_url)

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "a.csv").read_bytes() == b"0123456789"
    assert host.starts == [0, 4, 0]


def test_second_download_waits_for_the_first(host: _FakeHost, manager: CacheManager):
    """Two downloads into one raw/ would both write the same partial file."""
    config = _config(_remote(host, "a.csv", b"a"))
    worker = threading.Thread(target=manager.ensure_raw_data, args=("example", config))
    with manager.processing_lock("example"):
        worker.start()
        worker.join(timeout=0.3)
        assert worker.is_alive() and host.requests == []
    worker.join(timeout=10)

    raw = manager.get_absolute_path_by_type("example", "raw")
    assert (raw / "a.csv").read_bytes() == b"a"


def test_changed_file_on_a_poor_connection_gives_up(
    host: _FakeHost, manager: CacheManager
):
    """Half of the attempts add bytes, but the content is always wrong."""
    file = _remote(host, "a.csv", b"0123456789")
    host.content[file.url] = b"changed upstream"
    host.failures[file.url] = [4, None] * 50

    with pytest.raises(RuntimeError, match="checksum"):
        manager.ensure_raw_data("example", _config(file))

    assert len(host.requests) == 2 * downloads.MAX_ATTEMPTS


def test_partial_file_that_is_already_complete_is_used(
    host: _FakeHost, manager: CacheManager
):
    """The run stopped after the last byte, before the file was moved to raw/."""
    config = _config(_remote(host, "a.csv", b"0123456789"))
    raw = manager.get_absolute_path_by_type("example", "raw")
    partial = raw.parent / downloads.PARTIAL_DIRNAME / "a.csv"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"0123456789")

    manager.ensure_raw_data("example", config)

    assert (raw / "a.csv").read_bytes() == b"0123456789"
    assert host.starts == [10]


def test_host_without_range_support_restarts_the_file(
    host: _FakeHost, manager: CacheManager
):
    file = _remote(host, "a.csv", b"0123456789")
    host.ranges = False
    host.failures[file.url] = [4]

    raw = manager.ensure_raw_data("example", _config(file))

    assert (raw / "a.csv").read_bytes() == b"0123456789"
    assert host.starts == [0, 4]


@pytest.mark.parametrize("stale", [b"0123XX", b"0123456789-and-more"])
def test_partial_file_that_does_not_match_is_discarded(
    host: _FakeHost, manager: CacheManager, stale: bytes
):
    """Left by a changed source file or a damaged disk: start the file again."""
    config = _config(_remote(host, "a.csv", b"0123456789"))
    raw = manager.get_absolute_path_by_type("example", "raw")
    partial = raw.parent / downloads.PARTIAL_DIRNAME / "a.csv"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(stale)

    manager.ensure_raw_data("example", config)

    assert (raw / "a.csv").read_bytes() == b"0123456789"
    assert host.starts == [len(stale), 0]
    assert _dataset_tree(raw) == ["raw", "raw/a.csv"]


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
