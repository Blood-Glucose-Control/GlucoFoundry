# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Direct download of a dataset's raw files from their original host.

Used by :meth:`src.data.cache_manager.CacheManager.ensure_raw_data` for datasets
whose source is ``DatasetSourceType.URL``. Each file is downloaded to
``partial-downloads/`` next to ``raw/``, checked against its expected SHA-256
and only then moved into place. A file that exists under ``raw/`` is therefore
complete, and a re-run fetches only what is missing.

A download that is interrupted keeps the bytes it received. The next attempt,
in the same run or a later one, asks the host for the rest (an HTTP range
request) and checks the SHA-256 of the whole file. A partial file that fails
the check is deleted and the file is downloaded again from the start.
"""

from __future__ import annotations

import hashlib
import http.client
import logging
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Sequence

from .models import RemoteFile

logger = logging.getLogger(__name__)

#: Attempts in a row that add no bytes to a file before giving up on timeouts and
#: server errors, and times a file may fail its checksum before giving up on it.
MAX_ATTEMPTS = 4
#: Folder next to ``raw/`` holding the files that are not complete yet.
PARTIAL_DIRNAME = "partial-downloads"
#: Wait before the second attempt; doubles for each further attempt.
RETRY_WAIT_SECONDS = 2.0
_TIMEOUT_SECONDS = 60
_CHUNK_BYTES = 1 << 20
#: Bytes asked of the host at a time. A read that fails loses what it had
#: received, so on a slow connection a small chunk keeps more of the progress.
_NETWORK_CHUNK_BYTES = 1 << 16
#: HTTP statuses worth retrying besides server errors (5xx): timeout, rate limit.
_RETRY_STATUSES = frozenset({408, 429})
#: The range asked for starts at or past the end of the file.
_RANGE_NOT_SATISFIABLE = 416


class _IncompleteDownload(OSError):
    """The content received is not the whole file."""


class _WrongContent(OSError):
    """The file received does not have the expected SHA-256."""


def download_missing_files(files: Sequence[RemoteFile], raw_path: Path) -> None:
    """Download every file of ``files`` that does not exist under ``raw_path``.

    Two calls for the same ``raw_path`` must not run at the same time: both
    would write the same partial file. Hold the dataset's
    :meth:`~src.data.cache_manager.CacheManager.processing_lock`, as
    ``ensure_raw_data`` and ``DatasetBase.load_data`` do.

    Raises:
        RuntimeError: If a file can't be downloaded, fails its checksum, or is
            an archive that can't be unpacked safely. Files completed before the
            failure are kept, and so are the bytes received of an interrupted
            file, so that the next run resumes it.
    """
    raw_path.mkdir(parents=True, exist_ok=True)
    partial_root = raw_path.parent / PARTIAL_DIRNAME
    missing = [file for file in files if not file.is_in(raw_path)]
    for number, file in enumerate(missing, start=1):
        logger.info("Downloading %d/%d: %s", number, len(missing), file.url)
        partial = partial_root / file.path
        try:
            _download_with_retries(file, partial)
            # The download is complete and verified: nothing below can resume.
            try:
                _unpack_into_place(partial, file, raw_path)
            finally:
                partial.unlink(missing_ok=True)
        # zipfile raises RuntimeError for encrypted or unsupported archives
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
            resume = (
                f"\n{partial.stat().st_size} bytes are kept in {partial}. "
                "Run it again to resume the download."
                if partial.is_file()
                else ""
            )
            raise RuntimeError(
                f"Could not download {file.url}: {exc}{resume}\n"
                f"To add it by hand, download it{_unpack_hint(file)} and place "
                f"it at {raw_path / file.path}"
            ) from exc
        finally:
            _remove_empty_folders(partial.parent, partial_root)


def _unpack_hint(file: RemoteFile) -> str:
    return f", unpack {file.path!r} from it" if file.archive else ""


def _remove_empty_folders(folder: Path, root: Path) -> None:
    """Remove ``folder`` and its parents up to and including ``root`` while empty."""
    while folder == root or root in folder.parents:
        try:
            folder.rmdir()
        except OSError:  # not empty, or already gone
            return
        folder = folder.parent


def _unpack_into_place(download: Path, file: RemoteFile, raw_path: Path) -> None:
    """Move a verified download, or the member of a verified zip, into ``raw/``."""
    if not file.archive:
        return _move_into_place(download, file, raw_path)
    # Same filesystem as raw/, so the final move is an atomic rename.
    with tempfile.TemporaryDirectory(prefix=".download-", dir=raw_path.parent) as tmp:
        extracted = Path(tmp) / "extracted"
        _extract_zip(download, extracted)
        member = extracted / file.path
        if not member.exists():
            raise ValueError(f"the archive does not contain {file.path!r}")
        _move_into_place(member, file, raw_path)


def _move_into_place(source: Path, file: RemoteFile, raw_path: Path) -> None:
    target = raw_path / file.path
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        source.rename(target)
    except OSError:
        # Another process may have put the same download in place first.
        if not file.is_in(raw_path):
            raise


def _open_url(url: str, start: int = 0) -> IO[bytes]:
    """Open ``url``, asking the host to skip the first ``start`` bytes."""
    headers = {"Range": f"bytes={start}-"} if start else {}
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS)


def _is_permanent(exc: OSError) -> bool:
    """Whether the host refused the request, so that retrying won't help."""
    return (
        isinstance(exc, urllib.error.HTTPError)
        and exc.code < 500
        and exc.code not in _RETRY_STATUSES
    )


def _size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _download_with_retries(file: RemoteFile, partial: Path) -> None:
    """Download ``file`` to ``partial`` and check its SHA-256.

    Each attempt continues from the bytes already in ``partial``. Attempts that
    add bytes are not counted, so a large file on a poor connection completes
    as long as it keeps making progress. Failed checksums are always counted:
    a file that changed at the source is not downloaded for ever.
    """
    partial.parent.mkdir(parents=True, exist_ok=True)
    attempts_without_progress = 0
    failed_checksums = 0
    while True:
        size_before = _size(partial)
        try:
            return _download(file, partial)
        except _WrongContent as exc:
            failed_checksums += 1
            failures, error = failed_checksums, exc
        except OSError as exc:  # includes URLError, HTTPError and timeouts
            if _is_permanent(exc):
                raise
            progress = _size(partial) > size_before
            attempts_without_progress = 0 if progress else attempts_without_progress + 1
            failures, error = attempts_without_progress, exc
        if failures >= MAX_ATTEMPTS:
            raise error
        wait = RETRY_WAIT_SECONDS * 2 ** max(failures - 1, 0)
        logger.warning("Retrying %s in %.0f s: %s", file.url, wait, error)
        time.sleep(wait)


def _response_range(response: IO[bytes], start: int) -> tuple[int | None, int | None]:
    """Where the body of ``response`` starts in the file, and the file's size.

    The body starts at ``start`` if the host answered the range request with
    the range asked for (206), and at 0 if it sent the whole file instead. The
    start is ``None`` for any other range. The size is ``None`` when the host
    does not state it.
    """
    headers = getattr(response, "headers", None) or {}
    if start and getattr(response, "status", None) == 206:
        prefix, _, total = (headers.get("Content-Range") or "").partition("/")
        if prefix.startswith(f"bytes {start}-"):
            return start, int(total) if total.isdigit() else None
        return None, None
    length = headers.get("Content-Length") or ""
    return 0, int(length) if length.isdigit() else None


def _receive(url: str, partial: Path) -> None:
    """Fetch what ``partial`` lacks of the file at ``url``."""
    have = _size(partial)
    try:
        with _open_url(url, have) as response:
            start, total = _response_range(response, have)
            if start is None:
                partial.unlink()
                raise _IncompleteDownload(
                    "the host sent a range that was not asked for; "
                    "starting the file again"
                )
            # A host that ignores the range sends the file from its first byte.
            with open(partial, "ab" if start else "wb") as out:
                while chunk := response.read(_NETWORK_CHUNK_BYTES):
                    out.write(chunk)
    except http.client.HTTPException as exc:  # not an OSError
        raise _IncompleteDownload(f"the connection failed: {exc!r}") from exc
    except urllib.error.HTTPError as exc:
        # Nothing is left to fetch: the checksum tells whether the file is right.
        if have and exc.code == _RANGE_NOT_SATISFIABLE:
            return
        raise
    size = _size(partial)
    if total is not None and size < total:
        raise _IncompleteDownload(
            f"the connection closed after {size} of {total} bytes"
        )


def _download(file: RemoteFile, partial: Path) -> None:
    """One attempt: fetch what ``partial`` lacks, then check the whole file."""
    _receive(file.url, partial)
    digest = hashlib.sha256()
    with open(partial, "rb") as received:
        while chunk := received.read(_CHUNK_BYTES):
            digest.update(chunk)
    if digest.hexdigest() != file.sha256:
        partial.unlink()
        raise _WrongContent(
            f"checksum mismatch (expected SHA-256 {file.sha256}, got "
            f"{digest.hexdigest()}); the download was cut short or the file "
            "changed at the source"
        )


def _extract_zip(archive_path: Path, target: Path) -> None:
    """Unpack a zip, refusing members that are links or leave ``target``."""
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            name = PurePosixPath(info.filename.replace("\\", "/"))
            if (
                name.is_absolute()
                or ".." in name.parts
                or PureWindowsPath(info.filename).drive
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise ValueError(f"the archive has an unsafe path: {info.filename!r}")
        target.mkdir()
        for info in archive.infolist():
            destination = target / info.filename.replace("\\", "/")
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, open(destination, "wb") as out:
                shutil.copyfileobj(source, out)
