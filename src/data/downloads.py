# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Direct download of a dataset's raw files from their original host.

Used by :meth:`src.data.cache_manager.CacheManager.ensure_raw_data` for datasets
whose source is ``DatasetSourceType.URL``. Each file is downloaded to a
temporary directory next to ``raw/``, checked against its expected SHA-256 and
only then moved into place. A file that exists under ``raw/`` is therefore
complete, and a re-run fetches only what is missing.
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

#: Attempts per file before giving up on timeouts, server errors and bad content.
MAX_ATTEMPTS = 4
#: Wait before the second attempt; doubles for each further attempt.
RETRY_WAIT_SECONDS = 2.0
_TIMEOUT_SECONDS = 60
_CHUNK_BYTES = 1 << 20
#: HTTP statuses worth retrying besides server errors (5xx): timeout, rate limit.
_RETRY_STATUSES = frozenset({408, 429})


class _IncompleteDownload(OSError):
    """The content received is not the expected file."""


def download_missing_files(files: Sequence[RemoteFile], raw_path: Path) -> None:
    """Download every file of ``files`` that does not exist under ``raw_path``.

    Raises:
        RuntimeError: If a file can't be downloaded, fails its checksum, or is
            an archive that can't be unpacked safely. Files completed before the
            failure are kept.
    """
    raw_path.mkdir(parents=True, exist_ok=True)
    missing = [file for file in files if not file.is_in(raw_path)]
    for number, file in enumerate(missing, start=1):
        logger.info("Downloading %d/%d: %s", number, len(missing), file.url)
        # Same filesystem as raw/, so the final move is an atomic rename.
        with tempfile.TemporaryDirectory(
            prefix=".download-", dir=raw_path.parent
        ) as tmp:
            try:
                _move_into_place(_fetch(file, Path(tmp)), file, raw_path)
            # zipfile raises RuntimeError for encrypted or unsupported archives
            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                raise RuntimeError(
                    f"Could not download {file.url}: {exc}\n"
                    f"To add it by hand, download it{_unpack_hint(file)} and place "
                    f"it at {raw_path / file.path}"
                ) from exc


def _unpack_hint(file: RemoteFile) -> str:
    return f", unpack {file.path!r} from it" if file.archive else ""


def _fetch(file: RemoteFile, tmp: Path) -> Path:
    """Download and verify ``file``; return the path to move into ``raw/``."""
    download = tmp / "download"
    _download_with_retries(file, download)
    if not file.archive:
        return download
    extracted = tmp / "extracted"
    _extract_zip(download, extracted)
    member = extracted / file.path
    if not member.exists():
        raise ValueError(f"the archive does not contain {file.path!r}")
    return member


def _move_into_place(source: Path, file: RemoteFile, raw_path: Path) -> None:
    target = raw_path / file.path
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        source.rename(target)
    except OSError:
        # Another process may have put the same download in place first.
        if not file.is_in(raw_path):
            raise


def _open_url(url: str) -> IO[bytes]:
    return urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS)


def _is_permanent(exc: OSError) -> bool:
    """Whether the host refused the request, so that retrying won't help."""
    return (
        isinstance(exc, urllib.error.HTTPError)
        and exc.code < 500
        and exc.code not in _RETRY_STATUSES
    )


def _download_with_retries(file: RemoteFile, target: Path) -> None:
    """Download ``file`` to ``target`` and check its SHA-256."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return _download(file, target)
        except OSError as exc:  # includes URLError, HTTPError and timeouts
            if _is_permanent(exc) or attempt == MAX_ATTEMPTS:
                raise
            wait = RETRY_WAIT_SECONDS * 2 ** (attempt - 1)
            logger.warning("Retrying %s in %.0f s: %s", file.url, wait, exc)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _download(file: RemoteFile, target: Path) -> None:
    digest = hashlib.sha256()
    try:
        with _open_url(file.url) as response, open(target, "wb") as out:
            while chunk := response.read(_CHUNK_BYTES):
                digest.update(chunk)
                out.write(chunk)
    except http.client.HTTPException as exc:  # not an OSError
        raise _IncompleteDownload(f"the connection failed: {exc!r}") from exc
    if digest.hexdigest() != file.sha256:
        raise _IncompleteDownload(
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
