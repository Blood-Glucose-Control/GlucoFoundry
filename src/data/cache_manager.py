# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Cache Manager for centralized data caching.

This module provides a centralized cache management system for all datasets.
It handles:
- Automatic data fetching from external sources
- Cache directory structure management
- Raw and processed data storage
- Cache validation and cleanup

The cache structure follows:
Root_dir/cache/data/{DatasetName}/raw
Root_dir/cache/data/{DatasetName}/processed/{glucose_policy}

Processed data is published as immutable snapshots:

    processed/{glucose_policy}/
        CURRENT                 # id of the snapshot readers use
        snapshots/{id}/         # one complete processed dataset
            manifest.json
            patients/batch-00000.parquet ...  # the default layout (see below)

Patient frames are stored by default in the :data:`PATIENT_PARQUET_LAYOUT`: a few
Parquet files, each holding many patients' rows one after another, with each
patient's row count, columns and dtypes in the file's metadata. Loading reads
each file once and slices it back into one frame per patient. Datasets with
their own layout (MetaboNet) name it in the manifest instead.

Writers build a snapshot in ``snapshots/{id}.tmp/`` (see
:meth:`CacheManager.write_snapshot`), rename it into place and then replace
``CURRENT``; readers resolve ``CURRENT`` once and read only that snapshot. A
reader therefore never sees a part-written dataset, and a processed cache
without ``CURRENT`` (including one written before snapshots existed) counts as
missing.

Processing a dataset holds an exclusive lock on ``processed/{policy}/.lock``
(:meth:`CacheManager.processing_lock`), so concurrent cold starts process it
once. Publishing a snapshot also removes abandoned ``.tmp`` directories and
snapshots superseded more than :data:`SNAPSHOT_RETENTION_SECONDS` ago.
Per-patient tables derived from a snapshot (demographics, attributes) are
stored inside it, under ``patient_tables/``, so they can never outlive or
mismatch the data they were built from.
"""

import json
import logging
import os
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pandas.api.types import pandas_dtype

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

from ..utils.git_info import get_git_commit_hash
from ..utils.os_helper import get_project_root
from ..utils.unit import GLUCOSE_CONVERSION_POLICY
from .dataset_configs import (
    DatasetConfig,
    DatasetSourceType,
    get_dataset_config,
)
from .downloads import download_missing_files

logger = logging.getLogger(__name__)

#: Subdirectory of a snapshot holding the patient tables derived from it.
PATIENT_TABLES_DIRNAME = "patient_tables"
#: Exceptions treated as a failed (non-fatal) patient-table write or read.
_PATIENT_TABLE_IO_ERRORS = (OSError, ValueError, TypeError, pa.ArrowException)


#: Subdirectory of a processed cache holding published snapshots.
SNAPSHOTS_DIRNAME = "snapshots"
#: File in a processed cache naming the snapshot readers use.
CURRENT_SNAPSHOT_FILE = "CURRENT"
#: Metadata file inside each snapshot.
SNAPSHOT_MANIFEST_FILE = "manifest.json"
#: Bumped whenever snapshots written by older code must no longer be read.
SNAPSHOT_FORMAT_VERSION = 1
#: Default layout: patients stored back to back in batched Parquet files.
PATIENT_PARQUET_LAYOUT = "patient_parquet"
#: One CSV per patient (the pre-#196 format; kept for comparison benchmarks).
PATIENT_CSV_LAYOUT = "patient_csv"
#: Layouts :meth:`SnapshotWriter.write_patient` and :meth:`CacheManager.load_processed_data` handle.
PATIENT_LAYOUTS = (PATIENT_PARQUET_LAYOUT, PATIENT_CSV_LAYOUT)
#: File-name suffix of a patient's CSV in the :data:`PATIENT_CSV_LAYOUT` layout.
PATIENT_CSV_SUFFIX = "_full.csv"
#: Snapshot subdirectory holding the :data:`PATIENT_PARQUET_LAYOUT` batch files.
PATIENT_BATCHES_DIRNAME = "patients"
#: A batch file is closed once it holds at least this many rows.
DEFAULT_PATIENT_BATCH_ROWS = 1_000_000
_BATCH_FILE_GLOB = "batch-*.parquet"
#: Column holding each row's index value in a batch file.
_BATCH_INDEX_COLUMN = "__index__"
#: Column naming each row's patient in a batch file (for external tools; readers use the metadata).
_BATCH_PATIENT_COLUMN = "__patient_id__"
_BATCH_RESERVED_COLUMNS = (_BATCH_INDEX_COLUMN, _BATCH_PATIENT_COLUMN)
#: Parquet key-value metadata key listing a batch file's patients and their schemas.
_BATCH_METADATA_KEY = b"glucofoundry.patients"
#: Dtype kinds restored on load when a batch stored the column in a wider type
#: (bool, ints, floats, datetimes, timedeltas). Text and other extension dtypes are
#: left as read, so a cache written under one pandas version reads natively under
#: another (``object`` under pandas 2, ``str`` under pandas 3).
_RESTORABLE_DTYPE_KINDS = frozenset("biufMm")
_SNAPSHOT_TMP_SUFFIX = ".tmp"
#: File in the policy directory locked while a dataset is processed.
PROCESSING_LOCK_FILE = ".lock"
#: File written into a snapshot when another one replaces it (UTC ISO time).
SUPERSEDED_MARKER = "SUPERSEDED_AT"
#: How long a superseded snapshot is kept for readers that resolved it earlier.
SNAPSHOT_RETENTION_SECONDS = 24 * 60 * 60
#: Files a pre-snapshot processed cache kept directly in the policy directory.
_LEGACY_PROCESSED_PATTERNS = (
    "*_full.csv",
    "*_full.parquet",
    "patient_timeseries_parquet",
    ".metabonet_train_cache_complete",
    PATIENT_TABLES_DIRNAME,
)
# Per lock file: a thread lock (reentrant, so a thread holding it can publish)
# and, while held, the open descriptor carrying the flock and its depth.
_lock_registry_guard = threading.Lock()
_thread_locks: dict[Path, threading.RLock] = {}
_held_flocks: dict[Path, list[int]] = {}
_warned_legacy_roots: set[Path] = set()


def _drop_inherited_locks() -> None:
    """Give a forked child no part in its parent's processing locks.

    ``flock`` lasts until every copy of the descriptor is closed, so a pool worker
    that outlives a killed parent would otherwise keep the dataset locked. The
    child's bookkeeping would also claim a lock that it does not hold. Closing
    the child's copy does not release the parent's lock.
    """
    global _lock_registry_guard
    for fd, _depth in _held_flocks.values():
        os.close(fd)
    _held_flocks.clear()
    _thread_locks.clear()
    _lock_registry_guard = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_inherited_locks)


def _encode_attribute_value(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    return json.dumps(value)


def _check_path_component(value: str, what: str) -> str:
    """Reject values that cannot be used as a single file-name component."""
    if (
        not isinstance(value, str)
        or value in ("", ".", "..")
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise ValueError(f"{what} {value!r} cannot be used as a file name")
    return value


def _new_snapshot_id() -> str:
    """Sortable, collision-free snapshot id: UTC timestamp plus a random suffix."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class ProcessedSnapshot:
    """A published, complete processed dataset."""

    snapshot_id: str
    path: Path
    manifest: dict[str, Any]

    @property
    def layout(self) -> str:
        return str(self.manifest.get("layout"))

    @property
    def patient_count(self) -> int:
        return int(self.manifest.get("patient_count", 0))

    @property
    def extra(self) -> dict[str, Any]:
        """Writer-specific metadata recorded in the manifest."""
        return dict(self.manifest.get("extra") or {})


@dataclass
class SnapshotWriter:
    """Builds one snapshot in a private directory; see :meth:`CacheManager.write_snapshot`.

    Writers using one of the :data:`PATIENT_LAYOUTS` call :meth:`write_patient`.
    Writers with their own layout write files under :attr:`path`, call
    :meth:`record_columns` for the frames they write and set :attr:`patient_count`.
    Nothing is visible to readers until the ``with`` block exits without error.
    """

    path: Path
    layout: str
    patient_count: int | None = None
    #: Writer-specific metadata stored in the manifest (e.g. options the files depend on).
    extra: dict[str, Any] = field(default_factory=dict)
    #: Column name -> dtype across every frame written (``"mixed"`` on disagreement).
    columns: dict[str, str] = field(default_factory=dict)
    #: :data:`PATIENT_PARQUET_LAYOUT` only: rows after which a batch file is closed.
    batch_rows: int = DEFAULT_PATIENT_BATCH_ROWS
    #: The published snapshot, set once the ``with`` block has exited successfully.
    snapshot: ProcessedSnapshot | None = field(default=None, init=False)
    _patients: set[str] = field(default_factory=set, init=False, repr=False)
    _batch: list[tuple[str, pa.Table, dict[str, Any]]] = field(
        default_factory=list, init=False, repr=False
    )
    _batch_schema: pa.Schema | None = field(default=None, init=False, repr=False)
    _batch_rows: int = field(default=0, init=False, repr=False)
    _batch_files: int = field(default=0, init=False, repr=False)

    def record_columns(self, frame: pd.DataFrame) -> None:
        """Add ``frame``'s columns and dtypes to the manifest's column schema."""
        self._record_dtypes(
            [str(name) for name in frame.columns], [str(d) for d in frame.dtypes]
        )

    def _record_dtypes(self, names: list[str], dtypes: list[str]) -> None:
        for key, value in zip(names, dtypes):
            if self.columns.setdefault(key, value) != value:
                self.columns[key] = "mixed"

    def write_patient(self, patient_id: str, frame: pd.DataFrame) -> None:
        """Write one patient's processed frame, index included."""
        if self.layout not in PATIENT_LAYOUTS:
            raise ValueError(
                f"write_patient writes the {PATIENT_LAYOUTS} layouts, "
                f"not {self.layout!r}"
            )
        _check_path_component(patient_id, "Patient id")
        if patient_id in self._patients:
            raise ValueError(f"Patient {patient_id!r} written twice to one snapshot")
        dtypes = [str(dtype) for dtype in frame.dtypes]
        if self.layout == PATIENT_CSV_LAYOUT:
            frame.to_csv(self.path / f"{patient_id}{PATIENT_CSV_SUFFIX}", index=True)
        else:
            self._add_to_batch(patient_id, frame, dtypes)
        self._patients.add(patient_id)
        self.patient_count = len(self._patients)
        self._record_dtypes([str(name) for name in frame.columns], dtypes)

    def write_patients(self, data: dict[str, pd.DataFrame]) -> None:
        # Legacy read order (see _patient_order), so batches hold neighbours.
        for patient_id in sorted(data, key=_patient_order):
            self.write_patient(patient_id, data[patient_id])

    def finish(self) -> None:
        """Write anything still buffered; called by :meth:`CacheManager.write_snapshot`."""
        self._flush_batch()

    def _add_to_batch(
        self, patient_id: str, frame: pd.DataFrame, dtypes: list[str]
    ) -> None:
        table, spec = _patient_table(patient_id, frame, dtypes)
        schema = table.schema
        if self._batch_schema is not None:
            try:
                schema = pa.unify_schemas(
                    [self._batch_schema, schema], promote_options="permissive"
                )
            except (pa.ArrowTypeError, pa.ArrowInvalid):
                # Same column, incompatible types (e.g. numbers vs text): new file.
                self._flush_batch()
        self._batch.append((patient_id, table, spec))
        self._batch_schema = schema
        self._batch_rows += table.num_rows
        if self._batch_rows >= self.batch_rows:
            self._flush_batch()

    def _flush_batch(self) -> None:
        if not self._batch:
            return
        specs: list[dict[str, Any]] = []
        spec_index: dict[str, int] = {}
        patients = []
        for patient_id, table, spec in self._batch:
            key = json.dumps(spec, sort_keys=True)
            if key not in spec_index:
                spec_index[key] = len(specs)
                specs.append(spec)
            patients.append([patient_id, table.num_rows, spec_index[key]])
        table = pa.concat_tables(
            [table for _, table, _ in self._batch], promote_options="permissive"
        )
        table = table.replace_schema_metadata(
            {_BATCH_METADATA_KEY: json.dumps({"schemas": specs, "patients": patients})}
        )
        batch_dir = self.path / PATIENT_BATCHES_DIRNAME
        batch_dir.mkdir(exist_ok=True)
        pq.write_table(
            table,
            batch_dir / f"batch-{self._batch_files:05d}.parquet",
            row_group_size=max(table.num_rows, 1),
        )
        self._batch_files += 1
        self._batch, self._batch_schema, self._batch_rows = [], None, 0


def _patient_order(patient_id: str) -> str:
    """Sort key giving the order the one-CSV-per-patient cache returned patients in.

    That cache listed ``<id>_full.csv`` files alphabetically, so ``"p10"`` came
    before ``"p1"``. Patient holdout selection samples from the dict's key order,
    so keeping it keeps cached splits unchanged.
    """
    return f"{patient_id}{PATIENT_CSV_SUFFIX}"


def _patient_table(
    patient_id: str, frame: pd.DataFrame, dtypes: list[str]
) -> tuple[pa.Table, dict[str, Any]]:
    """One patient's frame as an Arrow table, plus what is needed to rebuild it exactly.

    Entirely missing columns are stored with Arrow's null type, which merges with
    any other patient's type for that column; the recorded dtype restores them.
    """
    columns = list(frame.columns)
    bad = [c for c in columns if not isinstance(c, str) or c in _BATCH_RESERVED_COLUMNS]
    if (
        bad
        or len(set(columns)) != len(columns)
        or isinstance(frame.index, pd.MultiIndex)
    ):
        raise ValueError(
            f"Cannot cache patient {patient_id!r}: columns must be unique strings "
            f"other than {_BATCH_RESERVED_COLUMNS} and the index a single level "
            f"(offending columns: {bad})"
        )
    spec = {
        "columns": columns,
        "dtypes": dtypes,
        "index_dtype": str(frame.index.dtype),
    }
    rows = len(frame)
    arrays = []
    # Column by column: Table.from_pandas' metadata handling costs ~1 ms per patient.
    for name, values in ((_BATCH_INDEX_COLUMN, frame.index), *frame.items()):
        try:
            array = pa.Array.from_pandas(values)
        except (pa.ArrowException, ValueError, TypeError) as exc:
            raise ValueError(
                f"Cannot cache column {name!r} of patient {patient_id!r} as "
                f"Parquet: {exc}"
            ) from exc
        arrays.append(pa.nulls(rows) if rows and array.null_count == rows else array)
    arrays.append(pa.repeat(pa.scalar(patient_id, pa.string()), rows))
    names = [_BATCH_INDEX_COLUMN, *columns, _BATCH_PATIENT_COLUMN]
    return pa.Table.from_arrays(arrays, names=names), spec


def _restorable_dtype(dtype_name: str, read_dtype: Any) -> Any:
    """The dtype to cast a read column back to, or None to keep it as read.

    A batch can widen a patient's column (ints to floats beside a patient with
    gaps, an all-missing float column to text beside a patient with text), and
    Arrow reads nullable pandas dtypes (``Int8``, ``boolean``, ``Float64``) back
    as NumPy ones. Numeric, boolean and datetime dtypes, NumPy or nullable, are
    restored; text and categories read as stored.
    """
    if str(read_dtype) == dtype_name:
        return None
    try:
        dtype = pandas_dtype(dtype_name)
    except TypeError:
        return None
    return dtype if dtype.kind in _RESTORABLE_DTYPE_KINDS else None


def _cast_or_keep(values: Any, dtype: Any) -> Any:
    if dtype is None:
        return values
    try:
        return values.astype(dtype)
    except (TypeError, ValueError):
        return values


def _with_datetime_index(frame: pd.DataFrame, origin: Path) -> pd.DataFrame:
    """Give ``frame`` a ``datetime``-named DatetimeIndex, as the CSV cache did."""
    if isinstance(frame.index, pd.DatetimeIndex):
        if "datetime" in frame.columns:
            frame = frame.drop(columns="datetime")
    else:
        source = frame["datetime"] if "datetime" in frame.columns else frame.index
        try:
            index = pd.DatetimeIndex(pd.to_datetime(source, format="mixed"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Failed parsing cached datetime values in {origin}"
            ) from exc
        frame = frame.drop(columns="datetime", errors="ignore")
        frame.index = index
    frame.index.name = "datetime"
    return frame


class _DamagedBatchError(ValueError):
    """A batch file's metadata does not describe its rows."""


def _batch_metadata(path: Path, schema: pa.Schema, num_rows: int) -> dict[str, Any]:
    """The batch's patient metadata, checked against the file before it is used.

    Raises:
        _DamagedBatchError: If the metadata is missing or malformed, or its
            patients' row counts do not add up to the rows in the file.
    """
    try:
        metadata = json.loads((schema.metadata or {})[_BATCH_METADATA_KEY])
        specs, patients = metadata["schemas"], metadata["patients"]
        for spec in specs:
            columns, dtypes = spec["columns"], spec["dtypes"]
            if not (
                isinstance(columns, list)
                and isinstance(dtypes, list)
                and len(columns) == len(dtypes)
                and isinstance(spec["index_dtype"], str)
            ):
                raise _DamagedBatchError(f"malformed schema entry {spec!r}")
        total = 0
        for entry in patients:
            patient_id, rows, spec_id = entry
            if not (
                isinstance(patient_id, str)
                and type(rows) is int
                and rows >= 0
                and type(spec_id) is int
                and 0 <= spec_id < len(specs)
            ):
                raise _DamagedBatchError(f"malformed patient entry {entry!r}")
            total += rows
    except _DamagedBatchError as exc:
        raise _DamagedBatchError(f"{path}: {exc}") from None
    except (KeyError, TypeError, ValueError) as exc:
        raise _DamagedBatchError(f"{path}: unreadable patient metadata ({exc!r})")
    if total != num_rows:
        raise _DamagedBatchError(
            f"{path}: metadata lists {total} rows, the file holds {num_rows}"
        )
    if len({entry[0] for entry in patients}) != len(patients):
        raise _DamagedBatchError(f"{path}: a patient is listed twice")
    return metadata


#: Integers above this magnitude are not all representable as float64.
_FLOAT64_EXACT_INT = 2**53


def _batch_frame(table: pa.Table) -> pd.DataFrame:
    """*table* as a frame, without rounding large integers.

    Arrow reads an integer column with gaps (a missing value, or a patient
    without the column) as float64. Columns holding integers float64 cannot
    represent are read as nullable integers instead, and cast back per patient.
    """
    frame = table.to_pandas()
    nullable = {pa.int64(): pd.Int64Dtype(), pa.uint64(): pd.UInt64Dtype()}
    for name, column in zip(table.column_names, table.columns):
        if column.type not in nullable or not column.null_count:
            continue
        bounds = pc.min_max(column).as_py()  # pyright: ignore[reportAttributeAccessIssue]
        if bounds["min"] is None:
            continue
        if max(-bounds["min"], bounds["max"]) > _FLOAT64_EXACT_INT:
            frame[name] = column.to_pandas(types_mapper=nullable.get)
    return frame


def _read_patient_batch(
    path: Path, keep_columns: List[str] | None
) -> dict[str, pd.DataFrame]:
    """Read one batch file and split it back into one frame per patient."""
    parquet_file = pq.ParquetFile(path)
    schema = parquet_file.schema_arrow
    metadata = _batch_metadata(path, schema, parquet_file.metadata.num_rows)
    wanted = None if keep_columns is None else {*keep_columns, "datetime"}
    read = [
        name
        for name in schema.names
        if name == _BATCH_INDEX_COLUMN
        or (name != _BATCH_PATIENT_COLUMN and (wanted is None or name in wanted))
    ]
    table = parquet_file.read(columns=read)
    combined = _batch_frame(table)
    del table
    all_index = pd.Index(combined.pop(_BATCH_INDEX_COLUMN))
    plans = []
    for spec in metadata["schemas"]:
        present = [
            (column, dtype)
            for column, dtype in zip(spec["columns"], spec["dtypes"])
            if column in combined.columns
        ]
        casts = [
            (column, cast)
            for column, dtype in present
            if (cast := _restorable_dtype(dtype, combined[column].dtype)) is not None
        ]
        positions = [combined.columns.get_loc(column) for column, _ in present]
        plans.append(
            (
                # A plain slice when the patient has every column, in order: much
                # cheaper than a column take on each of thousands of patients.
                slice(None)
                if positions == list(range(combined.shape[1]))
                else positions,
                casts,
                _restorable_dtype(spec["index_dtype"], all_index.dtype),
            )
        )
    out: dict[str, pd.DataFrame] = {}
    start = 0
    for patient_id, rows, spec_id in metadata["patients"]:
        positions, casts, index_cast = plans[spec_id]
        stop = start + rows
        frame = combined.iloc[start:stop, positions].copy()
        for column, dtype in casts:
            frame[column] = _cast_or_keep(frame[column], dtype)
        frame.index = _cast_or_keep(all_index[start:stop], index_cast)
        out[str(patient_id)] = _with_datetime_index(frame, path)
        start = stop
    return out


def read_current_snapshot(processed_root: Path) -> ProcessedSnapshot | None:
    """Snapshot named by ``processed_root/CURRENT``, or None if there is no usable one.

    ``processed_root`` is a dataset's processed directory for one glucose policy.
    A missing ``CURRENT``, a missing snapshot directory or manifest, and a snapshot
    written in another format version all read as "no snapshot", so callers
    reprocess rather than read an incomplete or incompatible cache.
    """
    try:
        snapshot_id = (
            (processed_root / CURRENT_SNAPSHOT_FILE).read_text(encoding="utf-8").strip()
        )
    except FileNotFoundError:
        _warn_legacy_files(processed_root)
        return None
    try:
        _check_path_component(snapshot_id, "Snapshot id")
    except ValueError:
        logger.warning(
            f"Ignoring malformed {CURRENT_SNAPSHOT_FILE} in {processed_root}"
        )
        return None
    path = processed_root / SNAPSHOTS_DIRNAME / snapshot_id
    try:
        manifest = json.loads(
            (path / SNAPSHOT_MANIFEST_FILE).read_text(encoding="utf-8")
        )
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        logger.warning(f"Ignoring unreadable processed snapshot {path}: {exc}")
        return None
    if manifest.get("format_version") != SNAPSHOT_FORMAT_VERSION:
        logger.warning(
            f"Ignoring processed snapshot {path} written in format version "
            f"{manifest.get('format_version')!r} (expected {SNAPSHOT_FORMAT_VERSION})"
        )
        return None
    return ProcessedSnapshot(snapshot_id=snapshot_id, path=path, manifest=manifest)


def _mark_superseded(snapshot_dir: Path) -> None:
    """Record when *snapshot_dir* stopped being current (kept if already set).

    The marker is replaced atomically, so it is either absent or complete; one
    that cannot be parsed (e.g. written by older code) is rewritten.
    """
    if _superseded_at(snapshot_dir) is not None:
        return
    marker = snapshot_dir / SUPERSEDED_MARKER
    tmp = snapshot_dir / f"{SUPERSEDED_MARKER}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
        os.replace(tmp, marker)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        logger.warning(f"Could not mark {snapshot_dir} as superseded: {exc}")


def _superseded_at(snapshot_dir: Path) -> float | None:
    """When *snapshot_dir* was superseded (POSIX time), or None if unmarked."""
    try:
        text = (snapshot_dir / SUPERSEDED_MARKER).read_text(encoding="utf-8").strip()
        return datetime.fromisoformat(text).timestamp()
    except (FileNotFoundError, ValueError):
        return None


def _warn_legacy_files(processed_root: Path) -> None:
    """Point out (once) a pre-snapshot cache that is being ignored."""
    if processed_root in _warned_legacy_roots or not processed_root.is_dir():
        return
    if any(any(processed_root.glob(p)) for p in _LEGACY_PROCESSED_PATTERNS):
        _warned_legacy_roots.add(processed_root)
        logger.warning(
            f"Ignoring processed files in {processed_root} written before processed "
            "snapshots; the dataset will be reprocessed. Delete those files once a "
            f"snapshot exists under {processed_root / SNAPSHOTS_DIRNAME}."
        )


class CacheManager:
    """
    Centralized cache manager for dataset storage and retrieval.

    This class manages a unified cache structure for all datasets, handling
    automatic data fetching from external sources and organizing data in a
    consistent directory structure.
    """

    def __init__(
        self,
        cache_root: str = "cache/data",
    ):
        """
        Initialize the cache manager.

        Args:
            cache_root (str): Root directory for cache storage (relative to project root)
        """
        # Make cache root relative to project root, not current working directory
        project_root = get_project_root()
        self.cache_root = project_root / cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def get_dataset_cache_path(self, dataset_name: str) -> Path:
        """
        Get the cache path for a specific dataset.

        Args:
            dataset_name (str): Name of the dataset (can be namespaced like "group/dataset")

        Returns:
            Path: Path to the dataset's cache directory
        """

        return self.cache_root / dataset_name

    def get_absolute_path_by_type(
        self,
        dataset_name: str,
        data_type: Literal["interim", "raw", "processed", "cleaning_step"],
    ) -> Path:
        """
        Get the absolute cache path for a specific dataset and data type.
        """
        config = get_dataset_config(dataset_name)
        relative_cache_path = config.cache_path
        if relative_cache_path is None:
            raise ValueError(f"Cache path not specified for dataset {dataset_name}")
        path = self.get_dataset_cache_path(relative_cache_path) / data_type
        # Scope every processed reader and writer, including derived splits and tables.
        return path / GLUCOSE_CONVERSION_POLICY if data_type == "processed" else path

    def ensure_raw_data(self, dataset_name: str, dataset_config: DatasetConfig) -> Path:
        """
        Ensure raw data iwavailable given a dataset configuration, fetching it if necessary.

        Args:
            dataset_name (str): Name of the dataset
            dataset_config (DatasetConfig): Configuration for the dataset

        Returns:
            Path: Path to the raw data directory where we guarantee the raw data exist

        Raises:
            ValueError: If dataset source is not supported
            RuntimeError: If data fetching fails
        """
        # Absolute raw data path thtat should contain the raw data
        raw_path = self.get_absolute_path_by_type(dataset_name, "raw")

        # Check if raw data already exists
        if self._raw_data_exists(raw_path, dataset_config):
            logger.info(f"Raw data for {dataset_name} already exists in cache")
            return raw_path

        # Fetch data from source
        logger.info(
            f"Raw data for {dataset_name} not found in cache: {raw_path} \n fetching from source"
        )
        source = dataset_config.source
        if source == DatasetSourceType.HUGGING_FACE:
            self._fetch_huggingface_data(dataset_name, raw_path, dataset_config)
        elif source == DatasetSourceType.MANUAL:
            self._fetch_manual_download_data(dataset_name, raw_path, dataset_config)
        elif source == DatasetSourceType.LOCAL:
            self._copy_local_data(dataset_name, raw_path, dataset_config)
        elif source == DatasetSourceType.URL:
            download_missing_files(dataset_config.downloads, raw_path)
            if not self._raw_data_exists(raw_path, dataset_config):
                raise RuntimeError(
                    f"The downloads of '{dataset_name}' don't provide all its "
                    f"required files: {dataset_config.required_files}"
                )
        else:
            raise ValueError(f"Unsupported data source: {source}")

        return raw_path

    def _raw_data_exists(self, raw_path: Path, dataset_config: DatasetConfig) -> bool:
        """
        Check if raw data exists and is valid for a given dataset configuration.

        Args:
            raw_path (Path): Path to raw data directory
            dataset_config (Dict[str, Any]): Dataset configuration

        Returns:
            bool: True if raw data exists and is valid
        """
        if not raw_path.exists():
            return False

        # Check for required files based on dataset configuration
        required_files = dataset_config.required_files
        downloads = dataset_config.downloads
        if required_files or downloads:
            return all((raw_path / file).exists() for file in required_files) and all(
                file.is_in(raw_path) for file in downloads
            )

        return any(raw_path.iterdir())

    # TODO: Test this function once we do have a HuggingFace dataset to test with
    def _fetch_huggingface_data(
        self, dataset_name: str, raw_path: Path, dataset_config: DatasetConfig
    ):
        """
        Fetch data from HuggingFace.

        Args:
            dataset_name (str): Name of the dataset
            raw_path (Path): Path to store the raw data
            dataset_config (Dict[str, Any]): Dataset configuration

        Raises:
            RuntimeError: If HuggingFace data fetching fails
        """
        import json

        raw_path.mkdir(parents=True, exist_ok=True)

        dataset_id = dataset_config.hf_dataset_id
        if not dataset_id:
            raise ValueError(
                f"HuggingFace dataset ID not specified for dataset {dataset_name}"
            )

        try:
            import datasets as hf_datasets

            # First, check if we imported the wrong module by examining the file path
            module_path = str(getattr(hf_datasets, "__file__", ""))

            # Check if this is our local datasets module
            if any(
                indicator in module_path
                for indicator in ["nocturnal", "src/data/datasets"]
            ):
                raise ImportError(
                    f"Import collision: imported local datasets module instead of HuggingFace datasets.\n"
                    f"Local module path: {module_path}\n"
                    f"This happens when your local 'src/data/datasets' module is found before HuggingFace datasets.\n"
                    f"Solutions:\n"
                    f"  1. Install HuggingFace datasets: pip install datasets\n"
                    f"  2. Check your PYTHONPATH doesn't prioritize local modules\n"
                    f"  3. Run from project root directory"
                )

            # Secondary check: verify it has HuggingFace-specific functionality
            if not hasattr(hf_datasets, "Dataset") or not hasattr(
                hf_datasets, "DatasetDict"
            ):
                raise ImportError(
                    f"Wrong datasets library imported. Module path: {module_path}\n"
                    f"Expected: HuggingFace datasets library with Dataset and DatasetDict classes.\n"
                    f"Install with: pip install datasets"
                )

            # Load dataset from HuggingFace
            dataset = hf_datasets.load_dataset(dataset_id, streaming=False)

            # Try to use save_to_disk if available, otherwise fall back to JSON
            try:
                # Use getattr to avoid type checker issues
                save_method = getattr(dataset, "save_to_disk", None)
                if save_method:
                    save_method(str(raw_path))
                    logger.info(
                        f"Downloaded {dataset_name} from HuggingFace (binary format)"
                    )
                    return
            except (AttributeError, Exception):
                pass  # Fall through to JSON export

            # Fallback: save as JSON
            # Use getattr to safely check for items method (DatasetDict)
            items_method = getattr(dataset, "items", None)
            if items_method:
                # DatasetDict-like object with multiple splits
                for split_name, split_dataset in items_method():
                    split_path = raw_path / f"{split_name}.json"
                    # Convert to list and save as JSON
                    data = list(split_dataset)
                    with open(split_path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2, ensure_ascii=False)
            else:
                # Single dataset
                data = list(dataset)
                with open(raw_path / "data.json", "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)

            logger.info(f"Downloaded {dataset_name} from HuggingFace (JSON format)")

        except ImportError:
            raise RuntimeError(
                "HuggingFace datasets library not installed. Install with: pip install datasets"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch HuggingFace data for {dataset_name}: {str(e)}"
            )

    def _fetch_manual_download_data(
        self, dataset_name: str, raw_path: Path, dataset_config: DatasetConfig
    ):
        """
        Fetch data for datasets that require manual download.
        Raises an error with download instructions if data is not present.
        """
        if self._raw_data_exists(raw_path, dataset_config):
            return raw_path

        raise RuntimeError(
            f"Raw data for '{dataset_name}' not found.\n\n"
            f"Download from: {dataset_config.url}\n"
            f"Required files/folders: {dataset_config.required_files}\n"
            f"Place in: {raw_path}\n\n"
            f"See the dataset's README.md for detailed instructions."
        )

    def _copy_local_data(
        self, dataset_name: str, raw_path: Path, dataset_config: DatasetConfig
    ):
        """
        Copy data from local source.

        Args:
            dataset_name (str): Name of the dataset
            raw_path (Path): Path to store the raw data
            dataset_config (Dict[str, Any]): Dataset configuration

        Raises:
            RuntimeError: If local data copying fails
        """
        source_path = dataset_config.cache_path
        if not source_path:
            raise ValueError(
                f"Local source path not specified for dataset {dataset_name}"
            )

        source_path = Path(source_path)
        if not source_path.exists():
            raise RuntimeError(f"Local source path does not exist: {source_path}")

        raw_path.mkdir(parents=True, exist_ok=True)

        try:
            if source_path.is_file():
                shutil.copy2(source_path, raw_path)
            else:
                shutil.copytree(source_path, raw_path, dirs_exist_ok=True)

            logger.info(f"Copied {dataset_name} from local source")

        except Exception as e:
            raise RuntimeError(
                f"Failed to copy local data for {dataset_name}: {str(e)}"
            )

    @contextmanager
    def processing_lock(self, dataset_name: str) -> Iterator[None]:
        """Hold the dataset's processing lock (for its current glucose policy).

        An exclusive ``flock`` on ``processed/<policy>/.lock`` serialises
        processing across processes; a per-file thread lock serialises threads.
        The lock is reentrant within a thread, so a loader holding it can call
        :meth:`write_snapshot`, which takes it too. Readers never take it.
        """
        processed_root = self.get_absolute_path_by_type(dataset_name, "processed")
        processed_root.mkdir(parents=True, exist_ok=True)
        lock_path = processed_root / PROCESSING_LOCK_FILE
        with _lock_registry_guard:
            thread_lock = _thread_locks.setdefault(lock_path, threading.RLock())
        with thread_lock:
            held = _held_flocks.get(lock_path)
            if held is not None:
                held[1] += 1
            else:
                fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o664)
                try:
                    if fcntl is not None:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            logger.info(
                                f"Waiting for another process to finish processing "
                                f"{dataset_name} ({lock_path})"
                            )
                            fcntl.flock(fd, fcntl.LOCK_EX)
                except BaseException:
                    os.close(fd)
                    raise
                _held_flocks[lock_path] = [fd, 1]
            try:
                yield
            finally:
                held = _held_flocks[lock_path]
                held[1] -= 1
                if held[1] == 0:
                    del _held_flocks[lock_path]
                    try:
                        if fcntl is not None:
                            fcntl.flock(held[0], fcntl.LOCK_UN)
                    finally:
                        os.close(held[0])

    def collect_snapshots(
        self,
        dataset_name: str,
        *,
        retention_seconds: float | None = None,
    ) -> list[Path]:
        """Delete abandoned and long-superseded snapshots; return what was removed.

        Runs under the processing lock, so any ``.tmp`` directory belongs to a
        writer that died and is removed. A superseded snapshot is removed once it
        was superseded more than ``retention_seconds`` ago (default
        :data:`SNAPSHOT_RETENTION_SECONDS`), leaving readers that
        resolved it earlier time to finish; a non-current snapshot without a
        marker gets one now. The current snapshot and files written before
        snapshots existed are never touched.
        """
        processed_root = self.get_absolute_path_by_type(dataset_name, "processed")
        snapshots_dir = processed_root / SNAPSHOTS_DIRNAME
        if retention_seconds is None:
            retention_seconds = SNAPSHOT_RETENTION_SECONDS
        removed: list[Path] = []
        with self.processing_lock(dataset_name):
            if not snapshots_dir.is_dir():
                return removed
            current = read_current_snapshot(processed_root)
            now = time.time()
            for entry in sorted(snapshots_dir.iterdir()):
                if not entry.is_dir() or (current and entry == current.path):
                    continue
                if not entry.name.endswith(_SNAPSHOT_TMP_SUFFIX):
                    superseded_at = _superseded_at(entry)
                    if superseded_at is None:
                        _mark_superseded(entry)
                        continue
                    if now - superseded_at < retention_seconds:
                        continue
                try:
                    shutil.rmtree(entry)
                    removed.append(entry)
                except OSError as exc:
                    logger.warning(f"Could not remove old snapshot {entry}: {exc}")
        if removed:
            logger.info(
                f"Removed {len(removed)} old processed snapshot(s) for {dataset_name}"
            )
        return removed

    def current_snapshot(self, dataset_name: str) -> ProcessedSnapshot | None:
        """The processed snapshot readers should use, or None if there is none.

        Resolve it once per load and read only from its ``path``, so a concurrent
        rewrite cannot mix files from two versions of the dataset.
        """
        return read_current_snapshot(
            self.get_absolute_path_by_type(dataset_name, "processed")
        )

    @contextmanager
    def write_snapshot(
        self, dataset_name: str, *, layout: str = PATIENT_PARQUET_LAYOUT
    ) -> Iterator[SnapshotWriter]:
        """Build a processed snapshot and publish it when the block exits cleanly.

        Files go to a private ``snapshots/<id>.tmp/`` directory. On success the
        manifest is written, the directory is renamed to ``snapshots/<id>/`` and
        ``CURRENT`` is replaced atomically to name it. On any exception the
        temporary directory is removed and ``CURRENT`` is left unchanged, so
        readers keep the previous snapshot (or none).

        The whole block runs under :meth:`processing_lock`. After publishing,
        the previous snapshot is marked superseded and old snapshots are
        collected (:meth:`collect_snapshots`).

        A snapshot must contain at least one patient; an empty one raises
        ``ValueError`` and is not published.
        """
        with self.processing_lock(dataset_name):
            with self._write_snapshot_locked(dataset_name, layout) as writer:
                yield writer
            try:
                self.collect_snapshots(dataset_name)
            except OSError as exc:
                logger.warning(f"Snapshot cleanup for {dataset_name} failed: {exc}")

    @contextmanager
    def _write_snapshot_locked(
        self, dataset_name: str, layout: str
    ) -> Iterator[SnapshotWriter]:
        processed_root = self.get_absolute_path_by_type(dataset_name, "processed")
        snapshots_dir = processed_root / SNAPSHOTS_DIRNAME
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        snapshot_id = _new_snapshot_id()
        # Inside snapshots/ so the final rename stays on one filesystem.
        tmp_dir = snapshots_dir / f"{snapshot_id}{_SNAPSHOT_TMP_SUFFIX}"
        tmp_dir.mkdir()
        writer = SnapshotWriter(path=tmp_dir, layout=layout)
        previous: ProcessedSnapshot | None = None
        try:
            yield writer
            writer.finish()
            if not writer.patient_count:
                raise ValueError(
                    f"Refusing to publish an empty processed snapshot for {dataset_name}"
                )
            manifest = {
                "format_version": SNAPSHOT_FORMAT_VERSION,
                "snapshot_id": snapshot_id,
                "dataset": dataset_name,
                "glucose_policy": GLUCOSE_CONVERSION_POLICY,
                "layout": layout,
                "patient_count": int(writer.patient_count),
                "columns": writer.columns,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "git_commit": get_git_commit_hash(),
                "extra": writer.extra,
            }
            (tmp_dir / SNAPSHOT_MANIFEST_FILE).write_text(
                json.dumps(manifest, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
            final_dir = snapshots_dir / snapshot_id
            os.rename(tmp_dir, final_dir)
            previous = read_current_snapshot(processed_root)
            self._replace_atomically(
                processed_root / CURRENT_SNAPSHOT_FILE,
                lambda path: path.write_text(snapshot_id, encoding="utf-8"),
            )
            writer.snapshot = ProcessedSnapshot(snapshot_id, final_dir, manifest)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        if previous is not None:
            _mark_superseded(previous.path)
        logger.info(
            f"Published processed snapshot {snapshot_id} for {dataset_name} "
            f"({writer.patient_count} patients)"
        )

    def save_full_processed_data(
        self,
        dataset_name: str,
        data: dict[str, pd.DataFrame],
        *,
        layout: str = PATIENT_PARQUET_LAYOUT,
    ):
        """
        Save full processed data (before train/validation split) as a new snapshot.
        We split the data at the code level not the cache level because that gives us more flexibility and control.

        Empty ``data`` raises ``ValueError``: processing that yields no patients has
        failed, and returning quietly would leave an older snapshot current for
        the next cached load to serve.

        Args:
            dataset_name (str): Name of the dataset
            data (dict[str, pd.DataFrame]): Dictionary mapping patient_id -> DataFrame
            layout: One of :data:`PATIENT_LAYOUTS`; the default stores batched Parquet.
        """
        with self.write_snapshot(dataset_name, layout=layout) as writer:
            writer.write_patients(data)

    def _load_cached_patient_csv(
        self, csv_file: Path, keep_columns: List[str] | None = None
    ) -> pd.DataFrame:
        """Load a cached patient CSV and normalize datetime index/column shape."""
        read_columns: List[str] | None = None
        if keep_columns is not None:
            header_columns = pd.read_csv(csv_file, nrows=0).columns.tolist()
            if not header_columns:
                raise ValueError(f"No columns found in cached patient file {csv_file}")

            if "datetime" in header_columns:
                datetime_source_col = "datetime"
            elif "datetime.1" in header_columns:
                datetime_source_col = "datetime.1"
            else:
                datetime_source_col = str(header_columns[0])

            requested_columns = set(keep_columns)
            requested_columns.add(datetime_source_col)
            read_columns = [
                column for column in header_columns if column in requested_columns
            ]
            if datetime_source_col not in read_columns:
                read_columns.insert(0, datetime_source_col)

        df = pd.read_csv(csv_file, low_memory=False, usecols=read_columns)

        datetime_source_col: str
        if "datetime" in df.columns:
            datetime_source_col = "datetime"
        elif "datetime.1" in df.columns:
            datetime_source_col = "datetime.1"
        else:
            datetime_source_col = str(df.columns[0])

        try:
            datetime_index = pd.to_datetime(
                df[datetime_source_col],
                format="mixed",
                errors="raise",
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Failed parsing cached datetime values in "
                f"{csv_file} (column: {datetime_source_col})"
            ) from exc

        df = df.drop(columns=[datetime_source_col])

        if datetime_source_col == "datetime" and "datetime.1" in df.columns:
            df = df.drop(columns=["datetime.1"])

        df.index = pd.DatetimeIndex(datetime_index, name="datetime")
        return df

    def load_full_processed_data(
        self, dataset_name: str
    ) -> Optional[Dict[str, pd.DataFrame]]:
        """
        Load full processed data (before train/validation split) from the current snapshot.

        Args:
            dataset_name (str): Name of the dataset

        Returns:
            Dictionary with patient IDs as keys and DataFrames as values, or None if not found
        """
        return self.load_processed_data(dataset_name)

    def save_split_data(
        self,
        dataset_name: str,
        train_data: dict[str, pd.DataFrame],
        validation_data: dict[str, pd.DataFrame],
        split_params: dict,
    ):
        """
        Save train/validation split data as serialized files.

        Args:
            dataset_name (str): Name of the dataset
            train_data (dict[str, pd.DataFrame]): Training data
            validation_data (dict[str, pd.DataFrame]): Validation data
            split_params (dict): Parameters used for the split (for reproducibility)
        """
        import pickle

        processed_path = self.get_absolute_path_by_type(dataset_name, "processed")
        splits_path = processed_path / "splits"
        splits_path.mkdir(parents=True, exist_ok=True)

        # Create a unique split identifier based on parameters
        split_id = self._get_split_id(split_params)
        split_file = splits_path / f"split_{split_id}.pkl"

        split_data = {
            "train_data": train_data,
            "validation_data": validation_data,
            "split_params": split_params,
        }

        with open(split_file, "wb") as f:
            pickle.dump(split_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info(
            f"Saved train/validation split for {dataset_name} with split_id: {split_id}"
        )

    def load_split_data(
        self, dataset_name: str, split_params: dict
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]] | None:
        """
        Load train/validation split data from serialized files.

        Args:
            dataset_name (str): Name of the dataset
            split_params (dict): Parameters used for the split

        Returns:
            Tuple of (train_data, validation_data) or None if not found
        """
        import pickle

        processed_path = self.get_absolute_path_by_type(dataset_name, "processed")
        splits_path = processed_path / "splits"

        if not splits_path.exists():
            return None

        split_id = self._get_split_id(split_params)
        split_file = splits_path / f"split_{split_id}.pkl"

        if split_file.exists():
            try:
                with open(split_file, "rb") as f:
                    split_data = pickle.load(f)

                # Verify split parameters match
                if split_data["split_params"] == split_params:
                    return split_data["train_data"], split_data["validation_data"]
                else:
                    logger.warning(
                        f"Split parameters mismatch for {dataset_name}, split_id: {split_id}"
                    )
            except Exception as e:
                logger.error(f"Error loading split data: {e}")

        return None

    def _get_split_id(self, split_params: dict) -> str:
        """
        Generate a unique identifier for split parameters.

        Args:
            split_params (dict): Parameters used for the split

        Returns:
            str: Unique identifier for the split
        """
        import hashlib
        import json

        # Sort keys to ensure consistent hashing
        sorted_params = json.dumps(split_params, sort_keys=True)
        return hashlib.md5(sorted_params.encode()).hexdigest()[:8]

    def load_processed_data(
        self,
        dataset_name: str,
        file_format: str | None = None,
        keep_columns: List[str] | None = None,
        snapshot: ProcessedSnapshot | None = None,
    ) -> dict[str, pd.DataFrame] | None:
        """
        Load per-patient processed data, with a datetime index, from the current snapshot.

        Args:
            dataset_name (str): Name of the dataset
            file_format: Ignored; the snapshot's manifest names its layout.
            keep_columns: Columns to read (the datetime column is always read).
            snapshot: Read this snapshot instead of resolving ``CURRENT`` again
                (callers that also key derived data by it pass the one they hold).

        Returns:
            Dictionary with patient IDs as keys and DataFrames as values, or None when
            there is no usable snapshot (the caller should reprocess). Patients come
            back in the order the one-CSV-per-patient cache listed them.

        Raises:
            ValueError: If the current snapshot uses a layout other than
                :data:`PATIENT_LAYOUTS` (such datasets read their own layout).
        """
        del file_format
        if snapshot is None:
            snapshot = self.current_snapshot(dataset_name)
        if snapshot is None:
            return None
        if snapshot.layout == PATIENT_PARQUET_LAYOUT:
            return self._load_patient_batches(snapshot, keep_columns)
        if snapshot.layout != PATIENT_CSV_LAYOUT:
            raise ValueError(
                f"Processed snapshot {snapshot.path} uses the {snapshot.layout!r} "
                f"layout, not one of {PATIENT_LAYOUTS}"
            )
        csv_files = sorted(snapshot.path.glob(f"*{PATIENT_CSV_SUFFIX}"))
        if len(csv_files) != snapshot.patient_count:
            logger.warning(
                f"Processed snapshot {snapshot.path} lists {snapshot.patient_count} "
                f"patients but holds {len(csv_files)} files; reprocessing"
            )
            return None
        return {
            csv_file.name[: -len(PATIENT_CSV_SUFFIX)]: self._load_cached_patient_csv(
                csv_file, keep_columns=keep_columns
            )
            for csv_file in csv_files
        }

    @staticmethod
    def _load_patient_batches(
        snapshot: ProcessedSnapshot, keep_columns: List[str] | None
    ) -> dict[str, pd.DataFrame] | None:
        """Read a :data:`PATIENT_PARQUET_LAYOUT` snapshot; None if it is damaged."""
        files = sorted((snapshot.path / PATIENT_BATCHES_DIRNAME).glob(_BATCH_FILE_GLOB))
        data: dict[str, pd.DataFrame] = {}
        try:
            for batch_file in files:
                data.update(_read_patient_batch(batch_file, keep_columns))
        except (OSError, _DamagedBatchError, pa.ArrowException) as exc:
            logger.warning(
                f"Unreadable processed snapshot {snapshot.path} ({exc}); reprocessing"
            )
            return None
        if len(data) != snapshot.patient_count:
            logger.warning(
                f"Processed snapshot {snapshot.path} lists {snapshot.patient_count} "
                f"patients but its batch files hold {len(data)}; reprocessing"
            )
            return None
        return {
            patient_id: data[patient_id]
            for patient_id in sorted(data, key=_patient_order)
        }

    def load_nested_test_data(
        self, dataset_name: str, dataset_type: str
    ) -> dict[str, dict[str, pd.DataFrame]] | None:
        """
        Load nested test data from compressed pickle file.

        Args:
            dataset_name (str): Name of the dataset
            dataset_type (str): Type of dataset (should be "test")

        Returns:
            Nested dictionary {patient_id: {row_id: DataFrame}} or None if not found
        """
        import gzip
        import pickle

        processed_path = self.get_absolute_path_by_type(dataset_name, "processed")

        nested_data_file = processed_path / "nested_test_data.pkl.gz"

        if nested_data_file.exists():
            try:
                with gzip.open(nested_data_file, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                logger.error(f"Error loading nested test data: {e}")
                return None

        return None

    def save_nested_test_data(
        self, dataset_name: str, nested_data: dict[str, dict[str, pd.DataFrame]]
    ) -> None:
        """Save nested test data as a compressed pickle file."""
        import gzip
        import pickle

        processed_path = self.get_absolute_path_by_type(dataset_name, "processed")
        processed_path.mkdir(parents=True, exist_ok=True)
        nested_data_file = processed_path / "nested_test_data.pkl.gz"

        def write(path: Path) -> None:
            with gzip.open(path, "wb") as f:
                pickle.dump(nested_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        self._replace_atomically(nested_data_file, write)

    def nested_test_data_exists(self, dataset_name: str, dataset_type: str) -> bool:
        """
        Check if nested test data exists in cache.

        Args:
            dataset_name (str): Name of the dataset
            dataset_type (str): Type of dataset

        Returns:
            bool: True if nested test data exists, False otherwise
        """
        processed_path = self.get_absolute_path_by_type(dataset_name, "processed")
        nested_data_file = processed_path / "nested_test_data.pkl.gz"
        return nested_data_file.exists()

    @staticmethod
    def _replace_atomically(path: Path, write: Callable[[Path], object]) -> None:
        """Write via ``write(tmp_path)`` then rename, so readers never see partial files."""
        tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            write(tmp_path)
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def save_patient_tables(
        self,
        snapshot: ProcessedSnapshot,
        key: str,
        demographics: pd.DataFrame,
        attributes: pd.DataFrame,
    ) -> None:
        """Persist per-patient tables built from *snapshot*, under a configuration key.

        The tables live inside the snapshot (``patient_tables/<key>/``), so they
        are only ever read with the data they were built from and are removed
        with it. Best-effort: the tables can always be rebuilt, so write failures (including
        values Parquet cannot represent) are logged rather than raised. The attribute
        ``value`` column mixes numbers and strings across fields, so it is stored as
        JSON text and decoded on load. Each file is written to a temporary name and
        renamed so concurrent readers never observe a partially written table.
        """
        table_dir = snapshot.path / PATIENT_TABLES_DIRNAME / key
        try:
            if "value" in attributes.columns:
                attributes = attributes.assign(
                    value=attributes["value"].map(_encode_attribute_value)
                )
            table_dir.mkdir(parents=True, exist_ok=True)
            self._replace_atomically(
                table_dir / "demographics.parquet",
                lambda path: demographics.to_parquet(path),
            )
            self._replace_atomically(
                table_dir / "attributes.parquet",
                lambda path: attributes.to_parquet(path, index=False),
            )
        except _PATIENT_TABLE_IO_ERRORS as exc:
            logger.warning(
                f"Could not persist patient tables in {snapshot.path}: {exc}"
            )

    def load_patient_tables(
        self, snapshot: ProcessedSnapshot, key: str
    ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Tables persisted in *snapshot* under *key*, or None if absent or unreadable."""
        table_dir = snapshot.path / PATIENT_TABLES_DIRNAME / key
        demographics_file = table_dir / "demographics.parquet"
        attributes_file = table_dir / "attributes.parquet"
        if not (demographics_file.exists() and attributes_file.exists()):
            return None
        try:
            demographics = pd.read_parquet(demographics_file)
            attributes = pd.read_parquet(attributes_file)
            if "value" in attributes.columns:
                attributes["value"] = attributes["value"].map(json.loads)
        except _PATIENT_TABLE_IO_ERRORS as exc:
            logger.warning(f"Ignoring unreadable patient tables in {table_dir}: {exc}")
            return None
        return demographics, attributes

    def clear_cache(self, dataset_name: Optional[str] = None):
        """
        Clear cache for a specific dataset or all datasets.

        Deletes raw data, every processed snapshot and the processing lock file,
        so run it only when no job is reading or processing the dataset.

        Args:
            dataset_name (Optional[str]): Name of the dataset to clear, or None for all
        """
        if dataset_name:
            dataset_path = self.get_dataset_cache_path(dataset_name)
            if dataset_path.exists():
                shutil.rmtree(dataset_path)
                logger.info(f"Cleared cache for {dataset_name}")
        else:
            if self.cache_root.exists():
                shutil.rmtree(self.cache_root)
                self.cache_root.mkdir(parents=True, exist_ok=True)
                logger.info("Cleared all cache")


# Global cache manager instance
_cache_manager = None


def get_cache_manager() -> CacheManager:
    """
    Get the global cache manager instance.

    Returns:
        CacheManager: The global cache manager instance
    """
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = CacheManager()
    return _cache_manager
