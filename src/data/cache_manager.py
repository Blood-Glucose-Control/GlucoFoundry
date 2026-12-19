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
            ...                 # patient files, in the layout the manifest names

Writers build a snapshot in ``snapshots/{id}.tmp/`` (see
:meth:`CacheManager.write_snapshot`), rename it into place and then replace
``CURRENT``; readers resolve ``CURRENT`` once and read only that snapshot. A
reader therefore never sees a part-written dataset, and a processed cache
without ``CURRENT`` (including one written before snapshots existed) counts as
missing.
"""

import json
import logging
import os
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional

import numpy as np
import pandas as pd
import pyarrow as pa

from ..utils.git_info import get_git_commit_hash
from ..utils.os_helper import get_project_root
from ..utils.unit import GLUCOSE_CONVERSION_POLICY
from .dataset_configs import (
    DatasetConfig,
    DatasetSourceType,
    get_dataset_config,
)

logger = logging.getLogger(__name__)

#: Subdirectory of a dataset's processed cache holding persisted patient tables.
PATIENT_TABLES_DIRNAME = "patient_tables"
#: File in :data:`PATIENT_TABLES_DIRNAME` naming the current processed-cache generation.
PATIENT_TABLES_GENERATION_FILE = "GENERATION"
#: Generation reported before a dataset's patient tables were ever invalidated.
INITIAL_PATIENT_TABLES_GENERATION = "initial"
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
#: Layout written by :meth:`SnapshotWriter.write_patient`: one CSV per patient.
PATIENT_CSV_LAYOUT = "patient_csv"
#: File-name suffix of a patient's CSV in the :data:`PATIENT_CSV_LAYOUT` layout.
PATIENT_CSV_SUFFIX = "_full.csv"
_SNAPSHOT_TMP_SUFFIX = ".tmp"
#: Files a pre-snapshot processed cache kept directly in the policy directory.
_LEGACY_PROCESSED_PATTERNS = (
    "*_full.csv",
    "*_full.parquet",
    "patient_timeseries_parquet",
    ".metabonet_train_cache_complete",
)
_warned_legacy_roots: set[Path] = set()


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

    Writers using the :data:`PATIENT_CSV_LAYOUT` call :meth:`write_patient`. Writers
    with their own layout write files under :attr:`path`, call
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
    #: The published snapshot, set once the ``with`` block has exited successfully.
    snapshot: ProcessedSnapshot | None = field(default=None, init=False)
    _patients: set[str] = field(default_factory=set, init=False, repr=False)

    def record_columns(self, frame: pd.DataFrame) -> None:
        """Add ``frame``'s columns and dtypes to the manifest's column schema."""
        for name, dtype in frame.dtypes.items():
            key, value = str(name), str(dtype)
            if self.columns.setdefault(key, value) != value:
                self.columns[key] = "mixed"

    def write_patient(self, patient_id: str, frame: pd.DataFrame) -> None:
        """Write one patient's processed frame (index included) as CSV."""
        if self.layout != PATIENT_CSV_LAYOUT:
            raise ValueError(
                f"write_patient writes the {PATIENT_CSV_LAYOUT!r} layout, "
                f"not {self.layout!r}"
            )
        _check_path_component(patient_id, "Patient id")
        if patient_id in self._patients:
            raise ValueError(f"Patient {patient_id!r} written twice to one snapshot")
        frame.to_csv(self.path / f"{patient_id}{PATIENT_CSV_SUFFIX}", index=True)
        self._patients.add(patient_id)
        self.patient_count = len(self._patients)
        self.record_columns(frame)

    def write_patients(self, data: dict[str, pd.DataFrame]) -> None:
        for patient_id, frame in data.items():
            self.write_patient(patient_id, frame)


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
        if required_files:
            return all((raw_path / file).exists() for file in required_files)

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
        self, dataset_name: str, *, layout: str = PATIENT_CSV_LAYOUT
    ) -> Iterator[SnapshotWriter]:
        """Build a processed snapshot and publish it when the block exits cleanly.

        Files go to a private ``snapshots/<id>.tmp/`` directory. On success the
        manifest is written, the directory is renamed to ``snapshots/<id>/`` and
        ``CURRENT`` is replaced atomically to name it. On any exception the
        temporary directory is removed and ``CURRENT`` is left unchanged, so
        readers keep the previous snapshot (or none).

        A snapshot must contain at least one patient; an empty one raises
        ``ValueError`` and is not published.
        """
        processed_root = self.get_absolute_path_by_type(dataset_name, "processed")
        # Persisted patient tables are derived from the processed data, so they go stale
        # with it. Done before anything is created, so a failure leaves nothing behind.
        self.invalidate_patient_tables(dataset_name)
        snapshots_dir = processed_root / SNAPSHOTS_DIRNAME
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        snapshot_id = _new_snapshot_id()
        # Inside snapshots/ so the final rename stays on one filesystem.
        tmp_dir = snapshots_dir / f"{snapshot_id}{_SNAPSHOT_TMP_SUFFIX}"
        tmp_dir.mkdir()
        writer = SnapshotWriter(path=tmp_dir, layout=layout)
        try:
            yield writer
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
            self._replace_atomically(
                processed_root / CURRENT_SNAPSHOT_FILE,
                lambda path: path.write_text(snapshot_id, encoding="utf-8"),
            )
            writer.snapshot = ProcessedSnapshot(snapshot_id, final_dir, manifest)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        finally:
            # Again once published (or abandoned), so tables built from data read
            # while this snapshot was being written are never current.
            self.invalidate_patient_tables(dataset_name)
        logger.info(
            f"Published processed snapshot {snapshot_id} for {dataset_name} "
            f"({writer.patient_count} patients)"
        )

    def save_full_processed_data(
        self, dataset_name: str, data: dict[str, pd.DataFrame]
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
        """
        with self.write_snapshot(dataset_name) as writer:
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
        file_format: str = "csv",
        keep_columns: List[str] | None = None,
    ) -> dict[str, pd.DataFrame] | None:
        """
        Load per-patient processed data, with a datetime index, from the current snapshot.

        Args:
            dataset_name (str): Name of the dataset
            file_format (str): Kept for compatibility; only ``"csv"`` is supported.
            keep_columns: Columns to read (the datetime column is always read).

        Returns:
            Dictionary with patient IDs as keys and DataFrames as values, or None when
            there is no usable snapshot (the caller should reprocess).

        Raises:
            ValueError: If the current snapshot uses a layout other than
                :data:`PATIENT_CSV_LAYOUT` (such datasets read their own layout).
        """
        if file_format != "csv":
            return None
        snapshot = self.current_snapshot(dataset_name)
        if snapshot is None:
            return None
        if snapshot.layout != PATIENT_CSV_LAYOUT:
            raise ValueError(
                f"Processed snapshot {snapshot.path} uses the {snapshot.layout!r} "
                f"layout, not {PATIENT_CSV_LAYOUT!r}"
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

    def _patient_tables_dir(self, dataset_name: str) -> Path:
        processed_path = self.get_absolute_path_by_type(dataset_name, "processed")
        return processed_path / PATIENT_TABLES_DIRNAME

    @staticmethod
    def _replace_atomically(path: Path, write: Callable[[Path], object]) -> None:
        """Write via ``write(tmp_path)`` then rename, so readers never see partial files."""
        tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            write(tmp_path)
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def patient_tables_generation(self, dataset_name: str) -> str:
        """Current processed-cache generation; changes whenever the tables are invalidated.

        Loaders capture it when they read the processed cache and key their tables by
        it, so a loader holding superseded data cannot publish tables that a loader
        of the reprocessed data would then reuse.

        This makes the tables safe across sequential reprocessing, but it does not
        make the processed cache itself safe to rewrite while another process reads
        it: such a reader can load a mix of old and new patient files.
        """
        generation_file = (
            self._patient_tables_dir(dataset_name) / PATIENT_TABLES_GENERATION_FILE
        )
        try:
            return generation_file.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return INITIAL_PATIENT_TABLES_GENERATION

    def save_patient_tables(
        self,
        dataset_name: str,
        key: str,
        demographics: pd.DataFrame,
        attributes: pd.DataFrame,
    ) -> None:
        """Persist per-patient demographics tables as Parquet under a configuration key.

        Best-effort: the tables can always be rebuilt, so write failures (including
        values Parquet cannot represent) are logged rather than raised. The attribute
        ``value`` column mixes numbers and strings across fields, so it is stored as
        JSON text and decoded on load. Each file is written to a temporary name and
        renamed so concurrent readers never observe a partially written table.
        """
        table_dir = self._patient_tables_dir(dataset_name) / key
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
                f"Could not persist patient tables for {dataset_name}: {exc}"
            )

    def load_patient_tables(
        self, dataset_name: str, key: str
    ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Load persisted (demographics, attributes) tables, or None if absent or unreadable."""
        table_dir = self._patient_tables_dir(dataset_name) / key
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
            logger.warning(
                f"Ignoring unreadable patient tables for {dataset_name}: {exc}"
            )
            return None
        return demographics, attributes

    def invalidate_patient_tables(self, dataset_name: str) -> None:
        """Start a new processed-cache generation and drop persisted patient tables.

        The generation advances before any table is removed, so stale tables become
        unreachable even if their removal fails or a concurrent writer recreates one.
        """
        table_dir = self._patient_tables_dir(dataset_name)
        table_dir.mkdir(parents=True, exist_ok=True)
        self._replace_atomically(
            table_dir / PATIENT_TABLES_GENERATION_FILE,
            lambda path: path.write_text(uuid.uuid4().hex, encoding="utf-8"),
        )
        for entry in table_dir.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)

    def clear_cache(self, dataset_name: Optional[str] = None):
        """
        Clear cache for a specific dataset or all datasets.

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
