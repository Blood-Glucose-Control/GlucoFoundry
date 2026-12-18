# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Dataset handling base module.

This module provides the foundation for all dataset-related functionality through
the DatasetBase abstract class. It establishes a consistent interface for loading,
processing, and validating different types of datasets used throughout the project.

The module implements a standard two-phase data loading pattern:
1. Load raw data from source
2. Process raw data into a format suitable for analysis and modeling

This design promotes:
- Consistency across different dataset implementations
- Separation of concerns between data acquisition and processing
- Easy extensibility for new dataset types
- Data validation to prevent downstream errors

Example:
    To use this module, create a subclass of DatasetBase for your specific dataset:

    ```python
    from ..dataset_base import DatasetBase

    class MyCustomDataset(DatasetBase):
        @property
        def dataset_name(self):
            return "custom_dataset"

        def load_raw(self):
            # Implementation for loading raw data
            return raw_df

        def load_data(self):
            if self.raw_data is None:
                self.raw_data = self.load_raw()
            return self._process_raw_data()

        def _process_raw_data(self):
            # Implementation for processing the raw data
            return processed_df
    ```
"""

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any, Mapping, TypeGuard

import numpy as np
import pandas as pd

from ...utils.unit import mg_dl_to_mmol_l
from ..cache_manager import CacheManager, ProcessedSnapshot
from ..demographics import CANONICAL_DEMOGRAPHICS, FieldKind, Temporality

PatientID = str
PatientDataFrame = pd.DataFrame
ProcessedPatientDataFrames = dict[PatientID, PatientDataFrame]

logger = logging.getLogger(__name__)

REQUIRED_KEEP_COLUMNS = ["datetime", "patient_id", "bg_mM"]
#: Bump when the persisted patient-table layout or derivation changes.
PATIENT_TABLES_FORMAT_VERSION = 3


def _normalize_demographic_value(
    canonical: str,
    value: Any,
    value_map: Mapping[str, Mapping[str, str]] | None = None,
) -> Any:
    """Normalize a demographic value to its canonical representation.

    Canonical categorical fields use string category labels, so categorical values
    are coerced to ``str`` (whole-number floats like ``1.0`` become ``"1"``, not
    ``"1.0"``) and then translated through ``value_map[canonical]`` (a dataset's
    :attr:`DatasetBase.DEMOGRAPHIC_VALUE_MAP`). Continuous values are left as-is.

    Raises:
        ValueError: If a categorical field declares a vocabulary and the value
            is not in it.
    """
    field = CANONICAL_DEMOGRAPHICS.get(canonical)
    if field is None or field.kind is not FieldKind.CATEGORICAL:
        return value
    if pd.isna(value):
        return value
    if isinstance(value, float) and value.is_integer():
        label = str(int(value))
    else:
        label = str(value)
    label = (value_map or {}).get(canonical, {}).get(label, label)
    if field.categories is not None and label not in field.categories:
        raise ValueError(
            f"{label!r} is not a canonical {canonical!r} value "
            f"{list(field.categories)}; map it with DEMOGRAPHIC_VALUE_MAP"
        )
    return label


def _normalize_demographic_values(
    canonical: str,
    values: np.ndarray,
    value_map: Mapping[str, Mapping[str, str]] | None = None,
) -> np.ndarray:
    """Normalize every value of a demographic column (see :func:`_normalize_demographic_value`).

    Applied before taking a mode or building intervals, so raw codes that map to
    the same label count together and every value is validated. Only distinct
    values are normalized, which keeps constant per-patient columns cheap.
    """
    field = CANONICAL_DEMOGRAPHICS.get(canonical)
    if field is None or field.kind is not FieldKind.CATEGORICAL:
        return values
    present = ~pd.isna(values)
    if not present.any():
        return values
    observed = values[present]
    first = observed[0]
    if bool(np.all(observed == first)):  # fast path: constant per patient
        label = _normalize_demographic_value(canonical, first, value_map)
        if label == first:
            return values  # already canonical: no copy needed
        normalized = values.astype(object)
        normalized[present] = label
        return normalized
    lookup = {
        raw: _normalize_demographic_value(canonical, raw, value_map)
        for raw in pd.unique(observed)
    }
    normalized = values.astype(object)
    normalized[present] = [lookup[raw] for raw in observed]
    return normalized


#: Column schema of the time-varying attribute interval table.
ATTRIBUTE_INTERVAL_COLUMNS = ["patient_id", "field", "value", "valid_from", "valid_to"]


def _empty_attributes_table() -> pd.DataFrame:
    frame = pd.DataFrame({column: [] for column in ATTRIBUTE_INTERVAL_COLUMNS})
    frame["valid_from"] = pd.to_datetime(frame["valid_from"])
    frame["valid_to"] = pd.to_datetime(frame["valid_to"])
    return frame


def _datetime_index(patient_df: pd.DataFrame) -> "pd.DatetimeIndex | None":
    """The patient frame's DatetimeIndex (or one derived from a ``datetime`` column)."""
    if isinstance(patient_df.index, pd.DatetimeIndex):
        return patient_df.index
    if "datetime" in patient_df.columns:
        return pd.DatetimeIndex(pd.to_datetime(patient_df["datetime"], errors="coerce"))
    return None


def _value_intervals(
    values: np.ndarray, times: pd.DatetimeIndex
) -> list[tuple[Any, pd.Timestamp, Any]]:
    """Collapse a value array over ``times`` into ``(value, valid_from, valid_to)`` runs.

    Consecutive equal values form one interval; ``valid_from`` is the first
    timestamp of the run and ``valid_to`` is the first timestamp of the next run
    (exclusive), or ``NaT`` for the final (open-ended) run. Missing values and
    missing timestamps are dropped first, so a sparsely-measured field (e.g.
    HbA1c) yields one interval per recorded value that holds until the next
    measurement. Operates on NumPy arrays to keep per-patient overhead low.
    """
    keep = ~(pd.isna(values) | times.isna())
    if not keep.any():
        return []
    if not keep.all():
        values = values[keep]
        times = pd.DatetimeIndex(times[keep])
    if not times.is_monotonic_increasing:
        order = times.argsort(kind="stable")
        values = values[order]
        times = pd.DatetimeIndex(times[order])
    change = np.empty(len(values), dtype=bool)
    change[0] = True
    change[1:] = values[1:] != values[:-1]
    run_starts = np.flatnonzero(change)
    starts = list(times[run_starts])
    ends: list[Any] = [*starts[1:], pd.NaT]
    return list(zip(values[run_starts].tolist(), starts, ends))


def _modal_value(values: np.ndarray) -> Any:
    """Most frequent non-missing value (smallest on ties), or ``None`` if none."""
    present = values[~pd.isna(values)]
    if len(present) == 0:
        return None
    first = present[0]
    if bool(np.all(present == first)):
        return first  # fast path: constant per patient (the common case)
    return pd.Series(present).mode().iloc[0]


class DatasetBase(ABC):
    """Base class for dataset loading and processing.

    This abstract base class defines the interface for dataset handling classes
    in the nocturnal project. It provides a standardized way to load, process,
    and validate datasets. All dataset loaders should inherit from this class
    and implement its abstract methods.

    The class follows a two-phase data loading pattern:
    1. Load raw data using `load_raw()`
    2. Process that data into a usable form using `load_data()`

    Attributes:
        processed_data: Processed per-patient data keyed by patient ID.
        raw_data: The raw dataset without processing.
    """

    def __init__(self):
        self.processed_data: ProcessedPatientDataFrames | None = None
        self.raw_data: Any = None
        self._patient_demographics_cache: pd.DataFrame | None = None
        self._patient_attributes_cache: pd.DataFrame | None = None
        # Processed snapshot processed_data was read from, or None when it was freshly
        # processed; only snapshot-backed data persists/reuses the patient tables.
        self._cache_snapshot: ProcessedSnapshot | None = None

    #: Per-dataset mapping of a raw per-row column name -> canonical demographic
    #: field name (see :data:`src.data.demographics.CANONICAL_DEMOGRAPHICS`).
    #: Columns already named with a canonical field are picked up automatically;
    #: override this only to rename a dataset's raw demographic columns onto the
    #: canonical vocabulary.
    DEMOGRAPHIC_COLUMN_MAP: dict[str, str] = {}

    #: Per-dataset translation of raw categorical codes onto the canonical
    #: vocabulary: canonical field name -> {raw value as a string -> canonical
    #: value}. Whole-number codes are matched as integers (``1.0`` -> ``"1"``).
    #: Values a field's vocabulary does not declare are rejected.
    DEMOGRAPHIC_VALUE_MAP: dict[str, dict[str, str]] = {}

    # ==================== Properties ====================
    @property
    @abstractmethod
    def dataset_name(self):
        """Get the name of the dataset.

        Returns:
            str: Name of the dataset, use: DatasetSourceType.[data_name].value
        """
        raise NotImplementedError("'dataset_name()' must be implemented by subclass")

    @property
    @abstractmethod
    def description(self):
        """Get the description of the dataset.

        Returns:
            str: Description of the dataset
        """
        raise NotImplementedError("'description()' must be implemented by subclass")

    @property
    def num_patients(self) -> int:
        """Get the number of patients in the dataset.

        Returns:
            int: The count of processed patients, or 0 if no data is loaded.
        """
        return len(self.processed_data) if isinstance(self.processed_data, dict) else 0

    @property
    def patient_ids(self) -> list[str]:
        """Get list of patient IDs in the dataset.

        Returns:
            list[str]: List of patient ID strings, or empty list if no data.
        """
        if not isinstance(self.processed_data, dict):
            return []
        return [str(patient_id) for patient_id in self.processed_data.keys()]

    @property
    def data_shape_summary(self) -> dict[str, tuple[int, int]]:
        """Get a summary of the data shape.

        Returns a dict mapping patient_id to shape tuple (rows, cols).

        Returns:
            dict[str, tuple[int, int]]: Patient-to-shape mapping.
                Empty dict if no processed data is loaded.
        """
        if not isinstance(self.processed_data, dict):
            return {}

        result: dict[str, tuple[int, int]] = {}
        for patient_id, patient_data in self.processed_data.items():
            if isinstance(patient_data, pd.DataFrame):
                result[str(patient_id)] = patient_data.shape
        return result

    @property
    def dataset_info(self) -> dict[str, object]:
        """Get high-level dataset metadata and summary statistics."""
        info: dict[str, object] = {
            "dataset_name": self.dataset_name,
            "num_patients": self.num_patients,
            "patient_ids": self.patient_ids,
            "timesteps_per_patient": {
                "min": 0,
                "max": 0,
                "mean": 0.0,
                "median": 0.0,
                "total": 0,
            },
            "date_span": {"start": None, "end": None, "num_days": 0},
            "glucose_summary_mmol_l": {
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
                "count": 0,
            },
            "demographics_coverage": {},
        }

        if not self.processed_data:
            return info

        patient_lengths = pd.Series(
            [len(patient_df) for patient_df in self.processed_data.values()],
            dtype="int64",
        )
        info["timesteps_per_patient"] = {
            "min": int(patient_lengths.min()),
            "max": int(patient_lengths.max()),
            "mean": float(patient_lengths.mean()),
            "median": float(patient_lengths.median()),
            "total": int(patient_lengths.sum()),
        }

        # Per-patient bounds keep this linear; appending every patient's index is quadratic.
        span_starts: list[pd.Timestamp] = []
        span_ends: list[pd.Timestamp] = []
        glucose_series_list: list[pd.Series] = []
        for patient_df in self.processed_data.values():
            if isinstance(patient_df.index, pd.DatetimeIndex):
                patient_datetime = patient_df.index
            elif "datetime" in patient_df.columns:
                patient_datetime = pd.DatetimeIndex(
                    pd.to_datetime(patient_df["datetime"], errors="coerce")
                )
            else:
                patient_datetime = pd.DatetimeIndex([])

            patient_datetime = patient_datetime[~pd.isna(patient_datetime)]
            if len(patient_datetime) > 0:
                span_starts.append(pd.Timestamp(patient_datetime.min()))
                span_ends.append(pd.Timestamp(patient_datetime.max()))

            if "bg_mM" in patient_df.columns:
                patient_bg = pd.to_numeric(
                    patient_df["bg_mM"], errors="coerce"
                ).dropna()
            elif "bg_mg_dl" in patient_df.columns:
                patient_bg = mg_dl_to_mmol_l(
                    pd.to_numeric(patient_df["bg_mg_dl"], errors="coerce").dropna()
                )
            else:
                patient_bg = pd.Series(dtype="float64")

            if not patient_bg.empty:
                glucose_series_list.append(patient_bg)

        if span_starts:
            span_start = min(span_starts)
            span_end = max(span_ends)
            span_days = int((span_end.normalize() - span_start.normalize()).days + 1)
            info["date_span"] = {
                "start": span_start,
                "end": span_end,
                "num_days": span_days,
            }

        if glucose_series_list:
            all_glucose = pd.concat(glucose_series_list, ignore_index=True)
            info["glucose_summary_mmol_l"] = {
                "mean": float(all_glucose.mean()),
                "std": float(all_glucose.std()),
                "min": float(all_glucose.min()),
                "max": float(all_glucose.max()),
                "count": int(all_glucose.count()),
            }

        data_metrics = getattr(self, "data_metrics", None)
        if data_metrics:
            info["metrics"] = data_metrics

        info["demographics_coverage"] = self._demographics_coverage()

        return info

    def _demographics_coverage(self) -> dict[str, dict[str, object]]:
        """Per canonical field present: temporality, patient count and fraction."""
        num_patients = self.num_patients
        coverage: dict[str, dict[str, object]] = {}
        static = self.patient_demographics
        for field_name in static.columns:
            n = int(static[field_name].notna().sum())
            coverage[str(field_name)] = {
                "temporality": Temporality.STATIC.value,
                "n_patients": n,
                "fraction": n / num_patients if num_patients else 0.0,
            }
        attributes = self.patient_attributes
        if not attributes.empty:
            counts = attributes.groupby("field")["patient_id"].nunique()
            for field_name, n in counts.items():
                coverage[str(field_name)] = {
                    "temporality": Temporality.TIME_VARYING.value,
                    "n_patients": int(n),
                    "fraction": int(n) / num_patients if num_patients else 0.0,
                }
        return dict(sorted(coverage.items()))

    # ==================== Public Abstract Methods ====================
    @abstractmethod
    def load_raw(self):
        """Load the raw dataset without any processing.

        Returns:
            pd.DataFrame or pd.Series: The raw dataset
        """
        raise NotImplementedError("'load_raw()' must be implemented by subclass")

    # ==================== Public Methods ====================
    def load_data(self) -> None:
        """Load processed data, split train/validation data, and populate metadata.

        The default flow is:
        1. Try loading cached processed data when `use_cached=True`.
        2. If no cache is available, take the dataset's processing lock. If
           another process published a new snapshot while this one waited, read
           it after releasing the lock (waiters do not take turns reading the
           whole dataset); otherwise call the subclass `_process_and_cache_data()`
           while holding it.
        3. Split `processed_data` into train/validation dictionaries.

        Side Effects:
            Sets self.processed_data
        """
        use_cached = getattr(self, "use_cached", False)
        missed: str | None = None
        if use_cached:
            missed = self._current_snapshot_id()
            if self._use_cached_processed_data():
                return
        published: ProcessedSnapshot | None = None
        processed_data: Any = None
        with self._processing_lock():
            if use_cached:
                current = self._current_snapshot()
                if current is not None and current.snapshot_id != missed:
                    published = current
            if published is None:
                processed_data = self._process_and_cache_data()
        if published is not None:
            if self._use_cached_processed_data(published):
                return
            with self._processing_lock():
                processed_data = self._process_and_cache_data()
        if not self._is_processed_patient_data(processed_data):
            raise TypeError(
                "Processed data must be a dict[str, DataFrame]. "
                "Child loader returned an invalid processed data shape."
            )
        self.processed_data = self._apply_keep_columns_filter(processed_data)
        self._cache_snapshot = None
        self._reset_patient_tables()

    def _use_cached_processed_data(
        self, snapshot: ProcessedSnapshot | None = None
    ) -> bool:
        """Load processed data from *snapshot* (default: the current one).

        False when there is no snapshot or it cannot be read.
        """
        self._cache_snapshot = None
        cached_data = (
            self._load_cached_processed_data()
            if snapshot is None
            else self._load_cached_processed_data(snapshot)
        )
        if cached_data is None:
            return False
        self.processed_data = cached_data
        self._reset_patient_tables()
        return True

    def _processing_lock(self):
        """The dataset's processing lock, or a no-op without a cache manager."""
        cache_manager = getattr(self, "cache_manager", None)
        lock = getattr(cache_manager, "processing_lock", None)
        return lock(self.dataset_name) if lock is not None else nullcontext()

    def get_patient_dataframe(self, patient_id: str) -> pd.DataFrame | None:
        """Get processed data for a single patient.

        Args:
            patient_id: Patient identifier string.

        Returns:
            DataFrame for the patient, or None if not found.
        """
        if not self.processed_data:
            return None
        return self.processed_data.get(patient_id)

    def get_stacked_patient_dataframe(self) -> pd.DataFrame:
        """Combine all patients' data into a single DataFrame.

        Returns:
            Combined DataFrame with patient data indexed by (patient_id, datetime).

        Raises:
            ValueError: If no data available.
        """
        if not self.processed_data:
            raise ValueError("No processed data available.")

        return pd.concat(
            self.processed_data.values(),
            keys=self.processed_data.keys(),
            names=["patient_id", "datetime"],
        )

    @property
    def patient_demographics(self) -> pd.DataFrame:
        """One row per patient of **static** demographic fields (cached).

        Columns are canonical static demographic fields (see
        :data:`src.data.demographics.CANONICAL_DEMOGRAPHICS`) that this dataset
        provides, indexed by ``patient_id``; each value is the patient's constant
        (modal) value for that field. Datasets without demographics return an empty
        frame (``patient_id`` index only). Time-varying fields (CGM device, insulin
        modality, HbA1c, ...) are intentionally excluded here — they can change
        mid-study and are resolved per-episode by the time-aware attribute model.

        A dataset exposes demographics either by naming its per-row columns with a
        canonical field or by declaring :attr:`DEMOGRAPHIC_COLUMN_MAP`. The table is
        computed on first access after the dataset is loaded and cached in memory;
        when the processed data came from a processed snapshot it is also persisted
        as Parquet inside that snapshot, keyed by the settings it depends on
        (``keep_columns``, :attr:`DEMOGRAPHIC_COLUMN_MAP` and the canonical field
        definitions), so it is only reused with the data it was built from. It is
        **not** cached while
        ``processed_data`` is absent, so accessing it before
        ``load_data()`` returns an empty frame and a later access after loading
        recomputes rather than returning a stale empty result.
        """
        self._ensure_patient_tables()
        if self._patient_demographics_cache is None:
            return self._build_patient_demographics()
        return self._patient_demographics_cache

    def _reset_patient_tables(self) -> None:
        self._patient_demographics_cache = None
        self._patient_attributes_cache = None

    def _patient_tables_key(self) -> str:
        """Identify the persisted patient tables by their inputs.

        Covers the settings the tables depend on, including value maps and
        vocabularies, so changing them rebuilds the tables. The tables are stored
        inside the snapshot they were built from, so the data itself needs no key.
        Column-map order is kept because earlier mapped columns take precedence.
        """
        payload = {
            "format": PATIENT_TABLES_FORMAT_VERSION,
            "keep_columns": self._get_effective_keep_columns(),
            "column_map": list(self.DEMOGRAPHIC_COLUMN_MAP.items()),
            "value_map": self.DEMOGRAPHIC_VALUE_MAP,
            "canonical_fields": [
                (f.name, f.kind.value, f.temporality.value, f.categories)
                for f in CANONICAL_DEMOGRAPHICS.values()
            ],
        }
        encoded = json.dumps(payload, sort_keys=True).encode()
        return hashlib.md5(encoded).hexdigest()[:12]

    def _ensure_patient_tables(self) -> None:
        """Populate the in-memory patient tables once processed data is available.

        When the processed data came from the cache, the tables are read from and
        written to the cache manager's Parquet store so later loads skip the build.
        """
        if self._patient_demographics_cache is not None:
            return
        if not isinstance(self.processed_data, dict) or not self.processed_data:
            return

        cache_manager: CacheManager | None = getattr(self, "cache_manager", None)
        snapshot = self._cache_snapshot
        if cache_manager is None or snapshot is None:
            tables = (
                self._build_patient_demographics(),
                self._build_patient_attributes(),
            )
        else:
            key = self._patient_tables_key()
            loaded = cache_manager.load_patient_tables(snapshot, key)
            if loaded is None:
                loaded = (
                    self._build_patient_demographics(),
                    self._build_patient_attributes(),
                )
                cache_manager.save_patient_tables(snapshot, key, *loaded)
            elif loaded[1].empty:
                # Parquet does not preserve the empty table's datetime unit; restore its schema.
                loaded = (loaded[0], _empty_attributes_table())
            tables = loaded
        self._patient_demographics_cache, self._patient_attributes_cache = tables

    def _canonical_demographic_sources(
        self, temporality: Temporality
    ) -> dict[str, list[str]]:
        """Canonical field (of ``temporality``) -> ordered candidate raw columns.

        For each canonical field of the requested temporality, mapped raw columns
        (from :attr:`DEMOGRAPHIC_COLUMN_MAP`) take precedence, then the canonical
        name itself as a fallback. Resolving per canonical target (rather than a
        flat raw -> canonical map) means a canonically-named column is still found
        even when another raw column is mapped onto the same field.
        """
        sources: dict[str, list[str]] = {}
        for raw, canonical in self.DEMOGRAPHIC_COLUMN_MAP.items():
            field = CANONICAL_DEMOGRAPHICS.get(canonical)
            if field is not None and field.temporality is temporality:
                sources.setdefault(canonical, []).append(raw)
        for name, field in CANONICAL_DEMOGRAPHICS.items():
            if field.temporality is temporality:
                candidates = sources.setdefault(name, [])
                if name not in candidates:
                    candidates.append(name)
        return sources

    def _build_patient_demographics(self) -> pd.DataFrame:
        if not isinstance(self.processed_data, dict) or not self.processed_data:
            return pd.DataFrame(index=pd.Index([], name="patient_id"))
        sources = self._canonical_demographic_sources(Temporality.STATIC)
        rows: dict[str, dict[str, Any]] = {}
        for patient_id, patient_df in self.processed_data.items():
            record: dict[str, Any] = {}
            if isinstance(patient_df, pd.DataFrame):
                for canonical, raw_candidates in sources.items():
                    for raw_col in raw_candidates:
                        if raw_col not in patient_df.columns:
                            continue
                        values = _normalize_demographic_values(
                            canonical,
                            patient_df[raw_col].to_numpy(),
                            self.DEMOGRAPHIC_VALUE_MAP,
                        )
                        value = _modal_value(values)
                        if value is None:
                            continue
                        record[canonical] = value
                        break  # first present source wins (map before identity)
            rows[str(patient_id)] = record
        pids = pd.Index(list(rows.keys()), name="patient_id")
        frame = pd.DataFrame(list(rows.values()), index=pids)
        # Drop fields no patient actually had; stable column order.
        frame = frame.dropna(axis=1, how="all")
        return frame.reindex(sorted(frame.columns), axis=1)

    @property
    def patient_attributes(self) -> pd.DataFrame:
        """Long interval table of **time-varying** demographic attributes (cached).

        One row per ``(patient_id, field, value)`` validity interval, with columns
        ``patient_id``, ``field`` (canonical name), ``value``, ``valid_from`` and
        ``valid_to`` (``valid_from`` inclusive, ``valid_to`` exclusive; ``NaT``
        means "until the end of record"). Intervals are derived from per-row
        time-varying columns (CGM ``device``, ``insulin_modality``, ``hba1c_pct``,
        ...) by detecting value change-points over each patient's DatetimeIndex, so
        a mid-study device/pump switch becomes two intervals.

        Datasets without time-varying columns return an empty (correctly-typed)
        frame. Resolve the value in effect at an episode's timestamp with
        :func:`src.data.demographic_resolution.resolve_episode_demographics`.
        Like :attr:`patient_demographics`, it is cached once data is loaded.
        """
        self._ensure_patient_tables()
        if self._patient_attributes_cache is None:
            return self._build_patient_attributes()
        return self._patient_attributes_cache

    def _build_patient_attributes(self) -> pd.DataFrame:
        if not isinstance(self.processed_data, dict) or not self.processed_data:
            return _empty_attributes_table()
        sources = self._canonical_demographic_sources(Temporality.TIME_VARYING)
        records: list[dict[str, Any]] = []
        for patient_id, patient_df in self.processed_data.items():
            if not isinstance(patient_df, pd.DataFrame):
                continue
            index = _datetime_index(patient_df)
            if index is None:
                continue
            for canonical, raw_candidates in sources.items():
                for raw_col in raw_candidates:
                    if raw_col not in patient_df.columns:
                        continue
                    values = _normalize_demographic_values(
                        canonical,
                        patient_df[raw_col].to_numpy(),
                        self.DEMOGRAPHIC_VALUE_MAP,
                    )
                    intervals = _value_intervals(values, index)
                    if not intervals:
                        continue  # no usable values: try the next candidate
                    for value, valid_from, valid_to in intervals:
                        records.append(
                            {
                                "patient_id": str(patient_id),
                                "field": canonical,
                                "value": value,
                                "valid_from": valid_from,
                                "valid_to": valid_to,
                            }
                        )
                    break  # first source with values wins (map before identity)
        if not records:
            return _empty_attributes_table()
        frame = pd.DataFrame.from_records(records)
        # An all-NaT valid_to would otherwise infer a tz-naive dtype.
        if bool(frame["valid_to"].isna().to_numpy().all()):
            frame["valid_to"] = pd.Series(
                pd.NaT, index=frame.index, dtype=frame["valid_from"].dtype
            )
        return frame.sort_values(["patient_id", "field", "valid_from"]).reset_index(
            drop=True
        )

    def create_validation_table(self) -> pd.DataFrame:
        """Create a validation table for the dataset.

        This method extracts comprehensive statistics for each patient in the dataset,
        including temporal information, demographics, and physiological measurements.

        Date type detection:
        - Inspects each patient's datetime index to determine if dates are 'artificial' or 'real'
        - If patient's start date matches generic_patient_start_date exactly, marks as 'artificial'
        - If all timestamps fall within the same year as generic_patient_start_date, marks as 'artificial'
        - Otherwise marks as 'real'
        - If datetime cannot be determined, marks as 'unknown'

        Returns:
            pd.DataFrame: A DataFrame containing validation results with columns:
                - patient_id: Patient identifier
                - num_days: Number of unique days in patient data
                - num_data_points: Total number of data points (timestamps) for patient
                - start_date: First timestamp in patient data
                - end_date: Last timestamp in patient data
                - date_type: 'artificial', 'real', or 'unknown' based on datetime inspection
                - age: Patient age (if available)
                - sex: Patient sex (if available)
                - avg_bg_mM: Average blood glucose in mmol/L
                - min_bg_mM: Minimum blood glucose in mmol/L
                - max_bg_mM: Maximum blood glucose in mmol/L
                - avg_carbs_g: Average carbohydrate intake in grams
                - min_carbs_g: Minimum carbohydrate intake in grams
                - max_carbs_g: Maximum carbohydrate intake in grams
                - avg_insulin_units: Average insulin dose in units
                - min_insulin_units: Minimum insulin dose in units
                - max_insulin_units: Maximum insulin dose in units
        """
        if self.processed_data is None:
            raise ValueError("Processed data is not loaded. Call load_data() first.")
        if not isinstance(self.processed_data, dict):
            raise TypeError(
                "Processed data must be a dict-like patient map. Call load_data() first."
            )

        validation_rows = [
            self._extract_patient_stats(patient_id, patient_df)
            for patient_id, patient_df in self.processed_data.items()
            if isinstance(patient_df, pd.DataFrame) and not patient_df.empty
        ]

        return pd.DataFrame(validation_rows)

    # ==================== Protected Abstract Methods ====================
    @abstractmethod
    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        """Process raw data and save/load it into self.processed_data."""
        raise NotImplementedError(
            "'_process_and_cache_data()' must be implemented by subclass"
        )

    # ==================== Protected Methods ====================
    def _is_processed_patient_data(
        self, data: ProcessedPatientDataFrames | None
    ) -> TypeGuard[ProcessedPatientDataFrames]:
        """Check whether data is in the standardized patient->DataFrame shape."""
        return isinstance(data, dict) and all(
            isinstance(patient_data, pd.DataFrame) for patient_data in data.values()
        )

    def _cache_manager_or_raise(self) -> CacheManager:
        cache_manager: CacheManager | None = getattr(self, "cache_manager", None)
        if cache_manager is None:
            raise ValueError(
                "Cache manager is not initialized. Child class must set self.cache_manager."
            )
        return cache_manager

    def _current_snapshot(self) -> ProcessedSnapshot | None:
        """The dataset's current processed snapshot; None without one or without
        a snapshot-aware cache manager."""
        current = getattr(
            getattr(self, "cache_manager", None), "current_snapshot", None
        )
        return current(self.dataset_name) if current is not None else None

    def _current_snapshot_id(self) -> str | None:
        snapshot = self._current_snapshot()
        return snapshot.snapshot_id if snapshot is not None else None

    def _load_cached_processed_data(
        self, snapshot: ProcessedSnapshot | None = None
    ) -> ProcessedPatientDataFrames | None:
        """Load processed patient data from *snapshot* (default: the current one)."""
        cache_manager = self._cache_manager_or_raise()
        # Resolve the snapshot once; the patient tables are tied to it.
        if snapshot is None:
            snapshot = cache_manager.current_snapshot(self.dataset_name)
        if snapshot is None:
            return None
        cached_data = cache_manager.load_processed_data(
            self.dataset_name,
            keep_columns=self._get_effective_keep_columns(),
            snapshot=snapshot,
        )
        if cached_data is None:
            return None
        self._cache_snapshot = snapshot
        return cached_data

    def _get_effective_keep_columns(self) -> list[str] | None:
        keep_columns = getattr(self, "keep_columns", None)
        if keep_columns is None:
            return None

        return list(dict.fromkeys([*REQUIRED_KEEP_COLUMNS, *keep_columns]))

    def _apply_keep_columns_filter(
        self, patient_data: ProcessedPatientDataFrames
    ) -> ProcessedPatientDataFrames:
        """Filter processed patient data to keep_columns.

        Expects each patient DataFrame to already use a DatetimeIndex.
        """
        keep_columns = self._get_effective_keep_columns()
        if keep_columns is None:
            return patient_data

        cols_to_keep = [column for column in keep_columns if column != "datetime"]
        filtered_data: ProcessedPatientDataFrames = {}
        for p_id, p_df in patient_data.items():
            if not isinstance(p_df.index, pd.DatetimeIndex):
                raise ValueError(
                    f"Patient {p_id} processed data must use DatetimeIndex before keep_columns filtering."
                )

            available_cols = [col for col in cols_to_keep if col in p_df.columns]
            missing_cols = [col for col in cols_to_keep if col not in p_df.columns]
            if missing_cols:
                logger.warning(
                    "Patient %s missing requested columns %s; available=%s",
                    p_id,
                    missing_cols,
                    list(p_df.columns),
                )

            filtered_df = p_df[available_cols] if available_cols else p_df
            filtered_data[p_id] = filtered_df

        return filtered_data

    def _validate_data(self, data):
        """Validate the loaded data.

        Args:
            data (pd.DataFrame or pd.Series): Data to validate

        Returns:
            bool:True if data is valid, raises exception otherwise
        """
        if not isinstance(data, (pd.DataFrame, pd.Series)):
            raise TypeError("Data must be a pandas DataFrame or Series")
        if data.empty:
            raise ValueError("Dataset is empty")
        return True

    def _get_patient_datetime_index(
        self, patient_df: pd.DataFrame
    ) -> pd.DatetimeIndex | None:
        """Extract a valid datetime index for a patient DataFrame."""
        if isinstance(patient_df.index, pd.DatetimeIndex):
            datetime_index = patient_df.index
        elif "datetime" in patient_df.columns:
            try:
                datetime_index = pd.DatetimeIndex(
                    pd.to_datetime(patient_df["datetime"], errors="coerce")
                )
            except (TypeError, ValueError, AttributeError):
                return None
        else:
            return None

        datetime_index = datetime_index[~pd.isna(datetime_index)]
        if datetime_index.empty:
            return None
        return datetime_index

    def _determine_date_type(
        self, patient_df: pd.DataFrame, datetime_index: pd.DatetimeIndex | None = None
    ) -> str:
        """
        Determine whether patient datetimes are 'artificial' or 'real' through heuristic analysis.

        This method inspects the datetime index to determine authenticity by:
        1. Checking if the loader has a generic_patient_start_date attribute
        2. Comparing patient's earliest date with the generic start date
        3. Analyzing whether all dates fall within a single year matching the generic year

        Args:
            patient_df: Patient's DataFrame (should have datetime index or datetime column)

        Returns:
            str: One of 'artificial', 'real', or 'unknown'
                - 'artificial': Dates were synthetically generated from time-only data
                - 'real': Dates appear to be actual calendar dates from the dataset
                - 'unknown': Cannot determine (missing or invalid datetime information)

        Rules:
            - If no datetime information available -> 'unknown'
            - If loader has no generic_patient_start_date -> 'real'
            - If patient's start date exactly matches generic_patient_start_date -> 'artificial'
            - If all timestamps fall in same year as generic_patient_start_date -> 'artificial'
            - Otherwise -> 'real'
        """
        idx = (
            datetime_index
            if datetime_index is not None
            else self._get_patient_datetime_index(patient_df)
        )
        if idx is None:
            return "unknown"

        generic_date = getattr(self, "generic_patient_start_date", None)
        if generic_date is None:
            return "real"

        # Normalize for comparison
        try:
            idx_min = idx.min().normalize()
            gen_norm = pd.Timestamp(generic_date).normalize()
        except (TypeError, ValueError, AttributeError):
            return "Coould not complete date normalization for comparison."

        # Exact match to generic start date
        if idx_min == gen_norm:
            return "artificial"

        # If all timestamps fall in the same year and match generic year, consider artificial
        years = pd.Index(idx.year).dropna().unique()
        if len(years) == 1 and int(years[0]) == pd.Timestamp(generic_date).year:
            return "artificial"

        return "real"

    def _extract_patient_stats(self, patient_id: str, patient_df: pd.DataFrame) -> dict:
        """Extract statistics for a single patient.

        Args:
            patient_id: Patient identifier
            patient_df: Patient's DataFrame with datetime index

        Returns:
            dict: Dictionary containing patient statistics
        """
        # Ensure datetime index
        idx = self._get_patient_datetime_index(patient_df)
        if idx is None:
            return {"patient_id": patient_id, "error": "No datetime index available"}

        # Calculate temporal statistics
        num_days = idx.normalize().nunique()
        num_data_points = len(patient_df)
        start_date = idx.min()
        end_date = idx.max()

        # Determine date_type per patient using the already prepared datetime index
        date_type = self._determine_date_type(patient_df, datetime_index=idx)

        # Initialize stats dictionary
        stats = {
            "patient_id": patient_id,
            "num_days": num_days,
            "num_data_points": num_data_points,
            "start_date": start_date,
            "end_date": end_date,
            "date_type": date_type,
        }

        # Extract demographics (if available in DataFrame)
        for demo_col in ["age", "sex"]:
            if demo_col in patient_df.columns:
                # Get the most common value (mode) for this patient
                values = patient_df[demo_col].dropna()
                if not values.empty:
                    mode_values = values.mode()
                    stats[demo_col] = (
                        mode_values.iloc[0] if not mode_values.empty else values.iloc[0]
                    )
                else:
                    stats[demo_col] = None
            else:
                stats[demo_col] = None

        # Extract blood glucose statistics (bg_mM column)
        if "bg_mM" in patient_df.columns:
            bg_data = patient_df["bg_mM"].dropna()
            if not bg_data.empty:
                stats["avg_bg_mM"] = bg_data.mean()
                stats["min_bg_mM"] = bg_data.min()
                stats["max_bg_mM"] = bg_data.max()
            else:
                stats["avg_bg_mM"] = None
                stats["min_bg_mM"] = None
                stats["max_bg_mM"] = None
        else:
            stats["avg_bg_mM"] = None
            stats["min_bg_mM"] = None
            stats["max_bg_mM"] = None

        # Extract carbohydrate statistics (carbohydrate_g column)
        if "carbohydrate_g" in patient_df.columns:
            carbs_data = patient_df["carbohydrate_g"].dropna()
            # Filter out zeros for min calculation to get actual carb intake events
            carbs_nonzero = carbs_data[carbs_data > 0]
            if not carbs_data.empty:
                stats["avg_carbs_g"] = carbs_data.mean()
                stats["min_carbs_g"] = (
                    carbs_nonzero.min() if not carbs_nonzero.empty else 0.0
                )
                stats["max_carbs_g"] = carbs_data.max()
            else:
                stats["avg_carbs_g"] = None
                stats["min_carbs_g"] = None
                stats["max_carbs_g"] = None
        else:
            stats["avg_carbs_g"] = None
            stats["min_carbs_g"] = None
            stats["max_carbs_g"] = None

        # Extract insulin statistics (dose_units column)
        if "dose_units" in patient_df.columns:
            insulin_data = patient_df["dose_units"].dropna()
            # Filter out zeros for min calculation to get actual insulin doses
            insulin_nonzero = insulin_data[insulin_data > 0]
            if not insulin_data.empty:
                stats["avg_insulin_units"] = insulin_data.mean()
                stats["min_insulin_units"] = (
                    insulin_nonzero.min() if not insulin_nonzero.empty else 0.0
                )
                stats["max_insulin_units"] = insulin_data.max()
            else:
                stats["avg_insulin_units"] = None
                stats["min_insulin_units"] = None
                stats["max_insulin_units"] = None
        else:
            stats["avg_insulin_units"] = None
            stats["min_insulin_units"] = None
            stats["max_insulin_units"] = None

        return stats

        # def _validate_brown_dataset(self) -> None:
        #     """Compute and store validation metrics for the dataset."""
        #     if not self.processed_data:
        #         self.data_metrics = {}
        #         return

        #     # Combine all data for statistics
        #     all_data = pd.concat(self.processed_data.values())

        #     self.data_metrics = {
        #         "total_rows": len(all_data),
        #         "unique_patients": len(self.processed_data),
        #         "patients_with_insulin": sum(
        #             1
        #             for df in self.processed_data.values()
        #             if ColumnNames.IOB.value in df.columns
        #             and df[ColumnNames.IOB.value].notna().any()
        #         ),
        #         "patients_cgm_only": sum(
        #             1
        #             for df in self.processed_data.values()
        #             if ColumnNames.IOB.value not in df.columns
        #             or df[ColumnNames.IOB.value].isna().all()
        #         ),
        #     }

        #     # Glucose statistics
        #     if ColumnNames.BG.value in all_data.columns:
        #         bg = all_data[ColumnNames.BG.value].dropna()
        #         self.data_metrics.update(
        #             {
        #                 "glucose_mean_mmol": round(bg.mean(), 2),
        #                 "glucose_std_mmol": round(bg.std(), 2),
        #                 "glucose_min_mmol": round(bg.min(), 2),
        #                 "glucose_max_mmol": round(bg.max(), 2),
        #             }
        #         )

        #     logger.info(f"Dataset validation: {self.data_metrics}")

        # def _validate_tam_dataset(self) -> None:
        #     """Validate the loaded dataset and compute quality metrics.

        #     Combines all patient data and computes validation metrics including
        #     total rows, unique patients, glucose statistics, and time-in-range
        #     percentages. Results are stored in self.data_metrics and logged.

        #     Side Effects:
        #         Sets self.data_metrics with computed validation metrics.
        #     """
        #     if not self.processed_data:
        #         logger.warning("No data to validate")
        #         return

        #     # Combine all patient data for overall metrics
        #     all_data = []
        #     for patient_df in self.processed_data.values():
        #         if isinstance(patient_df, pd.DataFrame):
        #             all_data.append(patient_df)

        #     if all_data:
        #         combined_df = pd.concat(all_data, ignore_index=False)
        #         self.data_metrics = validate_tamborlane_data(combined_df)

        #         logger.info("Dataset validation complete:")
        #         logger.info(f"  Total rows: {self.data_metrics.get('total_rows', 0)}")
        #         logger.info(
        #             f"  Unique patients: {self.data_metrics.get('unique_patients', 0)}"
        #         )
        #         if "glucose_mean" in self.data_metrics:
        #             logger.info(
        #                 f"  Mean glucose: {self.data_metrics['glucose_mean']:.2f} mmol/L"
        #             )
        #             logger.info(
        #                 f"  Std glucose: {self.data_metrics['glucose_std']:.2f} mmol/L"
        #             )
        #         elif "glucose_mean_mg_dl" in self.data_metrics:
        #             logger.info(
        #                 f"  Mean glucose: {self.data_metrics['glucose_mean_mg_dl']:.2f} mg/dL"
        #             )
        #             logger.info(
        #                 f"  Std glucose: {self.data_metrics['glucose_std_mg_dl']:.2f} mg/dL"
        #             )
        #         if "time_in_range" in self.data_metrics:
        #             logger.info(
        #                 f"  Time in range: {self.data_metrics['time_in_range']:.1f}%"
        #             )
        #             logger.info(
        #                 f"  Time below range: {self.data_metrics['time_below_range']:.1f}%"
        #             )
        #             logger.info(
        #                 f"  Time above range: {self.data_metrics['time_above_range']:.1f}%"
        #             )

        # def _validate_lynch_dataset(self) -> None:
        # """
        # Validate that each patient's processed data has required structure.

        # Required columns:
        #     - cgm
        #     - bolus
        #     - carbs
        #     - exercise
        #     - basal
        #     - iob
        #     - cob
        # """
        # required_columns = {"iob", "cob"}
        # if self.processed_data is None:
        #     raise ValueError("processed_data is not loaded.")

        # for patient_id, patient_df in self.processed_data.items():
        #     if not isinstance(patient_df, pd.DataFrame):
        #         raise TypeError(
        #             f"Patient {patient_id} processed data must be a DataFrame, got {type(patient_df)}"
        #         )

        #     missing_columns = required_columns - set(patient_df.columns)
        #     if missing_columns:
        #         raise ValueError(
        #             f"Patient {patient_id} is missing required columns: {sorted(missing_columns)}"
        #         )
