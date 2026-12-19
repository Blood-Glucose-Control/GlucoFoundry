# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the dataset loading path against patient count.

Writes a synthetic processed cache (one day of 5-minute CGM per patient, static
``sex``/``age_at_diagnosis`` and a time-varying ``device`` that switches mid-day
for a third of patients), then times each stage of a cached load:

  - processed-cache save and load (``load_data`` on a cache hit), for each
    processed layout requested (batched Parquet by default; ``patient_csv`` is
    the one-file-per-patient format it replaced),
  - first demographics/attributes access (build + Parquet persist),
  - the in-memory table build (what every load used to pay),
  - demographics/attributes access on a later load (Parquet read),
  - ``dataset_info``,
  - the hybrid holdout split and validation used by
    ``DatasetRegistry.load_dataset_with_split``.

Each result also records the layout, the number of files in the snapshot and
their total size.

Usage:
    python scripts/data_processing/bench_loader_scaling.py --patients 10000 100000
    python scripts/data_processing/bench_loader_scaling.py --patients 100000 \
        --layouts patient_parquet patient_csv --root /path/with/space
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.data.cache_manager import (
    PATIENT_LAYOUTS,
    PATIENT_PARQUET_LAYOUT,
    CacheManager,
)
from src.data.diabetes_datasets.dataset_base import DatasetBase
from src.data.versioning.holdout_config import (
    HoldoutConfig,
    HoldoutType,
    PatientHoldoutConfig,
    TemporalHoldoutConfig,
)
from src.data.versioning.holdout_manager import HoldoutManager

ROWS_PER_PATIENT = 288
DATASET_NAME = "bench_synthetic"


class _BenchCacheManager(CacheManager):
    """Resolves cache paths under a temp root, so the dataset needs no registration."""

    def get_absolute_path_by_type(self, dataset_name, data_type):  # type: ignore[override]
        return self.cache_root / dataset_name / data_type


class _SyntheticLoader(DatasetBase):
    def __init__(self, cache_manager: CacheManager) -> None:
        super().__init__()
        self.cache_manager = cache_manager
        self.use_cached = True

    @property
    def dataset_name(self) -> str:
        return DATASET_NAME

    @property
    def description(self) -> str:
        return "synthetic benchmark dataset"

    def load_raw(self):
        return None

    def _process_and_cache_data(self):
        raise AssertionError("benchmark loaders must hit the processed cache")


def _make_processed(n_patients: int, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    index = pd.date_range(
        "2024-01-01", periods=ROWS_PER_PATIENT, freq="5min", name="datetime"
    )
    half = ROWS_PER_PATIENT // 2
    out: dict[str, pd.DataFrame] = {}
    for i in range(n_patients):
        patient_id = f"p{i:06d}"
        device = np.full(ROWS_PER_PATIENT, "dexcom_g6", dtype=object)
        if i % 3 == 0:
            device[half:] = "libre_2"
        out[patient_id] = pd.DataFrame(
            {
                "patient_id": patient_id,
                "bg_mM": rng.normal(7.0, 2.0, ROWS_PER_PATIENT).clip(2, 25),
                "sex": rng.choice(["F", "M"]),
                "age_at_diagnosis": float(rng.integers(1, 60)),
                "device": device,
            },
            index=index,
        )
    return out


def _hybrid_split(processed: dict[str, pd.DataFrame]) -> None:
    config = HoldoutConfig(
        dataset_name=DATASET_NAME,
        holdout_type=HoldoutType.HYBRID,
        temporal_config=TemporalHoldoutConfig(
            holdout_percentage=0.1, min_train_samples=144, min_holdout_samples=12
        ),
        patient_config=PatientHoldoutConfig(holdout_percentage=0.1),
    )
    manager = HoldoutManager(config)
    train, holdout = manager.split_data(
        processed, patient_col="patient_id", time_col="datetime"
    )
    if not all(manager.validate_split(train, holdout, "patient_id").values()):
        raise RuntimeError("synthetic holdout split failed validation")


def _timed(fn: Callable[[], Any]) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def _write_cache(
    cache_manager: CacheManager, n_patients: int, layout: str
) -> dict[str, Any]:
    processed = _make_processed(n_patients)
    seconds = _timed(
        lambda: cache_manager.save_full_processed_data(
            DATASET_NAME, processed, layout=layout
        )
    )
    snapshot = cache_manager.current_snapshot(DATASET_NAME)
    assert snapshot is not None
    files = [path for path in snapshot.path.rglob("*") if path.is_file()]
    return {
        "save_processed_s": seconds,
        "snapshot_files": len(files),
        "snapshot_bytes": sum(path.stat().st_size for path in files),
    }


def _first_load(cache_manager: CacheManager) -> dict[str, float]:
    loader = _SyntheticLoader(cache_manager)
    return {
        "load_processed_s": _timed(loader.load_data),
        "tables_first_access_build_and_persist_s": _timed(
            lambda: (loader.patient_demographics, loader.patient_attributes)
        ),
        "tables_in_memory_build_s": _timed(
            lambda: (
                loader._build_patient_demographics(),
                loader._build_patient_attributes(),
            )
        ),
    }


def _later_load(cache_manager: CacheManager) -> dict[str, float]:
    loader = _SyntheticLoader(cache_manager)
    loader.load_data()
    processed = loader.processed_data
    assert processed is not None
    return {
        "tables_later_access_parquet_s": _timed(
            lambda: (loader.patient_demographics, loader.patient_attributes)
        ),
        "dataset_info_s": _timed(lambda: loader.dataset_info),
        "hybrid_split_and_validate_s": _timed(lambda: _hybrid_split(processed)),
    }


def run(n_patients: int, root: Path, layout: str) -> dict[str, Any]:
    # Each stage runs in its own function so the previous stage's data is freed.
    cache_manager = _BenchCacheManager(cache_root=str(root))
    return {
        "patients": n_patients,
        "layout": layout,
        **_write_cache(cache_manager, n_patients, layout),
        **_first_load(cache_manager),
        **_later_load(cache_manager),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--patients", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument(
        "--layouts",
        nargs="+",
        choices=PATIENT_LAYOUTS,
        default=[PATIENT_PARQUET_LAYOUT],
        help="Processed-cache layouts to benchmark.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        help="Directory for the temporary caches (default: the system temp dir; "
        "100k patients in the CSV layout take about 2 GB).",
    )
    parser.add_argument("--json", type=Path, help="Optional path for JSON results.")
    args = parser.parse_args()

    results = []
    for n in args.patients:
        for layout in args.layouts:
            root = Path(tempfile.mkdtemp(prefix=f"bench_loader_{n}_", dir=args.root))
            try:
                result = run(n, root, layout)
            finally:
                shutil.rmtree(root, ignore_errors=True)
            print(
                json.dumps(
                    {
                        k: round(v, 3) if isinstance(v, float) else v
                        for k, v in result.items()
                    }
                ),
                flush=True,
            )
            results.append(result)

    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
