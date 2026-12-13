"""Benchmark DatasetBase loader cost against patient count (issue #193).

Generates synthetic processed patient data, then times:
  - processed CSV load (``load_data`` on a cache hit),
  - first demographics/attributes access (build + Parquet persist),
  - warm access (Parquet read, second loader),
  - the in-memory build the loader used to run eagerly (baseline),
  - ``dataset_info`` on the warm loader.

Usage:
    python scripts/data_processing/bench_loader_scaling.py --patients 10000 100000
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.dataset_base import DatasetBase

ROWS_PER_PATIENT = 288  # one day at 5-minute resolution
DEMOGRAPHIC_MAP = {"sex": "sex", "age_at_diagnosis": "age_at_diagnosis"}
DATASET_NAME = "bench_synthetic"


class _BenchCacheManager(CacheManager):
    """Redirects every cache path into a temp root; skips dataset registration."""

    def __init__(self, root: Path) -> None:
        super().__init__(cache_root=str(root))
        self._root = root

    def get_absolute_path_by_type(self, dataset_name, data_type):  # type: ignore[override]
        path = self._root / dataset_name / data_type
        path.mkdir(parents=True, exist_ok=True)
        return path


class _SyntheticLoader(DatasetBase):
    DEMOGRAPHIC_COLUMN_MAP = DEMOGRAPHIC_MAP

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
    index = pd.date_range("2024-01-01", periods=ROWS_PER_PATIENT, freq="5min", name="datetime")
    out: dict[str, pd.DataFrame] = {}
    for i in range(n_patients):
        df = pd.DataFrame(
            {
                "bg_mM": rng.normal(7.0, 2.0, ROWS_PER_PATIENT).clip(2, 25),
                "sex": rng.choice(["F", "M"]),
                "age_at_diagnosis": float(rng.integers(1, 60)),
            },
            index=index,
        )
        out[f"p{i:06d}"] = df
    return out


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def _new_loader(cache_manager: _BenchCacheManager) -> _SyntheticLoader:
    loader = _SyntheticLoader()
    loader.cache_manager = cache_manager
    loader.use_cached = True
    return loader


def run(n_patients: int, root: Path) -> dict[str, float | int]:
    cache_manager = _BenchCacheManager(root)
    processed = _make_processed(n_patients)

    _, t_save = _timed(lambda: cache_manager.save_full_processed_data(DATASET_NAME, processed))
    del processed

    cold, t_csv_cold = _timed(lambda: _cold_load(cache_manager))
    loader_cold = cold

    _, t_first_access = _timed(
        lambda: (loader_cold.patient_demographics, loader_cold.patient_attributes)
    )

    _, t_build_baseline = _timed(
        lambda: (loader_cold._build_patient_demographics(), loader_cold._build_patient_attributes())
    )

    warm = _new_loader(cache_manager)
    _, t_csv_warm = _timed(warm.load_data)
    _, t_warm_access = _timed(lambda: (warm.patient_demographics, warm.patient_attributes))

    _, t_dataset_info = _timed(lambda: warm.dataset_info)

    return {
        "patients": n_patients,
        "save_processed_csv_s": t_save,
        "load_csv_cold_s": t_csv_cold,
        "first_access_build_and_persist_s": t_first_access,
        "build_in_memory_baseline_s": t_build_baseline,
        "load_csv_warm_s": t_csv_warm,
        "warm_access_parquet_s": t_warm_access,
        "dataset_info_warm_s": t_dataset_info,
    }


def _cold_load(cache_manager: _BenchCacheManager) -> _SyntheticLoader:
    loader = _new_loader(cache_manager)
    loader.load_data()
    return loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patients", type=int, nargs="+", default=[10_000, 100_000])
    parser.add_argument("--json", type=Path, help="Optional path to write results as JSON.")
    args = parser.parse_args()

    results = []
    for n in args.patients:
        tmp = Path(tempfile.mkdtemp(prefix=f"bench_{n}_"))
        try:
            result = run(n, tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()}))
        results.append(result)

    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
