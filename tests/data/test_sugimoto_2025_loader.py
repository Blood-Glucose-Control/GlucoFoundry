# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Sugimoto 2025 loader, using a small synthetic wide CSV."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.sugimoto_2025 import sugimoto_2025 as sugimoto_module
from src.data.diabetes_datasets.sugimoto_2025.data_cleaner import (
    ANCHOR_TIME,
    CGM_FILENAME,
    load_raw_cgm,
    process_participant,
)
from src.data.diabetes_datasets.sugimoto_2025.sugimoto_2025 import (
    Sugimoto2025DataLoader,
)


def _write_wide_csv(folder: Path, rows: dict[int, list[float]]) -> None:
    """One row per participant and one column per minute offset (0, 5, 10, ...)."""
    folder.mkdir(parents=True, exist_ok=True)
    offsets = [str(5 * i) for i in range(len(next(iter(rows.values()))))]
    lines = [",".join(["ID", *offsets])]
    lines += [",".join(map(str, [pid, *values])) for pid, values in rows.items()]
    (folder / CGM_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_wide_rows_become_one_series_per_participant(tmp_path: Path):
    _write_wide_csv(tmp_path, {1: [130, 127, 125], 13: [100, 101, 102]})

    raw = load_raw_cgm(tmp_path / CGM_FILENAME)

    assert sorted(raw) == ["sug_1", "sug_13"]
    assert raw["sug_13"].to_dict() == {0: 100, 5: 101, 10: 102}


def test_process_participant(tmp_path: Path):
    _write_wide_csv(tmp_path, {1: [130 + i for i in range(24)]})

    out = process_participant(load_raw_cgm(tmp_path / CGM_FILENAME)["sug_1"], "sug_1")

    assert out.index.name == "datetime"
    assert out.index[0] == ANCHOR_TIME
    assert pd.infer_freq(pd.DatetimeIndex(out.index)) == "5min"
    assert out["bg_mM"].iloc[0] == pytest.approx(130 / 18.01559)
    assert (out["diabetes_type"] == "no_diagnosis").all()


def test_time_of_day_features_are_missing(tmp_path: Path):
    """The source has no clock times, so the made-up start must not look real."""
    _write_wide_csv(tmp_path, {1: [130] * 24})

    out = process_participant(load_raw_cgm(tmp_path / CGM_FILENAME)["sug_1"], "sug_1")

    assert out[["hour_sin", "hour_cos"]].isna().all().all()


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    raw = cm.get_absolute_path_by_type("sugimoto_2025", "raw")
    _write_wide_csv(raw, {1: [130] * 24, 2: [99] * 24})
    monkeypatch.setattr(sugimoto_module, "get_cache_manager", lambda: cm)

    loader = Sugimoto2025DataLoader(use_cached=False)
    cached = Sugimoto2025DataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"sug_1", "sug_2"}
        df = source.processed_data["sug_2"]
        assert df["bg_mM"].notna().sum() == 24
        assert df["cob"].isna().all() and df["iob"].isna().all()
        assert source.patient_demographics["diabetes_type"].to_dict() == {
            "sug_1": "no_diagnosis",
            "sug_2": "no_diagnosis",
        }
