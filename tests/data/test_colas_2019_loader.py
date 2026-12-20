# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Colás 2019 loader, using small synthetic files shaped like the source."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.colas_2019 import colas_2019 as colas_module
from src.data.diabetes_datasets.colas_2019.colas_2019 import Colas2019DataLoader
from src.data.diabetes_datasets.colas_2019.data_cleaner import (
    ANCHOR_DATE,
    clean_participant_data,
    load_clinical_data,
    load_raw_cgm,
)


def _write_case(
    folder: Path, case: int, start: str, values: list[float | None]
) -> None:
    """One case file; the real names have two spaces before the number."""
    times = pd.date_range(f"2000-01-01 {start}", periods=len(values), freq="5min")
    lines = ['"","hora","glucemia"']
    for i, (time, value) in enumerate(zip(times, values), start=1):
        lines.append(f'"{i}","{time:%H:%M:%S}",{"" if value is None else value}')
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"case  {case}.csv").write_text("\n".join(lines) + "\n")


def _write_clinical(folder: Path, rows: list[str]) -> None:
    header = '"gender" "age" "BMI" "glycaemia" "HbA1c" "follow.up" "T2DM"'
    lines = [f'"{i}" {row}' for i, row in enumerate(rows, start=1)]
    (folder / "clinical_data.txt").write_text("\n".join([header, *lines]) + "\n")


def test_load_raw_cgm_reads_every_case(tmp_path: Path):
    _write_case(tmp_path, 1, "00:00:14", [86, 81])
    _write_case(tmp_path, 10, "00:00:14", [90])

    raw = load_raw_cgm(tmp_path)

    assert {pid: len(df) for pid, df in raw.items()} == {"col_1": 2, "col_10": 1}


def test_missing_case_files_raise(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="case"):
        load_raw_cgm(tmp_path)


def test_day_rolls_over_when_the_clock_goes_back(tmp_path: Path):
    _write_case(tmp_path, 1, "23:50:14", [86, 81, 78, 80])

    out = clean_participant_data(load_raw_cgm(tmp_path)["col_1"], "col_1")

    assert out.index.name == "datetime"
    assert list(out.index - ANCHOR_DATE) == [
        pd.Timedelta("0 days 23:50:14"),
        pd.Timedelta("0 days 23:55:14"),
        pd.Timedelta("1 days 00:00:14"),
        pd.Timedelta("1 days 00:05:14"),
    ]


def test_glucose_is_converted_and_blank_cells_stay_missing(tmp_path: Path):
    _write_case(tmp_path, 1, "00:00:14", [86, None, 78])

    out = clean_participant_data(load_raw_cgm(tmp_path)["col_1"], "col_1")

    assert out["bg_mM"].iloc[0] == pytest.approx(86 / 18.01559)
    assert out["bg_mM"].isna().tolist() == [False, True, False]


def test_load_clinical_data(tmp_path: Path):
    _write_clinical(tmp_path, ["1 77 25.4 106 6.3 413 FALSE", "0 42 30 92 NA NA TRUE"])

    clinical = load_clinical_data(tmp_path / "clinical_data.txt")

    assert clinical["col_1"] == {
        "age_years": 77.0,
        "sex": "F",
        "bmi": 25.4,
        "hba1c_pct": 6.3,
        "diabetes_type": "no_diagnosis",
        "follow_up_days": 413.0,
        "t2d_at_follow_up": False,
    }
    second = clinical["col_2"]
    assert second["sex"] == "M"
    assert pd.isna(second["hba1c_pct"]) and pd.isna(second["follow_up_days"])
    # A later T2D diagnosis is an outcome, not the status during the recording
    assert second["t2d_at_follow_up"] is True
    assert second["diabetes_type"] == "no_diagnosis"


def test_clinical_rows_match_cases_by_position_not_label(tmp_path: Path):
    """The source's row labels skip 79, so every later label is one too high."""
    _write_clinical(tmp_path, ["1 77 25.4 106 6.3 413 FALSE"])
    path = tmp_path / "clinical_data.txt"
    path.write_text(path.read_text() + '"3" 0 42 30 92 5.8 100 FALSE\n')

    clinical = load_clinical_data(path)

    assert list(clinical) == ["col_1", "col_2"]
    assert clinical["col_2"]["age_years"] == 42.0


def test_clinical_rows_and_cases_must_match_one_to_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    folder = cm.get_absolute_path_by_type("colas_2019", "raw") / "S1"
    _write_case(folder, 1, "00:00:14", [90] * 12)
    _write_case(folder, 2, "00:00:14", [90] * 12)
    _write_clinical(folder, ["1 77 25.4 106 6.3 413 FALSE"])
    monkeypatch.setattr(colas_module, "get_cache_manager", lambda: cm)

    with pytest.raises(ValueError, match="2 case files but 1 clinical rows"):
        Colas2019DataLoader(use_cached=False)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    folder = cm.get_absolute_path_by_type("colas_2019", "raw") / "S1"
    for case in (1, 2):
        _write_case(folder, case, "22:00:14", [90 + i for i in range(48)])
    _write_clinical(folder, ["1 77 25.4 106 6.3 413 FALSE", "0 42 30 92 5.8 NA TRUE"])
    monkeypatch.setattr(colas_module, "get_cache_manager", lambda: cm)

    loader = Colas2019DataLoader(use_cached=False)
    cached = Colas2019DataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"col_1", "col_2"}
        df = source.processed_data["col_2"]
        assert pd.infer_freq(pd.DatetimeIndex(df.index)) == "5min"
        assert df["bg_mM"].notna().sum() == 48
        assert df["t2d_at_follow_up"].all()
        assert df["cob"].isna().all() and df["iob"].isna().all()
        demographics = source.patient_demographics
        assert demographics["sex"].to_dict() == {"col_1": "F", "col_2": "M"}
        assert (demographics["diabetes_type"] == "no_diagnosis").all()
