# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Hall 2018 loader, using small synthetic Hall-shaped files."""

import gzip
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.hall_2018 import hall_2018 as hall_module
from src.data.diabetes_datasets.hall_2018.data_cleaner import (
    CGM_FILENAME,
    CLINICAL_FILENAME,
    clean_participant_data,
    load_demographics,
    load_raw_cgm,
    patient_id_from_subject,
    process_participant,
)
from src.data.diabetes_datasets.hall_2018.hall_2018 import Hall2018DataLoader

START = pd.Timestamp("2015-02-03 03:42:12")


def _cgm_rows(subject: str, values: list[object], start: pd.Timestamp = START):
    """Rows every 5 minutes; InternalTime is off by a year, as in the source."""
    times = pd.date_range(start, periods=len(values), freq="5min")
    return [
        (str(t), value, subject, str(t + pd.Timedelta(days=365)))
        for t, value in zip(times, values)
    ]


def _write_cgm(folder: Path, rows: list[tuple]) -> None:
    columns = ["DisplayTime", "GlucoseValue", "subjectId", "InternalTime"]
    text = pd.DataFrame(rows, columns=columns).to_csv(sep="\t", index=False)
    (folder / CGM_FILENAME).write_bytes(gzip.compress(text.encode()))


def _write_clinical(folder: Path, rows: list[tuple]) -> None:
    columns = ["userID", "Age", "BMI", "A1C", "FBG", "diagnosis", "Height"]
    with sqlite3.connect(folder / CLINICAL_FILENAME) as connection:
        pd.DataFrame(rows, columns=columns).to_sql("clinical", connection, index=False)


def test_patient_ids_keep_every_digit_group():
    """The last group alone is not unique: both studies have a participant 001."""
    assert patient_id_from_subject("1636-69-001") == "hal_163669001"
    assert patient_id_from_subject("2133-001") == "hal_2133001"


def test_load_raw_cgm_splits_participants(tmp_path: Path):
    rows = _cgm_rows("1636-69-001", [93, 94]) + _cgm_rows("2133-001", [120])
    _write_cgm(tmp_path, rows)

    raw = load_raw_cgm(tmp_path / CGM_FILENAME)

    assert {pid: len(df) for pid, df in raw.items()} == {
        "hal_163669001": 2,
        "hal_2133001": 1,
    }


def test_clean_uses_display_time_and_mmol(tmp_path: Path):
    _write_cgm(tmp_path, _cgm_rows("2133-001", [100, 180]))
    raw = load_raw_cgm(tmp_path / CGM_FILENAME)["hal_2133001"]

    out = clean_participant_data(raw, "hal_2133001")

    assert out.index.name == "datetime"
    assert list(out.index) == [START, START + pd.Timedelta(minutes=5)]
    assert out["bg_mM"].tolist() == pytest.approx([100 / 18.01559, 180 / 18.01559])
    assert (out["patient_id"] == "hal_2133001").all()


def test_low_readings_become_missing(tmp_path: Path):
    _write_cgm(tmp_path, _cgm_rows("2133-001", [45, "Low", 50]))
    raw = load_raw_cgm(tmp_path / CGM_FILENAME)["hal_2133001"]

    out = clean_participant_data(raw, "hal_2133001")

    assert out["bg_mM"].isna().tolist() == [False, True, False]


def test_unexpected_text_is_rejected(tmp_path: Path):
    """Only the documented 'Low' is treated as missing."""
    _write_cgm(tmp_path, _cgm_rows("2133-001", [45, "High", 50]))
    raw = load_raw_cgm(tmp_path / CGM_FILENAME)["hal_2133001"]

    with pytest.raises(ValueError, match="High"):
        clean_participant_data(raw, "hal_2133001")


def test_load_demographics(tmp_path: Path):
    _write_clinical(
        tmp_path,
        [
            ("1636-69-001", 59.0, 21.7, 6.7, 107, "diabetic", 176.3),
            ("2133-001", 30.0, 24.0, None, 90, "non-diabetic", None),
        ],
    )

    demographics = load_demographics(tmp_path / CLINICAL_FILENAME)

    assert demographics["hal_163669001"] == {
        "age_years": 59.0,
        "bmi": 21.7,
        "hba1c_pct": 6.7,
        "diabetes_type": "diabetic",
    }
    assert pd.isna(demographics["hal_2133001"]["hba1c_pct"])


def test_readings_on_the_same_mark_are_averaged(tmp_path: Path):
    """The receiver's clock drifts, so two readings can round to one mark."""
    rows = [
        (f"2015-02-03 {time}", value, "2133-001", f"2016-02-03 {time}")
        for time, value in [("10:00:00", 90), ("10:03:00", 100), ("10:07:00", 110)]
    ]
    _write_cgm(tmp_path, rows)
    raw = load_raw_cgm(tmp_path / CGM_FILENAME)["hal_2133001"]

    out = process_participant(raw, "hal_2133001", {})

    assert out["bg_mM"].to_dict() == {
        pd.Timestamp("2015-02-03 10:00"): pytest.approx(90 / 18.01559),
        pd.Timestamp("2015-02-03 10:05"): pytest.approx(105 / 18.01559),
    }


def test_a_failing_participant_stops_the_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The source files are fixed, so a failure must not shrink the cohort."""
    cm = CacheManager(cache_root=str(tmp_path))
    raw = cm.get_absolute_path_by_type("hall_2018", "raw")
    raw.mkdir(parents=True)
    _write_cgm(
        raw, _cgm_rows("2133-001", [90] * 24) + _cgm_rows("2133-002", ["High"] * 24)
    )
    _write_clinical(
        raw,
        [
            ("2133-001", 30.0, 24.0, 5.1, 90, "non-diabetic", 170.0),
            ("2133-002", 45.0, 28.0, 5.9, 99, "pre-diabetic", 165.0),
        ],
    )
    monkeypatch.setattr(hall_module, "get_cache_manager", lambda: cm)

    with pytest.raises(ValueError, match="High"):
        Hall2018DataLoader(use_cached=False)
    assert cm.load_full_processed_data("hall_2018") is None


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    raw = cm.get_absolute_path_by_type("hall_2018", "raw")
    raw.mkdir(parents=True)
    second_wear = START + pd.Timedelta(days=2)
    _write_cgm(
        raw,
        _cgm_rows("1636-69-001", [100 + i for i in range(24)])
        + _cgm_rows("1636-69-001", [150] * 12, start=second_wear)
        + _cgm_rows("2133-001", [90] * 24)
        + _cgm_rows("2133-002", [110] * 24),
    )
    _write_clinical(
        raw,
        [
            ("1636-69-001", 59.0, 21.7, 6.7, 107, "diabetic", 176.3),
            ("2133-001", 30.0, 24.0, 5.1, 90, "non-diabetic", 170.0),
            ("2133-002", 45.0, 28.0, 5.9, 99, "pre-diabetic", 165.0),
        ],
    )
    monkeypatch.setattr(hall_module, "get_cache_manager", lambda: cm)

    loader = Hall2018DataLoader(use_cached=False)
    cached = Hall2018DataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {
            "hal_163669001",
            "hal_2133001",
            "hal_2133002",
        }
        df = source.processed_data["hal_163669001"]
        assert pd.infer_freq(pd.DatetimeIndex(df.index)) == "5min"
        assert df["bg_mM"].notna().sum() == 36  # the gap stays empty
        assert (df["age_years"] == 59.0).all()
        assert df["cob"].isna().all() and df["iob"].isna().all()
        assert source.patient_demographics["diabetes_type"].to_dict() == {
            "hal_163669001": "t2d",
            "hal_2133001": "normoglycemic",
            "hal_2133002": "prediabetes",
        }
