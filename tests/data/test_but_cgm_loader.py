# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the BUT CGM loader, using small synthetic files shaped like the source."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.dataset_configs import get_dataset_config
from src.data.diabetes_datasets.but_cgm import but_cgm as but_cgm_module
from src.data.diabetes_datasets.but_cgm.but_cgm import ButCgmDataLoader
from src.data.diabetes_datasets.but_cgm.data_cleaner import (
    clean_participant_data,
    load_demographics,
    load_raw_cgm,
    patient_id_from_record,
    process_participant,
)

START = pd.Timestamp("2191-04-20 13:39:17")


def _write_record(
    raw: Path, record: str, values: list[float], start: pd.Timestamp = START
) -> None:
    times = pd.date_range(start, periods=len(values), freq="5min")
    lines = [f"{time};{value}" for time, value in zip(times, values)]
    (raw / record).mkdir(parents=True)
    (raw / record / f"{record}_CGM.csv").write_text(
        "\n".join(["Timestamp;Glycemia", *lines]) + "\n", encoding="utf-8-sig"
    )


def _write_info(raw: Path, rows: list[tuple[str, int, str, float]]) -> None:
    lines = [f"{record};{age};{sex};80;1.8;{bmi}" for record, age, sex, bmi in rows]
    (raw / "subject-info.csv").write_text(
        "\n".join(["ID;age;sex;weight;height;BMI", *lines]) + "\n",
        encoding="utf-8-sig",
    )


def test_patient_id_is_the_participant_not_the_record():
    """Sessions of one person must share an ID, or they leak across splits."""
    assert patient_id_from_record("154001") == "but_154"
    assert patient_id_from_record("154004") == "but_154"


def test_sessions_of_one_participant_are_combined(tmp_path: Path):
    later = START + pd.Timedelta(days=40)
    _write_record(tmp_path, "154002", [6.0, 6.1], start=later)
    _write_record(tmp_path, "154001", [5.0, 5.1])
    _write_record(tmp_path, "101001", [4.0, 4.1])

    raw = load_raw_cgm(tmp_path)

    assert sorted(raw) == ["but_101", "but_154"]
    assert raw["but_154"]["Glycemia"].tolist() == [5.0, 5.1, 6.0, 6.1]


def test_glucose_is_already_in_mmol(tmp_path: Path):
    _write_record(tmp_path, "101001", [3.7, 3.8])

    out = clean_participant_data(load_raw_cgm(tmp_path)["but_101"], "but_101")

    assert out.index.name == "datetime"
    assert out.index[0] == START
    assert out["bg_mM"].tolist() == [3.7, 3.8]
    assert (out["patient_id"] == "but_101").all()


def test_readings_are_put_on_a_five_minute_grid():
    """Readings on the same mark are averaged, and a mark without one stays empty."""
    raw = pd.DataFrame(
        {
            "Timestamp": [
                "2191-04-20 13:00:17",
                "2191-04-20 13:03:00",
                "2191-04-20 13:06:50",
                "2191-04-20 13:15:10",
            ],
            "Glycemia": [5.0, 6.0, 7.0, 8.0],
        }
    )

    out = process_participant(raw, "but_101", {})

    assert out.index.tolist() == list(
        pd.date_range("2191-04-20 13:00", periods=4, freq="5min")
    )
    assert out["bg_mM"].tolist() == pytest.approx(
        [5.0, 6.5, float("nan"), 8.0], nan_ok=True
    )


def test_missing_raw_files_raise(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="_CGM.csv"):
        load_raw_cgm(tmp_path)


def test_load_demographics(tmp_path: Path):
    _write_info(
        tmp_path,
        [("101001", 33, "M", 20.83), ("154001", 24, "F", 21), ("154002", 24, "F", 21)],
    )

    assert load_demographics(tmp_path / "subject-info.csv") == {
        "but_101": {
            "age_years": 33.0,
            "sex": "M",
            "bmi": 20.83,
            "diabetes_type": "no_diagnosis",
        },
        "but_154": {
            "age_years": 24.0,
            "sex": "F",
            "bmi": 21.0,
            "diabetes_type": "no_diagnosis",
        },
    }


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    raw = cm.get_absolute_path_by_type("but_cgm", "raw")
    for file in get_dataset_config("but_cgm").downloads:
        if file.path.endswith("_CGM.csv"):
            record = file.path.split("/")[0]
            start = START + pd.Timedelta(days=2 * int(record[3:]))
            _write_record(raw, record, [5.0 + i / 10 for i in range(24)], start=start)
    records = sorted(p.name for p in raw.iterdir())
    _write_info(raw, [(record, 30, "M", 22.5) for record in records])
    monkeypatch.setattr(but_cgm_module, "get_cache_manager", lambda: cm)

    loader = ButCgmDataLoader(use_cached=False)
    cached = ButCgmDataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert len(source.processed_data) == 58
        df = source.processed_data["but_154"]
        assert pd.infer_freq(pd.DatetimeIndex(df.index)) == "5min"
        assert df["bg_mM"].notna().sum() == 4 * 24  # gaps between sessions stay empty
        assert df["bg_mM"].iloc[0] == 5.0
        assert (df["bmi"] == 22.5).all()
        assert df["cob"].isna().all() and df["iob"].isna().all()
        demographics = source.patient_demographics
        assert (demographics["diabetes_type"] == "no_diagnosis").all()


def test_only_glucose_and_participant_files_are_downloaded():
    """The full project is about 60 GB, mostly ECG and accelerometer signals."""
    paths = [file.path for file in get_dataset_config("but_cgm").downloads]
    assert "subject-info.csv" in paths
    assert len([p for p in paths if p.endswith("_CGM.csv")]) == 63
    assert len(paths) == 64
