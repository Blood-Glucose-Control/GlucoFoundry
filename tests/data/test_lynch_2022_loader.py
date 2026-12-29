"""Tests for the Lynch 2022 loader, using small synthetic IOBP2-shaped files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.lynch_2022 import data_cleaner as cleaner_module
from src.data.diabetes_datasets.lynch_2022 import lynch_2022 as lynch_module
from src.data.diabetes_datasets.lynch_2022.data_cleaner import (
    clean_dataset_data,
    load_raw_dataset_data,
    parse_device_datetime,
    process_single_patient_data,
)
from src.data.diabetes_datasets.lynch_2022.lynch_2022 import Lynch2022DataLoader

START = pd.Timestamp("2020-01-01 06:00:00")
MEAL_TIME = START + pd.Timedelta(minutes=60)
STEP = pd.Timedelta(minutes=5)


def _device_dttm(ts: pd.Timestamp) -> str:
    """Format a timestamp the way IOBP2DeviceiLet.txt does: 8/14/2020 6:01:23 AM."""
    hour = ts.hour % 12 or 12
    return f"{ts.month}/{ts.day}/{ts.year} {hour}:{ts:%M:%S %p}"


def _ilet_frame(pid: int, bg_offset: float = 0.0) -> pd.DataFrame:
    """Three hours of iLet rows, with one meal and one CGM-gap insulin row."""
    ts = pd.date_range(START, periods=37, freq="5min")
    frame = pd.DataFrame(
        {
            "PtID": pid,
            "DeviceDtTm": [_device_dttm(t) for t in ts],
            "CGMVal": 100.0 + bg_offset + np.arange(len(ts)),
            "MealSize": "",
            "BasalDelivPrev": 0.07,
            "BolusDelivPrev": 0.0,
            "MealBolusDelivPrev": 0.0,
        }
    )
    meal_row = int((MEAL_TIME - START) / pd.Timedelta(minutes=1)) // 5
    frame.loc[meal_row, "MealSize"] = "Usual"
    frame.loc[meal_row, "MealBolusDelivPrev"] = 3.0
    # Sensor-low and sensor-high sentinel readings, clamped by the loader.
    frame.loc[len(frame) - 2, "CGMVal"] = 35.0
    frame.loc[len(frame) - 1, "CGMVal"] = 450.0
    # Insulin delivered while the CGM was not recording still counts.
    gap_row = pd.DataFrame(
        [
            {
                "PtID": pid,
                "DeviceDtTm": _device_dttm(START + pd.Timedelta(minutes=92)),
                "CGMVal": np.nan,
                "MealSize": "",
                "BasalDelivPrev": 0.0,
                "BolusDelivPrev": 1.0,
                "MealBolusDelivPrev": 0.0,
            }
        ]
    )
    return pd.concat([frame, gap_row], ignore_index=True)


def _write_raw_files(data_tables: Path) -> None:
    """Write the three pipe-separated raw tables the loader reads."""
    data_tables.mkdir(parents=True)
    ilet = pd.concat([_ilet_frame(270), _ilet_frame(271, 10.0)], ignore_index=True)
    ilet.to_csv(data_tables / "IOBP2DeviceiLet.txt", sep="|", index=False)
    demo = pd.DataFrame({"PtID": [270, 271], "DiagAge": [12, 30], "Sex": ["F", "M"]})
    demo.to_csv(data_tables / "IOBP2DiabScreening.txt", sep="|", index=False)
    # The roster also lists participants without any iLet record (272).
    roster = pd.DataFrame({"PtID": [271, 270, 272], "AgeAsofEnrollDt": [41, 15, 8]})
    roster.to_csv(data_tables / "IOBP2PtRoster.txt", sep="|", index=False)


def test_cleaner_maps_columns_and_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(cleaner_module, "get_cache_manager", lambda: cm)
    data_tables = tmp_path / "Data Tables"
    _write_raw_files(data_tables)

    out = clean_dataset_data(load_raw_dataset_data(data_tables))

    assert sorted(out["patient_id"].unique()) == ["lyn_270", "lyn_271"]
    patient = out[out["patient_id"] == "lyn_270"].set_index("datetime")
    # CGMVal is converted from mg/dL to mmol/L.
    assert patient["bg_mM"].iloc[0] == pytest.approx(5.550747991046, abs=1e-12)
    # Sentinel readings are clamped to 40 and 400 mg/dL before conversion.
    assert patient["bg_mM"].min() == pytest.approx(2.220299196418, abs=1e-12)
    assert patient["bg_mM"].max() == pytest.approx(22.202991964182, abs=1e-12)
    # Meal bolus plus that step's basal delivery.
    assert patient.loc[MEAL_TIME, "dose_units"] == pytest.approx(3.07)
    assert patient.loc[MEAL_TIME, "meal_size_text"] == "Usual"
    # The CGM-gap bolus lands in the 07:30 bin, on top of its basal.
    gap_bin = START + pd.Timedelta(minutes=90)
    assert patient.loc[gap_bin, "dose_units"] == pytest.approx(1.07)
    # Meal size is categorical text, so carbohydrate grams stay zero.
    assert (patient["carbohydrate_g"] == 0).all()
    assert patient["age_at_diagnosis"].iloc[0] == 12
    assert patient["sex"].iloc[0] == "F"
    # Age at enrollment, from the roster.
    ages = out.groupby("patient_id")["age_years"].unique()
    assert ages.loc["lyn_270"].tolist() == [15]
    assert ages.loc["lyn_271"].tolist() == [41]


def test_loader_needs_the_roster(tmp_path: Path):
    data_tables = tmp_path / "Data Tables"
    _write_raw_files(data_tables)
    (data_tables / "IOBP2PtRoster.txt").unlink()
    with pytest.raises(FileNotFoundError, match="IOBP2PtRoster.txt"):
        load_raw_dataset_data(data_tables)


def test_readings_in_one_step_are_averaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Two glucose readings in one 5-minute step give their mean."""
    cm = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(cleaner_module, "get_cache_manager", lambda: cm)
    data_tables = tmp_path / "Data Tables"
    _write_raw_files(data_tables)
    ilet_path = data_tables / "IOBP2DeviceiLet.txt"
    ilet = pd.read_csv(ilet_path, sep="|")
    # 07:00 holds 112 mg/dL and 3.07 U. Add 142 mg/dL and 0.5 U a minute later.
    second = pd.DataFrame(
        {
            "PtID": [270],
            "DeviceDtTm": [_device_dttm(MEAL_TIME + pd.Timedelta(minutes=1))],
            "CGMVal": [142.0],
            "BolusDelivPrev": [0.5],
        }
    )
    pd.concat([ilet, second]).to_csv(ilet_path, sep="|", index=False)

    out = clean_dataset_data(load_raw_dataset_data(data_tables))
    patient = out[out["patient_id"] == "lyn_270"]
    _, processed = process_single_patient_data(("lyn_270", patient, None))

    step = processed.loc[MEAL_TIME]
    assert step["bg_mM"] == pytest.approx(127.0 / 18.01559)
    # The insulin of both rows, counted once.
    assert step["dose_units"] == pytest.approx(3.57)
    # Neighbouring steps keep their own reading.
    before, after = MEAL_TIME - STEP, MEAL_TIME + STEP
    assert processed.loc[before, "bg_mM"] == pytest.approx(111.0 / 18.01559)
    assert processed.loc[after, "bg_mM"] == pytest.approx(113.0 / 18.01559)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    data_tables = (
        cm.get_absolute_path_by_type("lynch_2022", "raw")
        / "IOBP2 RCT Public Dataset"
        / "Data Tables"
    )
    _write_raw_files(data_tables)
    monkeypatch.setattr(lynch_module, "get_cache_manager", lambda: cm)
    monkeypatch.setattr(cleaner_module, "get_cache_manager", lambda: cm)

    loader = Lynch2022DataLoader(use_cached=False, parallel=False)
    assert loader.processed_data is not None
    assert sorted(loader.processed_data) == ["lyn_270", "lyn_271"]
    df = loader.processed_data["lyn_270"]
    assert df["bg_mM"].notna().any()
    assert df["dose_units"].max() >= 3.0
    assert df["iob"].max() > 0
    # One age per participant, on every row that has a reading.
    assert (df.loc[df["bg_mM"].notna(), "age_years"] == 15).all()
    attributes = loader.patient_attributes
    ages = attributes[attributes["field"] == "age_years"].set_index("patient_id")
    assert ages["value"].to_dict() == {"lyn_270": 15, "lyn_271": 41}

    cached = Lynch2022DataLoader(use_cached=True, parallel=False)
    assert cached.processed_data is not None
    assert sorted(cached.processed_data) == ["lyn_270", "lyn_271"]


def test_parse_device_datetime_handles_both_raw_forms():
    raw = pd.Series(
        [
            "8/14/2020 12:01:23 AM",
            "8/14/2020 12:06:23 PM",
            "12/3/2020 1:05:00 PM",
            "5/20/2020",  # midnight is written as the date alone
            np.nan,
        ]
    )
    parsed = parse_device_datetime(raw)
    expected = pd.Series(
        pd.to_datetime(
            [
                "2020-08-14 00:01:23",
                "2020-08-14 12:06:23",
                "2020-12-03 13:05:00",
                "2020-05-20 00:00:00",
                None,
            ]
        )
    )
    pd.testing.assert_series_equal(parsed, expected)


def test_parse_device_datetime_rejects_other_forms():
    with pytest.raises(ValueError, match="2020-08-14 00:01:23"):
        parse_device_datetime(
            pd.Series(["8/14/2020 12:01:23 AM", "2020-08-14 00:01:23"])
        )
