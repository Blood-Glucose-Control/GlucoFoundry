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
)
from src.data.diabetes_datasets.lynch_2022.lynch_2022 import Lynch2022DataLoader

START = pd.Timestamp("2020-01-01 06:00:00")
MEAL_TIME = START + pd.Timedelta(minutes=60)


def _ilet_frame(pid: int, bg_offset: float = 0.0) -> pd.DataFrame:
    """Three hours of iLet rows, with one meal and one CGM-gap insulin row."""
    ts = pd.date_range(START, periods=37, freq="5min")
    frame = pd.DataFrame(
        {
            "PtID": pid,
            "DeviceDtTm": ts.strftime("%Y-%m-%d %H:%M:%S"),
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
                "DeviceDtTm": (START + pd.Timedelta(minutes=92)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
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
    """Write the two pipe-separated raw tables the loader reads."""
    data_tables.mkdir(parents=True)
    ilet = pd.concat([_ilet_frame(270), _ilet_frame(271, 10.0)], ignore_index=True)
    ilet.to_csv(data_tables / "IOBP2DeviceiLet.txt", sep="|", index=False)
    demo = pd.DataFrame({"PtID": [270, 271], "DiagAge": [12, 30], "Sex": ["F", "M"]})
    demo.to_csv(data_tables / "IOBP2DiabScreening.txt", sep="|", index=False)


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

    cached = Lynch2022DataLoader(use_cached=True, parallel=False)
    assert cached.processed_data is not None
    assert sorted(cached.processed_data) == ["lyn_270", "lyn_271"]
