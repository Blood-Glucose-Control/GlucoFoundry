"""Tests for the Aleppo 2017 loader, using small synthetic interim files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.aleppo_2017 import aleppo_2017 as aleppo_module
from src.data.diabetes_datasets.aleppo_2017.aleppo_2017 import Aleppo2017DataLoader
from src.data.diabetes_datasets.aleppo_2017.data_cleaner import data_translation

START = pd.Timestamp("2020-01-01 06:00:00")


def _patient_frame(pid: int, bg_offset: float = 0.0) -> pd.DataFrame:
    """Three hours of CGM rows plus wizard, bolus and basal events.

    Shaped like the interim per-patient CSVs the raw tables are converted
    into. Each event type spans the window, as the cleaner only keeps the
    time range where every table type overlaps.
    """
    ts = pd.date_range(START, periods=37, freq="5min")
    frame = pd.DataFrame(
        {
            "pid": pid,
            "date": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "tableType": "cgm",
            "bolusType": None,
            "normalBolus": np.nan,
            "expectedNormalBolus": np.nan,
            "extendedBolus": np.nan,
            "expectedExtendedBolus": np.nan,
            "bgInput": np.nan,
            "foodG": np.nan,
            "iob": np.nan,
            "cr": np.nan,
            "isf": np.nan,
            "bgMgdl": 90.0 + bg_offset + np.arange(len(ts)),
            "rate": np.nan,
            "basalDurationMins": np.nan,
            "suprBasalType": None,
            "suprRate": np.nan,
        }
    )
    # Wizard, bolus and basal rows, aligned on the same boundaries so the
    # overlap filter keeps every row, meal and basal included.
    event_times = pd.to_datetime(
        [
            START + pd.Timedelta(minutes=15),  # wizard meal
            START + pd.Timedelta(minutes=165),  # wizard check, no food
            START + pd.Timedelta(minutes=15),  # bolus
            START + pd.Timedelta(minutes=165),  # bolus
            START + pd.Timedelta(minutes=15),  # basal
            START + pd.Timedelta(minutes=165),  # basal
        ]
    )
    events = pd.DataFrame(
        {
            "pid": pid,
            "date": event_times.strftime("%Y-%m-%d %H:%M:%S"),
            "tableType": ["wizard", "wizard", "bolus", "bolus", "basal", "basal"],
            "bolusType": [None, None, "normal", "normal", None, None],
            "normalBolus": [np.nan, np.nan, 4.5, 1.0, np.nan, np.nan],
            "bgInput": [110.0, 130.0, np.nan, np.nan, np.nan, np.nan],
            "foodG": [45.0, 0.0, np.nan, np.nan, np.nan, np.nan],
            "iob": [1.2, 0.4, np.nan, np.nan, np.nan, np.nan],
            "cr": [10.0, 10.0, np.nan, np.nan, np.nan, np.nan],
            "isf": [40.0, 40.0, np.nan, np.nan, np.nan, np.nan],
            "rate": [np.nan, np.nan, np.nan, np.nan, 0.8, 0.9],
            "basalDurationMins": [np.nan, np.nan, np.nan, np.nan, 120.0, 60.0],
        }
    )
    return pd.concat([frame, events], ignore_index=True)


def test_data_translation_maps_columns_and_units():
    out = data_translation(_patient_frame(140))

    assert out.index.name == "datetime"
    assert isinstance(out.index, pd.DatetimeIndex)
    assert out["patient_id"].unique().tolist() == [140]
    # bgMgdl is converted from mg/dL to mmol/L.
    assert out["bg_mM"].iloc[0] == pytest.approx(4.995673191941, abs=1e-12)
    assert out["carbohydrate_g"].max() == 45.0
    assert out["dose_units"].max() == 4.5
    assert set(out["msg_type"]) == {"cgm", "wizard", "bolus", "basal"}
    # The expected-dose columns are dropped by the translation.
    assert "expectedNormalBolus" not in out.columns
    assert "expectedExtendedBolus" not in out.columns


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    # The loader checks the raw folder exists, then works from the interim
    # per-patient CSVs when they are already there.
    raw_tables = cm.get_absolute_path_by_type("aleppo_2017", "raw") / "Data Tables"
    raw_tables.mkdir(parents=True)
    interim = cm.get_absolute_path_by_type("aleppo_2017", "interim")
    interim.mkdir(parents=True)
    for pid, offset in ((140, 0.0), (141, 10.0)):
        _patient_frame(pid, offset).to_csv(interim / f"p{pid}_full.csv", index=False)
    monkeypatch.setattr(aleppo_module, "get_cache_manager", lambda: cm)

    loader = Aleppo2017DataLoader(use_cached=False, parallel=False)
    assert loader.processed_data is not None
    assert sorted(loader.processed_data) == ["ale_140", "ale_141"]
    df = loader.processed_data["ale_140"]
    assert df["patient_id"].unique().tolist() == ["ale_140"]
    assert df["bg_mM"].notna().any()
    assert df["cob"].max() > 0  # COB computed from the wizard meal
    assert df["iob"].max() > 0  # IOB computed from bolus and basal

    cached = Aleppo2017DataLoader(use_cached=True, parallel=False)
    assert cached.processed_data is not None
    assert sorted(cached.processed_data) == ["ale_140", "ale_141"]


def _aleppo_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    cm = CacheManager(cache_root=str(tmp_path))
    (cm.get_absolute_path_by_type("aleppo_2017", "raw") / "Data Tables").mkdir(
        parents=True
    )
    interim = cm.get_absolute_path_by_type("aleppo_2017", "interim")
    interim.mkdir(parents=True)
    for pid, offset in ((140, 0.0), (141, 10.0)):
        _patient_frame(pid, offset).to_csv(interim / f"p{pid}_full.csv", index=False)
    monkeypatch.setattr(aleppo_module, "get_cache_manager", lambda: cm)
    return cm, interim


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_failed_patient_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel: bool
):
    """One unreadable patient fails processing; the previous snapshot stays current."""
    cm, interim = _aleppo_cache(tmp_path, monkeypatch)
    Aleppo2017DataLoader(use_cached=False, parallel=False)
    before = cm.current_snapshot("aleppo_2017")
    assert before is not None

    (interim / "p142_full.csv").write_text("")  # pandas cannot parse an empty file
    with pytest.raises(RuntimeError, match=r"Failed to clean 1 of 3 Aleppo patients"):
        Aleppo2017DataLoader(use_cached=False, parallel=parallel, max_workers=2)

    after = cm.current_snapshot("aleppo_2017")
    assert after is not None and after.snapshot_id == before.snapshot_id


def test_patient_with_no_data_after_cleaning_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from src.data.diabetes_datasets.aleppo_2017 import data_cleaner

    _aleppo_cache(tmp_path, monkeypatch)
    clean = data_cleaner.process_one_patient

    def _empty_for_141(df: pd.DataFrame):
        out = clean(df)
        is_141 = out["patient_id"].astype(str).str.contains("141").any()
        return out.iloc[0:0] if is_141 else out

    monkeypatch.setattr(data_cleaner, "process_one_patient", _empty_for_141)
    loader = Aleppo2017DataLoader(use_cached=False, parallel=False)
    assert loader.processed_data is not None
    assert sorted(loader.processed_data) == ["ale_140"]
