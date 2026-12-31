"""Tests for the Brown 2019 loader, using small synthetic DCLP3-shaped files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.brown_2019 import brown_2019 as brown_module
from src.data.diabetes_datasets.brown_2019.brown_2019 import Brown2019DataLoader
from src.data.diabetes_datasets.brown_2019.data_cleaner import (
    clean_dataset_data,
    process_single_patient_data,
)

START = pd.Timestamp("2020-01-01 06:00:00")


def _raw_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """CGM, basal and bolus frames shaped like the raw DCLP3 tables.

    Patient 92 has pump data, patient 93 is CGM only, as in the real cohort.
    """
    ts = pd.date_range(START, periods=37, freq="5min")
    stamps = ts.strftime("%Y-%m-%d %H:%M:%S").tolist()
    # One CGM timestamp in the SAS format the raw files also use.
    stamps[0] = START.strftime("%d%b%y:%H:%M:%S").upper()
    cgm = pd.DataFrame(
        {
            "PtID": [92] * len(ts) + [93] * len(ts),
            "DataDtTm": stamps + ts.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            "Period": "2. Post Randomization",
            "CGM": np.concatenate(
                [100.0 + np.arange(len(ts)), 110.0 + np.arange(len(ts))]
            ),
        }
    )
    basal = pd.DataFrame(
        {
            "PtID": [92, 92],
            "DataDtTm": [
                START.strftime("%Y-%m-%d %H:%M:%S"),
                (START + pd.Timedelta(minutes=60)).strftime("%Y-%m-%d %H:%M:%S"),
            ],
            # The second row falls back to DataDtTm, as some real rows do.
            "DataDtTm_adjusted": [START.strftime("%Y-%m-%d %H:%M:%S"), None],
            "RecID": [1, 2],
            "CommandedBasalRate": [0.8, 1.0],
        }
    )
    bolus_stamps = [
        (START + pd.Timedelta(minutes=62)).strftime("%Y-%m-%d %H:%M:%S"),
        (START + pd.Timedelta(minutes=64)).strftime("%Y-%m-%d %H:%M:%S"),
    ]
    bolus = pd.DataFrame(
        {
            "PtID": [92, 92],
            # Both boluses floor into the same 5-minute bin and must sum.
            "DataDtTm": bolus_stamps,
            "DataDtTm_adjusted": bolus_stamps,
            "RecID": [1, 2],
            "BolusAmount": [2.0, 1.5],
            "BolusType": ["Standard", "Standard"],
        }
    )
    return cgm, basal, bolus


def test_clean_dataset_data_maps_columns_and_units():
    out = clean_dataset_data(*_raw_frames())

    assert out.index.name == "datetime"
    assert sorted(out["patient_id"].unique()) == ["bro_92", "bro_93"]

    pump = out[out["patient_id"] == "bro_92"]
    # CGM is converted from mg/dL to mmol/L.
    assert pump["bg_mM"].iloc[0] == pytest.approx(5.550747991046, abs=1e-12)
    assert pump["rate"].iloc[0] == 0.8
    meal_bin = START + pd.Timedelta(minutes=60)
    assert pump.loc[meal_bin, "dose_units"] == 3.5  # same-bin boluses summed
    assert pump.loc[meal_bin, "bolus_type"] == "Standard"
    assert (pump.drop(index=meal_bin)["dose_units"] == 0).all()

    cgm_only = out[out["patient_id"] == "bro_93"]
    assert cgm_only["rate"].isna().all()  # no pump data for this patient
    assert (cgm_only["dose_units"] == 0).all()


def _write_raw_files(data_dir: Path) -> None:
    """Write the three pipe-separated raw tables the loader reads."""
    data_dir.mkdir(parents=True)
    cgm, basal, bolus = _raw_frames()
    # The real cgm.txt has no header for the CGM column, so the values land
    # in an unnamed fourth column.
    lines = ["PtID|DataDtTm|Period|"]
    lines += [
        f"{row.PtID}|{row.DataDtTm}|{row.Period}|{row.CGM}" for row in cgm.itertuples()
    ]
    (data_dir / "cgm.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    basal.to_csv(data_dir / "Pump_BasalRateChange.txt", sep="|", index=False)
    bolus.to_csv(data_dir / "Pump_BolusDelivered.txt", sep="|", index=False)


def _brown_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[CacheManager, Path]:
    """A cache whose raw data is the synthetic tables, and their folder."""
    cm = CacheManager(cache_root=str(tmp_path))
    raw_release = (
        cm.get_absolute_path_by_type("brown_2019", "raw")
        / "DCLP3 Public Dataset - Release 3 - 2022-08-04"
    )
    raw_release.mkdir(parents=True)
    data_dir = tmp_path / "Data Files"
    _write_raw_files(data_dir)
    monkeypatch.setattr(brown_module, "get_cache_manager", lambda: cm)
    monkeypatch.setattr(brown_module, "DATA_DIR", data_dir)
    return cm, data_dir


def test_a_patient_off_the_grid_is_an_error():
    """Such a patient is not saved with its gap and without features."""
    cleaned = clean_dataset_data(*_raw_frames())
    patient = cleaned[cleaned["patient_id"] == "bro_92"]
    with_gap = patient.drop(index=patient.index[10])

    with pytest.raises(ValueError, match="not on a regular time grid"):
        process_single_patient_data(("bro_92", with_gap, False, "automated"))


@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
def test_failed_patient_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel: bool
):
    """One patient that cannot be processed stops the load; none is left out."""
    cm, _ = _brown_cache(tmp_path, monkeypatch)
    Brown2019DataLoader(use_cached=False, parallel=False)
    before = cm.current_snapshot("brown_2019")
    assert before is not None

    def clean_with_a_gap(*frames: pd.DataFrame) -> pd.DataFrame:
        cleaned = clean_dataset_data(*frames)
        lost = START + pd.Timedelta(minutes=50)
        return cleaned[(cleaned["patient_id"] != "bro_93") | (cleaned.index != lost)]

    monkeypatch.setattr(brown_module, "clean_dataset_data", clean_with_a_gap)
    with pytest.raises(
        RuntimeError, match=r"Failed to clean 1 of 2 Brown 2019 patients: bro_93"
    ):
        Brown2019DataLoader(use_cached=False, parallel=parallel, max_workers=2)

    after = cm.current_snapshot("brown_2019")
    assert after is not None and after.snapshot_id == before.snapshot_id


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, data_dir = _brown_cache(tmp_path, monkeypatch)

    legacy = tmp_path / "brown_2019" / "processed" / "bro_92_full.csv"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("datetime,patient_id,bg_mM\n2020-01-01,bro_92,5.55\n")
    loader = Brown2019DataLoader(use_cached=True, parallel=False)
    assert loader.processed_data is not None
    assert sorted(loader.processed_data) == ["bro_92", "bro_93"]
    df = loader.processed_data["bro_92"]
    assert df["bg_mM"].dropna().iloc[0] == pytest.approx(5.550747991046, abs=1e-12)
    assert legacy.read_text().endswith(",5.55\n")
    assert df["dose_units"].max() >= 3.5  # bolus plus rolled-over basal
    assert df["iob"].max() > 0

    (data_dir / "cgm.txt").unlink()
    cached = Brown2019DataLoader(use_cached=True, parallel=False)
    assert cached.processed_data is not None
    assert sorted(cached.processed_data) == ["bro_92", "bro_93"]
    pd.testing.assert_series_equal(
        cached.processed_data["bro_92"]["bg_mM"],
        df["bg_mM"],
        check_freq=False,
        atol=1e-12,
        rtol=0,
    )
