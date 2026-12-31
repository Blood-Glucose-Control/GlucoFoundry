"""Tests for the Aleppo 2017 loader, using small synthetic interim files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.aleppo_2017 import aleppo_2017 as aleppo_module
from src.data.diabetes_datasets.aleppo_2017.aleppo_2017 import Aleppo2017DataLoader
from src.data.diabetes_datasets.aleppo_2017.data_cleaner import (
    data_translation,
    process_one_patient,
    spread_extended_boluses,
)
from src.data.diabetes_datasets.aleppo_2017.preprocess import query_db, template_query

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
            "bolusDurationMins": np.nan,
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


def test_data_translation_rejects_interim_files_without_bolus_duration():
    """Interim files written before bolus durations were selected fail clearly."""
    stale = _patient_frame(140).drop(columns=["bolusDurationMins"])

    with pytest.raises(ValueError, match=r"bolusDurationMins.*interim"):
        data_translation(stale)


def test_day_with_hours_of_missing_glucose_is_kept():
    """A long gap stays in the record as blank glucose, with its whole day."""
    ts = pd.date_range("2020-01-01", "2020-01-04", freq="5min", inclusive="left")
    gap = (ts >= "2020-01-02 09:00") & (ts < "2020-01-02 16:00")
    cgm = pd.DataFrame(
        {"date": ts, "tableType": "cgm", "bgMgdl": 90.0 + np.arange(len(ts)) % 50}
    )[~gap]
    # The first and last bolus make the kept period span all three days.
    boluses = pd.DataFrame(
        {
            "date": pd.to_datetime([ts[0], "2020-01-02 12:00", ts[-1]]),
            "tableType": "bolus",
            "bolusType": "normal",
            "normalBolus": [1.0, 6.0, 1.0],
        }
    )
    meals = pd.DataFrame(
        {
            "date": pd.to_datetime([ts[0], "2020-01-02 12:00", ts[-1]]),
            "tableType": "wizard",
            "foodG": [10.0, 60.0, 10.0],
        }
    )
    raw = pd.concat([cgm, boluses, meals], ignore_index=True).assign(pid=140)
    raw = raw.reindex(columns=_patient_frame(140).columns)

    out = process_one_patient(raw)

    assert out is not None
    pd.testing.assert_index_equal(out.index, ts, check_names=False)
    assert out["bg_mM"].isna().tolist() == gap.tolist()
    noon = pd.Timestamp("2020-01-02 12:00")
    assert out.loc[noon, "dose_units"] == pytest.approx(6.0)
    assert out.loc[noon, "carbohydrate_g"] == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# Extended boluses: insulin a pump delivers over time enters dose_units spread
# over the delivery, not at the bolus start.
# ---------------------------------------------------------------------------

BOLUS_TIME = START + pd.Timedelta(minutes=30, seconds=27)


def _bolus_row(
    pid: int,
    bolus_type: str,
    normal: float,
    extended: float,
    duration_mins: float,
    at: pd.Timestamp = BOLUS_TIME,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pid": [pid],
            "date": [at.strftime("%Y-%m-%d %H:%M:%S")],
            "tableType": ["bolus"],
            "bolusType": [bolus_type],
            "normalBolus": [normal],
            "extendedBolus": [extended],
            "bolusDurationMins": [duration_mins],
        }
    )


def _translated(*bolus_rows: pd.DataFrame) -> pd.DataFrame:
    """A translated patient frame with the given bolus rows added."""
    return data_translation(
        pd.concat([_patient_frame(140), *bolus_rows], ignore_index=True)
    )


def _added_dose(spread: pd.DataFrame, before: pd.DataFrame) -> pd.Series:
    """Insulin per timestamp that spreading added to dose_units."""
    after = spread["dose_units"].groupby(level=0).sum()
    start = before["dose_units"].groupby(level=0).sum()
    added = after.sub(start, fill_value=0.0)
    return added[added.abs() > 1e-12]


def test_dual_square_bolus_adds_immediate_part_at_once_and_spreads_the_rest():
    before = _translated(_bolus_row(140, "dual/square", 2.5, 0.7, 60.0))

    spread = spread_extended_boluses(before, freq_mins=5)

    # The immediate 2.5 U stays at the bolus time, with the first twelfth of
    # the extended 0.7 U; the other eleven twelfths follow at 5-minute steps.
    assert spread["dose_units"].loc[BOLUS_TIME] == pytest.approx(2.5 + 0.7 / 12)
    added = _added_dose(spread, before)
    first_step = BOLUS_TIME.round("5min")
    expected_times = [BOLUS_TIME] + [
        first_step + pd.Timedelta(minutes=5 * k) for k in range(1, 12)
    ]
    assert added.index.tolist() == expected_times
    assert added.to_numpy() == pytest.approx(np.full(12, 0.7 / 12))
    assert spread["dose_units"].sum() == pytest.approx(before["dose_units"].sum() + 0.7)


def test_square_bolus_adds_only_the_spread_part():
    before = _translated(_bolus_row(140, "square", np.nan, 1.2, 30.0))

    spread = spread_extended_boluses(before, freq_mins=5)

    added = _added_dose(spread, before)
    first_step = BOLUS_TIME.round("5min")
    assert added.index.tolist() == [BOLUS_TIME] + [
        first_step + pd.Timedelta(minutes=5 * k) for k in range(1, 6)
    ]
    assert added.to_numpy() == pytest.approx(np.full(6, 0.2))
    assert spread["dose_units"].sum() == pytest.approx(before["dose_units"].sum() + 1.2)


@pytest.mark.parametrize("duration_mins", [0.0, 0.5 / 60, 3.0, 4.99, 9.99])
def test_duration_shorter_than_two_steps_delivers_in_its_own_step(duration_mins):
    before = _translated(_bolus_row(140, "dual/square", 1.0, 0.4, duration_mins))

    spread = spread_extended_boluses(before, freq_mins=5)

    added = _added_dose(spread, before)
    assert added.index.tolist() == [BOLUS_TIME]
    assert added.iloc[0] == pytest.approx(0.4)
    assert len(spread) == len(before)


def test_duration_between_steps_uses_whole_steps():
    """66 minutes is 13 whole 5-minute steps, as basal rollover counts them."""
    before = _translated(_bolus_row(140, "square", np.nan, 1.3, 66.0))

    spread = spread_extended_boluses(before, freq_mins=5)

    added = _added_dose(spread, before)
    assert len(added) == 13
    assert added.to_numpy() == pytest.approx(np.full(13, 0.1))


def test_total_insulin_is_conserved_across_bolus_types():
    before = _translated(
        _bolus_row(140, "dual/square", 2.5, 0.7, 60.0),
        _bolus_row(140, "square", np.nan, 1.2, 30.0, at=START + pd.Timedelta(hours=1)),
        _bolus_row(
            140, "Combination", 5.0, 1.0, 45.0, at=START + pd.Timedelta(hours=2)
        ),
        _bolus_row(
            140, "dual/square", 3.0, 0.0, 60.0, at=START + pd.Timedelta(hours=2)
        ),
    )
    normal = before["dose_units"].sum()
    extended = before["extendedBolus"].sum()
    assert extended == pytest.approx(2.9)

    spread = spread_extended_boluses(before, freq_mins=5)

    assert spread["dose_units"].sum() == pytest.approx(normal + extended)
    # The recorded amounts stay where they were.
    assert spread["extendedBolus"].sum() == pytest.approx(extended)


def test_added_rows_carry_only_the_patient_and_the_dose():
    before = _translated(_bolus_row(140, "square", np.nan, 1.2, 30.0))

    spread = spread_extended_boluses(before, freq_mins=5)

    added_rows = spread[spread["msg_type"].isna()]
    assert len(added_rows) == 5
    assert added_rows["patient_id"].unique().tolist() == [140]
    assert added_rows["dose_units"].to_numpy() == pytest.approx(np.full(5, 0.2))
    other = added_rows.drop(columns=["patient_id", "dose_units"])
    assert other.isna().all().all()
    assert spread.index.is_monotonic_increasing


def test_delivery_after_the_last_record_is_left_out():
    """A bolus still running when the patient's data ends stops with the data."""
    last = START + pd.Timedelta(minutes=180)
    before = _translated(
        _bolus_row(140, "square", np.nan, 1.2, 60.0, at=last - pd.Timedelta(minutes=10))
    )

    spread = spread_extended_boluses(before, freq_mins=5)

    added = _added_dose(spread, before)
    assert added.index.max() <= last
    assert len(added) == 3  # at -10, -5 and 0 minutes from the last record
    assert added.to_numpy() == pytest.approx(np.full(3, 0.1))


def test_bolus_duration_is_not_an_output_column():
    before = _translated(_bolus_row(140, "dual/square", 2.5, 0.7, 60.0))

    spread = spread_extended_boluses(before, freq_mins=5)

    assert "bolusDurationMins" not in spread.columns
    assert "extendedBolus" in spread.columns


def test_frame_without_extended_boluses_is_unchanged():
    before = _translated()

    spread = spread_extended_boluses(before, freq_mins=5)

    pd.testing.assert_frame_equal(spread, before.drop(columns=["bolusDurationMins"]))


def test_extended_bolus_without_a_duration_is_an_error():
    before = _translated(_bolus_row(140, "dual/square", 2.5, 0.7, np.nan))

    with pytest.raises(ValueError, match=r"140.*1 extended bolus.*no delivery time"):
        spread_extended_boluses(before, freq_mins=5)


def test_spread_does_not_modify_its_input():
    before = _translated(_bolus_row(140, "dual/square", 2.5, 0.7, 60.0))
    snapshot = before.copy()

    spread_extended_boluses(before, freq_mins=5)

    pd.testing.assert_frame_equal(before, snapshot)


def test_processed_patient_has_the_extended_part_on_the_grid_and_in_iob():
    """Through the whole cleaner: 1.2 U over 60 min lands in twelve grid steps."""
    without = process_one_patient(
        pd.concat(
            [_patient_frame(140), _bolus_row(140, "dual/square", 2.5, 0.0, 60.0)],
            ignore_index=True,
        )
    )
    with_extended = process_one_patient(
        pd.concat(
            [_patient_frame(140), _bolus_row(140, "dual/square", 2.5, 1.2, 60.0)],
            ignore_index=True,
        )
    )
    assert without is not None and with_extended is not None
    assert with_extended.index.equals(without.index)

    # The cleaner rounds dose_units to 0.01 U, so the shares here are 0.1 U.
    added = with_extended["dose_units"] - without["dose_units"]
    steps = pd.date_range(BOLUS_TIME.round("5min"), periods=12, freq="5min")
    assert added.loc[steps].to_numpy() == pytest.approx(np.full(12, 0.1))
    assert added.drop(steps).abs().max() == pytest.approx(0.0)
    assert added.sum() == pytest.approx(1.2)

    # IOB follows dose_units: more insulin on board once delivery has begun.
    assert with_extended["iob"].loc[steps[-1]] > without["iob"].loc[steps[-1]] + 0.5
    assert "bolusDurationMins" not in with_extended.columns
    assert with_extended["extendedBolus"].sum() == pytest.approx(1.2)


@pytest.mark.parametrize("offset", ["32min 30s", "37min 30s", "31min 7s"])
def test_extended_part_lands_once_in_each_grid_step(offset):
    """A bolus stamped exactly half-way between two grid steps rounds to the
    even one. Its later shares must follow that step one by one, not be
    rounded again on their own (which pairs them up in every second step)."""
    at = START + pd.Timedelta(offset)
    without = process_one_patient(
        pd.concat(
            [_patient_frame(140), _bolus_row(140, "square", np.nan, 0.0, 60.0, at=at)],
            ignore_index=True,
        )
    )
    with_extended = process_one_patient(
        pd.concat(
            [_patient_frame(140), _bolus_row(140, "square", np.nan, 1.2, 60.0, at=at)],
            ignore_index=True,
        )
    )
    assert without is not None and with_extended is not None

    added = with_extended["dose_units"] - without["dose_units"]
    steps = pd.date_range(at.round("5min"), periods=12, freq="5min")
    assert added.loc[steps].to_numpy() == pytest.approx(np.full(12, 0.1))
    assert added.drop(steps).abs().max() == pytest.approx(0.0)


def test_later_shares_sit_on_the_grid_steps_after_the_bolus():
    at = START + pd.Timedelta("32min 30s")
    before = _translated(_bolus_row(140, "square", np.nan, 0.6, 30.0, at=at))

    spread = spread_extended_boluses(before, freq_mins=5)

    added = _added_dose(spread, before)
    first_step = at.round("5min")
    expected_times = [at] + [
        first_step + pd.Timedelta(minutes=5 * k) for k in range(1, 6)
    ]
    assert added.index.tolist() == expected_times
    assert added.to_numpy() == pytest.approx(np.full(6, 0.1))


def _bolus_duration_db(tmp_path: Path) -> Path:
    """A tiny database with the tables and columns the interim query reads."""
    import sqlite3

    db_path = tmp_path / "aleppo.db"
    uploads = pd.DataFrame(
        {"RecID": ["1", "2", "3"], "DataSource": ["Tidepool", "Diasend", "Studio"]}
    )
    bolus = pd.DataFrame(
        {
            "PtID": ["7", "7", "7", "7"],
            "ParentHDeviceUploadsID": ["1", "2", "3", "1"],
            "DeviceDtTmDaysFromEnroll": ["1", "2", "3", "4"],
            "DeviceTm": ["08:00:00", "08:00:00", "08:00:00", "08:00:00"],
            "BolusType": ["dual/square", "Combination", "dual/square", "normal"],
            "Normal": ["2.50", "5.00", "1.00", "3.00"],
            "ExpectedNormal": [None, None, None, None],
            "Extended": ["0.70", "1.00", "0.50", None],
            "ExpectedExtended": [None, None, None, None],
            # Milliseconds for Tidepool uploads, minutes for Diasend uploads.
            "Duration": ["3630000", "120", "60", None],
        }
    )
    empty = {
        "HDeviceWizard": [
            "PtID",
            "DeviceDtTmDaysFromEnroll",
            "DeviceTm",
            "BgInput",
            "CarbInput",
            "InsulinOnBoard",
            "InsulinCarbRatio",
            "InsulinSensitivity",
        ],
        "HDeviceCGM": [
            "PtID",
            "DeviceDtTmDaysFromEnroll",
            "DeviceTm",
            "GlucoseValue",
            "RecordType",
        ],
        "HDeviceBasal": [
            "PtID",
            "DeviceDtTmDaysFromEnroll",
            "DeviceTm",
            "BasalType",
            "Rate",
            "Duration",
            "SuprBasalType",
            "SuprRate",
        ],
    }
    with sqlite3.connect(db_path) as con:
        uploads.to_sql("HDeviceUploads", con, index=False)
        bolus.to_sql("HDeviceBolus", con, index=False)
        for table, columns in empty.items():
            pd.DataFrame(columns=columns, dtype=str).to_sql(table, con, index=False)
    return db_path


def test_interim_query_converts_bolus_duration_to_minutes_by_upload_source(
    tmp_path: Path,
):
    rows = query_db(template_query, _bolus_duration_db(tmp_path))

    assert rows["tableType"].tolist() == ["bolus"] * 4
    durations = rows["bolusDurationMins"].tolist()
    assert durations[0] == pytest.approx(60.5)  # Tidepool: 3,630,000 ms
    assert durations[1] == pytest.approx(120.0)  # Diasend: already minutes
    assert np.isnan(durations[2])  # unknown source: no stated unit
    assert np.isnan(durations[3])  # a normal bolus has no duration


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
