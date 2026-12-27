# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Shah 2019 loader, using small synthetic files shaped like the source."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.shah_2019 import shah_2019 as shah_module
from src.data.diabetes_datasets.shah_2019.data_cleaner import (
    ANCHOR_DATE,
    CGM_FILENAME,
    EXCLUDED_PARTICIPANTS,
    LAB_FILENAME,
    ROSTER_FILENAME,
    SCREENING_FILENAME,
    clean_participant_data,
    load_demographics,
    load_raw_cgm,
    process_participant,
)
from src.data.diabetes_datasets.shah_2019.shah_2019 import Shah2019DataLoader

# The source writes some tables with a UTF-8 byte-order mark and some without
BOM = "\ufeff"
EXCLUDED = min(EXCLUDED_PARTICIPANTS)


def _write(folder: Path, name: str, header: str, rows: list[str], bom: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = "\r\n".join([header, *rows]) + "\r\n"
    (folder / name).write_text((BOM if bom else "") + text, encoding="utf-8")


def _write_cgm(folder: Path, rows: list[str]) -> None:
    header = "PtID,DeviceDtDaysFromEnroll,DeviceTm,RecordType,Value"
    _write(folder, CGM_FILENAME, header, rows, bom=True)


def _cgm_rows(participant: int, values: list[float], day: int = 0) -> list[str]:
    """Readings every 5 minutes from 22:00:11, so they run past midnight."""
    times = pd.date_range("2000-01-01 22:00:11", periods=len(values), freq="5min")
    return [
        f"{participant},{day + (time.day - 1)},{time:%H:%M:%S},CGM,{value:.2f}"
        for time, value in zip(times, values)
    ]


def _write_participants(folder: Path, participants: dict[int, dict]) -> None:
    """Roster, screening and central-lab rows for each participant."""
    roster, screening, labs = [], [], []
    for i, (participant, given) in enumerate(participants.items(), start=1):
        p = {
            "age": 30,
            "weight": 68.4,
            "height": 171.3,
            "sex": "F",
            "ethnicity": "Not Hispanic or Latino",
            "race": "White",
            "hba1c": 5.1,
            **given,
        }
        roster.append(f"{i},{participant},3,Completed,{p['age']}")
        screening.append(
            f"{i},{participant},1000,Baseline,1,1,{p['weight']},{p['height']},0,5.2,"
            f"{p['sex']},{p['ethnicity']},{p['race']},No"
        )
        labs.append(f"{i},{participant},3,Baseline,0,GAD-DK,GAD,0.0,")
        if p["hba1c"] is not None:
            labs.append(f"{i},{participant},3,Baseline,0,HBA1C,HbA1c,{p['hba1c']},")
    _write(
        folder,
        ROSTER_FILENAME,
        "RecID,PtID,SiteID,PtStatus,AgeAsOfEnrollDt",
        roster,
        bom=True,
    )
    _write(
        folder,
        SCREENING_FILENAME,
        "RecID,PtID,ParentLoginVisitID,Visit,InclCritMet,ExclCritAbsent,Weight,Height,"
        "HbA1cTestDtDaysFromEnroll,HbA1c,Gender,Ethnicity,Race,T1DBioFamily",
        screening,
        bom=False,
    )
    _write(
        folder,
        LAB_FILENAME,
        "RecID,PtID,SiteID,Visit,CollectionDaysFromEnroll,Analyte,ResultName,Value,Units",
        labs,
        bom=True,
    )


def test_load_raw_cgm_keeps_sensor_readings_only(tmp_path: Path):
    _write_cgm(
        tmp_path,
        [
            "1,0,08:01:40,Calibration,104.00",
            "1,0,08:03:05,CGM,112.00",
            "1,0,08:08:05,CGM,115.00",
            "25,0,09:00:00,CGM,101.00",
        ],
    )

    raw = load_raw_cgm(tmp_path)

    assert {pid: len(df) for pid, df in raw.items()} == {"sha_1": 2, "sha_25": 1}
    assert raw["sha_1"]["Value"].tolist() == [112.0, 115.0]


def test_excluded_participants_are_not_loaded(tmp_path: Path):
    _write_cgm(tmp_path, _cgm_rows(1, [90, 91]) + _cgm_rows(EXCLUDED, [90, 91]))

    assert list(load_raw_cgm(tmp_path)) == ["sha_1"]


def test_the_participants_the_paper_left_out_are_excluded():
    """The paper analysed 153 of the 169 participants with sensor data."""
    not_healthy = {12, 13, 17, 68, 70, 93, 109, 139, 159, 160, 170, 189}
    too_little_data = {43, 127, 156, 190}
    misdated_readings = {157}

    assert not_healthy | too_little_data <= EXCLUDED_PARTICIPANTS
    assert EXCLUDED_PARTICIPANTS - not_healthy - too_little_data == misdated_readings


def test_unknown_record_type_raises(tmp_path: Path):
    _write_cgm(tmp_path, ["1,0,08:03:05,CGM,112.00", "1,0,08:06:00,Ketone,0.20"])

    with pytest.raises(ValueError, match="Ketone"):
        load_raw_cgm(tmp_path)


def test_missing_column_names_the_file(tmp_path: Path):
    header = "PtID,DeviceDtDaysFromEnroll,DeviceTm,RecordType"
    _write(tmp_path, CGM_FILENAME, header, ["1,0,08:03:05,CGM"], bom=True)

    with pytest.raises(ValueError, match=rf"{CGM_FILENAME}.*Value"):
        load_raw_cgm(tmp_path)


def test_timestamps_come_from_days_from_enrolment_and_time_of_day(tmp_path: Path):
    _write_cgm(tmp_path, _cgm_rows(1, [90, 91, 92, 93, 94, 95], day=3)[2:])

    out = clean_participant_data(load_raw_cgm(tmp_path)["sha_1"], "sha_1")

    assert out.index.name == "datetime"
    assert list(out.index - ANCHOR_DATE) == [
        pd.Timedelta("3 days 22:10:11"),
        pd.Timedelta("3 days 22:15:11"),
        pd.Timedelta("3 days 22:20:11"),
        pd.Timedelta("3 days 22:25:11"),
    ]
    assert (out["patient_id"] == "sha_1").all()


def test_day_changes_at_midnight(tmp_path: Path):
    _write_cgm(tmp_path, _cgm_rows(1, [90.0] * 26))

    out = clean_participant_data(load_raw_cgm(tmp_path)["sha_1"], "sha_1")

    assert out.index[-1] - ANCHOR_DATE == pd.Timedelta("1 days 00:05:11")
    assert out.index.is_monotonic_increasing


def test_glucose_is_converted_and_out_of_range_codes_become_missing(tmp_path: Path):
    _write_cgm(tmp_path, _cgm_rows(1, [39, 40, 90, 400, 401]))

    out = clean_participant_data(load_raw_cgm(tmp_path)["sha_1"], "sha_1")

    assert out["bg_mM"].isna().tolist() == [True, False, False, False, True]
    assert out["bg_mM"].iloc[1] == pytest.approx(40 / 18.01559)
    assert out["bg_mM"].iloc[2] == pytest.approx(90 / 18.01559)
    assert out["bg_mM"].iloc[3] == pytest.approx(400 / 18.01559)


def test_readings_that_share_a_five_minute_step_are_averaged(tmp_path: Path):
    # A second reading in the 22:05 step, written out of time order
    rows = ["1,0,22:06:30,CGM,130.00", *_cgm_rows(1, [100, 110, 120])]
    _write_cgm(tmp_path, rows)

    out = process_participant(load_raw_cgm(tmp_path)["sha_1"], "sha_1", {})

    assert list(out.index - ANCHOR_DATE) == [
        pd.Timedelta("22:00:00"),
        pd.Timedelta("22:05:00"),
        pd.Timedelta("22:10:00"),
    ]
    assert out["bg_mM"].tolist() == pytest.approx(
        [100 / 18.01559, 120 / 18.01559, 120 / 18.01559]
    )


def test_load_demographics(tmp_path: Path):
    _write_participants(
        tmp_path,
        {
            1: {"age": 9, "sex": "M", "weight": 33.3, "height": 141.1, "hba1c": 5.0},
            2: {"ethnicity": "Hispanic or Latino", "race": "Asian", "weight": ""},
            # Screened but never wore a sensor: no central-lab result
            3: {"hba1c": None},
        },
    )

    demographics = load_demographics(tmp_path, ["sha_1", "sha_2"])

    assert list(demographics) == ["sha_1", "sha_2"]
    assert demographics["sha_1"] == {
        "age_years": 9.0,
        "sex": "M",
        "bmi": pytest.approx(33.3 / 1.411**2),
        "hba1c_pct": 5.0,
        "ethnicity": "White, Not Hispanic or Latino",
        "diabetes_type": "normoglycemic",
        "device": "Dexcom G6",
    }
    second = demographics["sha_2"]
    assert second["sex"] == "F"
    assert second["ethnicity"] == "Asian, Hispanic or Latino"
    assert pd.isna(second["bmi"])


@pytest.mark.parametrize("hba1c", [5.7, None])
def test_central_hba1c_must_confirm_the_label(tmp_path: Path, hba1c):
    """Nobody is called normoglycemic without a central-lab HbA1c below 5.7%."""
    _write_participants(tmp_path, {1: {}, 2: {"hba1c": hba1c}})

    with pytest.raises(ValueError, match=r"HbA1c below 5.7% for \['sha_2'\]"):
        load_demographics(tmp_path, ["sha_1", "sha_2"])


def test_excluded_participants_have_no_demographics(tmp_path: Path):
    _write_participants(tmp_path, {1: {}, EXCLUDED: {}})

    with pytest.raises(ValueError, match=f"sha_{EXCLUDED}"):
        load_demographics(tmp_path, ["sha_1", f"sha_{EXCLUDED}"])


def _loader_with_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cm = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(shah_module, "get_cache_manager", lambda: cm)
    return cm.get_absolute_path_by_type("shah_2019", "raw")


def test_missing_raw_file_gives_download_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_with_cache(tmp_path, monkeypatch)
    _write_cgm(raw, _cgm_rows(1, [90.0] * 12))
    _write_participants(raw, {1: {}})
    (raw / LAB_FILENAME).unlink()

    with pytest.raises(RuntimeError, match="public.jaeb.org/dataset/559"):
        Shah2019DataLoader(use_cached=False)


def test_participant_with_readings_but_no_demographics_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_with_cache(tmp_path, monkeypatch)
    _write_cgm(raw, _cgm_rows(1, [90.0] * 12) + _cgm_rows(2, [90.0] * 12))
    _write_participants(raw, {1: {}})

    with pytest.raises(ValueError, match=r"no roster or screening row: \['sha_2'\]"):
        Shah2019DataLoader(use_cached=False)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_with_cache(tmp_path, monkeypatch)
    _write_cgm(
        raw,
        ["1,0,21:55:00,Calibration,95.00"]
        + _cgm_rows(1, [90.0 + i for i in range(48)])
        + _cgm_rows(2, [39.0] + [100.0 + i for i in range(47)], day=4)
        + _cgm_rows(EXCLUDED, [90.0] * 48),
    )
    _write_participants(raw, {1: {"age": 9, "sex": "M"}, 2: {"age": 80}, EXCLUDED: {}})

    loader = Shah2019DataLoader(use_cached=False)
    cached = Shah2019DataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"sha_1", "sha_2"}
        first, second = source.processed_data["sha_1"], source.processed_data["sha_2"]
        for df in (first, second):
            assert df.index.name == "datetime"
            assert pd.infer_freq(pd.DatetimeIndex(df.index)) == "5min"
            assert df["cob"].isna().all() and df["iob"].isna().all()
        assert first.index[0] == ANCHOR_DATE + pd.Timedelta("22:00:00")
        assert second.index[0] == ANCHOR_DATE + pd.Timedelta("4 days 22:00:00")
        assert first["bg_mM"].notna().sum() == 48
        assert first["bg_mM"].iloc[0] == pytest.approx(90 / 18.01559)
        assert first["bg_mM"].iloc[-1] == pytest.approx(137 / 18.01559)
        # The out-of-range code 39 is not a reading
        assert second["bg_mM"].notna().sum() == 47
        demographics = source.patient_demographics
        assert demographics["sex"].to_dict() == {"sha_1": "M", "sha_2": "F"}
        assert (demographics["diabetes_type"] == "normoglycemic").all()
        assert set(demographics["ethnicity"]) == {"White, Not Hispanic or Latino"}
        # Age, BMI, HbA1c and the sensor are time-varying fields
        attributes = source.patient_attributes.set_index(["patient_id", "field"])
        assert attributes.loc[("sha_1", "age_years"), "value"] == 9.0
        assert attributes.loc[("sha_2", "age_years"), "value"] == 80.0
        assert attributes.loc[("sha_2", "hba1c_pct"), "value"] == 5.1
        assert attributes.loc[("sha_2", "device"), "value"] == "Dexcom G6"
