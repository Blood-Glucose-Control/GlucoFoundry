# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the DuBose 2022 loader, using small synthetic files shaped like the source.

Every participant, date and value here is made up.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.dubose_2022 import dubose_2022 as dubose_module
from src.data.diabetes_datasets.dubose_2022.data_cleaner import (
    CGM_FILENAME,
    EXCLUDED_CGM_LOT,
    EXCLUDED_UPLOADS,
    LAB_FILENAME,
    SCREENING_FILENAME,
    clean_participant_data,
    load_demographics,
    load_raw_cgm,
    process_participant,
    select_cohort,
)
from src.data.diabetes_datasets.dubose_2022.dubose_2022 import DuBose2022DataLoader

GOOD_LOT = 7000001
EXCLUDED_UPLOAD = min(EXCLUDED_UPLOADS)
#: Four whole days from 6 pm: 96 hours of readings, 32 of them at night
ENOUGH = 4 * 288

CGM_HEADER = (
    "DeidentID|RecID|ParentRDeviceUploadsID|DeviceDtTm|RecordType|Value|Units|"
    "SortOrd|Unusable|UnusableReason"
)
SCREENING_HEADER = (
    "DeidentID|RecID|VisitDt|ConsentDt|PtEligible|Weight_kg|Height_cm|BMI|"
    "BMIPercentile|Hba1c_POC|Age|Gender|Ethnicity|Race|Race_MoreThanOneWriteIn|"
    "T1DBioFam|T1DBioFamParent|T1DBioFamSibling|T1DBioFamSiblingTwin|T1DBioFamUnk|"
    "PreExistCond1|PreExistCond2|PreExistCond3|Med1|Med2|Med3|Sensor_Location|"
    "CGMLotNumber|PtIneligReason"
)
LAB_HEADER = (
    "DeidentID|RecID|AntibodyTestDt|IAAValue|IAAStatus|IA2Value|IA2Status|"
    "GAD65Value|GAD65Status|ZnT8Value|ZnT8Status|Hba1cTestDt|Hba1cValue"
)


def _write(raw: Path, filename: str, header: str, rows: list[str]) -> None:
    """Write one pipe-delimited table with Windows line ends, as the source does."""
    path = raw / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\r\n".join([header, *rows]) + "\r\n", encoding="ascii")


def _stamp(time: pd.Timestamp) -> str:
    """A time the way the source writes it: ``3/9/2001 1:07:42 PM``."""
    half = "AM" if time.hour < 12 else "PM"
    return (
        f"{time.month}/{time.day}/{time.year} "
        f"{time.hour % 12 or 12}:{time:%M:%S} {half}"
    )


def _cgm_rows(
    participant: int,
    upload: int,
    start: str,
    values: list[float],
    record_type: str = "CGM",
    units: str = "mg/dL",
    unusable: str = "False",
) -> list[str]:
    """Readings every 5 minutes from ``start``. The source leaves the last field off."""
    times = pd.date_range(start, periods=len(values), freq="5min")
    return [
        f"{participant}|{upload * 10000 + i}|{upload}|{_stamp(time)}|{record_type}|"
        f"{value:.2f}|{units}|{i + 5}|{unusable}"
        for i, (time, value) in enumerate(zip(times, values))
    ]


def _visit(participant: int, date: str = "3/9/2001", **given) -> str:
    """A screening row for a first visit; ``given`` replaces single fields."""
    fields = {
        "DeidentID": participant,
        "RecID": participant * 10,
        "VisitDt": date,
        "ConsentDt": date,
        "PtEligible": "Yes",
        "Weight_kg": 17.3,
        "Height_cm": 104.2,
        "BMI": 15.9,
        "BMIPercentile": 58,
        "Hba1c_POC": 5.2,
        "Age": 4,
        "Gender": "Female",
        "Ethnicity": "Not Hispanic or Latino",
        "Race": "White",
        "Race_MoreThanOneWriteIn": ".",
        "T1DBioFam": "No",
        "T1DBioFamParent": ".",
        "T1DBioFamSibling": ".",
        "T1DBioFamSiblingTwin": "NA",
        "T1DBioFamUnk": ".",
        "PreExistCond1": "NA",
        "PreExistCond2": "NA",
        "PreExistCond3": "NA",
        "Med1": "NA",
        "Med2": "NA",
        "Med3": "NA",
        "Sensor_Location": "Left Upper Buttock",
        "CGMLotNumber": GOOD_LOT,
        "PtIneligReason": ".",
        **given,
    }
    return "|".join(str(fields[name]) for name in SCREENING_HEADER.split("|"))


def _second_visit(participant: int, date: str, lot: int = GOOD_LOT) -> str:
    """A screening row for a second wear: the source leaves the demographics empty."""
    blank = dict.fromkeys(
        [
            "BMI",
            "BMIPercentile",
            "Age",
            "Gender",
            "Ethnicity",
            "Race",
            "Race_MoreThanOneWriteIn",
            "T1DBioFam",
            "T1DBioFamParent",
            "T1DBioFamSibling",
            "T1DBioFamSiblingTwin",
            "T1DBioFamUnk",
            "PreExistCond1",
            "PreExistCond2",
            "PreExistCond3",
            "Med1",
            "Med2",
            "Med3",
            "PtIneligReason",
        ],
        "",
    )
    return _visit(
        participant,
        date,
        RecID=participant * 10 + 1,
        Weight_kg=18.8,
        Height_cm=108.9,
        CGMLotNumber=lot,
        **blank,
    )


def _screen_failure(participant: int) -> str:
    """A screening row for a child who was not enrolled."""
    missing = dict.fromkeys(
        ["BMI", "BMIPercentile", "Gender", "Ethnicity", "Race", "T1DBioFam"], "."
    )
    missing |= dict.fromkeys(["Weight_kg", "Height_cm", "Hba1c_POC", "Age"], "")
    return _visit(
        participant,
        PtEligible="No",
        Sensor_Location=".",
        CGMLotNumber=".",
        PtIneligReason="BMI above 90%",
        **missing,
    )


def _lab(participant: int, hba1c: float | str = 5.1, **status: str) -> str:
    """A laboratory row; ``status`` replaces single antibody results."""
    fields = {
        "DeidentID": participant,
        "RecID": participant * 10,
        "AntibodyTestDt": "3/9/2001",
        "IAAValue": 0.002,
        "IAAStatus": "Negative",
        "IA2Value": 0.0,
        "IA2Status": "Negative",
        "GAD65Value": 0.0,
        "GAD65Status": "Negative",
        "ZnT8Value": 0.003,
        "ZnT8Status": "Negative",
        "Hba1cTestDt": "3/9/2001",
        "Hba1cValue": hba1c,
        **status,
    }
    return "|".join(str(fields[name]) for name in LAB_HEADER.split("|"))


def _write_release(
    raw: Path,
    cgm: list[str],
    visits: list[str] | None = None,
    labs: list[str] | None = None,
) -> None:
    """Write the three tables. By default every participant has one good visit."""
    participants = sorted({int(row.split("|")[0]) for row in cgm})
    if visits is None:
        visits = [_visit(participant) for participant in participants]
    if labs is None:
        labs = [_lab(participant) for participant in participants]
    _write(raw, CGM_FILENAME, CGM_HEADER, cgm)
    _write(raw, SCREENING_FILENAME, SCREENING_HEADER, [*visits, _screen_failure(900)])
    _write(raw, LAB_FILENAME, LAB_HEADER, labs)


def _enough(participant: int, upload: int, start: str = "3/9/2001 18:00:07"):
    return _cgm_rows(participant, upload, start, [100.0] * ENOUGH)


# ---------------------------------------------------------------- reading the files


def test_load_raw_cgm_groups_readings_by_participant(tmp_path: Path):
    _write_release(tmp_path, _enough(101, 601) + _enough(125, 602))

    raw = load_raw_cgm(tmp_path)

    assert {pid: len(df) for pid, df in raw.items()} == {
        "dub_101": ENOUGH,
        "dub_125": ENOUGH,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [("record_type", "Calibration"), ("units", "mmol/L"), ("unusable", "True")],
)
def test_rows_the_release_does_not_have_raise(tmp_path: Path, field: str, value: str):
    """The release has only usable sensor readings in mg/dL."""
    odd = _cgm_rows(101, 601, "3/13/2001 18:00:07", [104.0], **{field: value})
    _write_release(tmp_path, _enough(101, 601) + odd)

    with pytest.raises(ValueError, match=rf"{CGM_FILENAME}.*{value}"):
        load_raw_cgm(tmp_path)


def test_missing_column_names_the_file(tmp_path: Path):
    _write_release(tmp_path, _enough(101, 601))
    header = SCREENING_HEADER.replace("|CGMLotNumber", "")
    _write(tmp_path, SCREENING_FILENAME, header, [])

    with pytest.raises(ValueError, match=rf"{SCREENING_FILENAME}.*CGMLotNumber"):
        load_raw_cgm(tmp_path)


def test_readings_before_the_first_visit_raise(tmp_path: Path):
    """A wear that starts before the participant was seen can't be given a lot."""
    _write_release(tmp_path, _enough(101, 601, start="3/1/2001 18:00:07"))

    with pytest.raises(ValueError, match="101"):
        load_raw_cgm(tmp_path)


# ------------------------------------------------------------ the paper's exclusions


def test_readings_from_the_excluded_lot_are_dropped(tmp_path: Path):
    """A second wear with another lot is kept; the first is not."""
    _write_release(
        tmp_path,
        _cgm_rows(101, 601, "3/9/2001 18:00:07", [130.0] * ENOUGH)
        + _cgm_rows(101, 655, "9/20/2001 18:00:07", [95.0] * ENOUGH),
        visits=[
            _visit(101, CGMLotNumber=EXCLUDED_CGM_LOT),
            _second_visit(101, "9/20/2001"),
        ],
    )

    readings, excluded = select_cohort(tmp_path)

    assert excluded == {}
    assert set(readings["dub_101"]["ParentRDeviceUploadsID"]) == {655}
    assert set(readings["dub_101"]["Value"]) == {95.0}


def test_a_lot_belongs_to_the_wear_it_was_recorded_for(tmp_path: Path):
    """The excluded lot on the second wear leaves the first wear in."""
    _write_release(
        tmp_path,
        _enough(101, 601) + _enough(101, 655, start="9/20/2001 18:00:07"),
        visits=[_visit(101), _second_visit(101, "9/20/2001", lot=EXCLUDED_CGM_LOT)],
    )

    assert set(load_raw_cgm(tmp_path)["dub_101"]["ParentRDeviceUploadsID"]) == {601}


def test_a_second_upload_of_one_wear_has_the_same_lot(tmp_path: Path):
    """A wear can be in two uploads, with one visit and so one lot number."""
    _write_release(
        tmp_path,
        _enough(101, 601)
        + _enough(102, 602)
        + _enough(102, 603, start="3/14/2001 18:00:07"),
        visits=[_visit(101), _visit(102, CGMLotNumber=EXCLUDED_CGM_LOT)],
    )

    readings, excluded = select_cohort(tmp_path)

    assert list(readings) == ["dub_101"]
    assert set(excluded) == {102}


def test_the_wear_the_paper_left_out_is_dropped(tmp_path: Path):
    _write_release(
        tmp_path,
        _enough(101, EXCLUDED_UPLOAD) + _enough(101, 655, start="9/20/2001 18:00:07"),
        visits=[_visit(101), _second_visit(101, "9/20/2001")],
    )

    assert set(load_raw_cgm(tmp_path)["dub_101"]["ParentRDeviceUploadsID"]) == {655}


def test_participants_with_too_little_usable_data_are_excluded(tmp_path: Path):
    """Under 72 hours, or under 24 hours between 10 pm and 6 am."""
    one_short = 72 * 12 - 1
    # Sixteen hours a day from 6 am for six days: 96 hours, none of them at night
    by_day = [
        row
        for day in range(10, 16)
        for row in _cgm_rows(103, 603, f"3/{day}/2001 06:00:07", [100.0] * 192)
    ]
    _write_release(
        tmp_path,
        _enough(101, 601)
        + _cgm_rows(102, 602, "3/9/2001 18:00:07", [100.0] * one_short)
        + by_day
        # Every reading of this participant is from the excluded lot
        + _enough(104, 604),
        visits=[
            _visit(101),
            _visit(102),
            _visit(103),
            _visit(104, CGMLotNumber=EXCLUDED_CGM_LOT),
        ],
    )

    readings, excluded = select_cohort(tmp_path)

    assert list(readings) == ["dub_101"]
    assert set(excluded) == {102, 103, 104}
    assert all("72 hours" in reason for reason in excluded.values())


def test_exactly_the_minimum_is_enough(tmp_path: Path):
    """72 hours with 24 of them at night: the paper's lowest values."""
    # Three nights from 10 pm to 6 am, then three days from 6 am to 10 pm
    three_nights = [
        row
        for day in range(9, 12)
        for row in _cgm_rows(101, 601, f"3/{day}/2001 22:00:07", [100.0] * 96)
    ]
    by_day = [
        row
        for day in range(12, 15)
        for row in _cgm_rows(101, 601, f"3/{day}/2001 06:00:07", [100.0] * 192)
    ]
    _write_release(tmp_path, three_nights + by_day)

    readings, excluded = select_cohort(tmp_path)

    assert len(three_nights) == 24 * 12 and len(three_nights + by_day) == 72 * 12
    assert excluded == {}
    assert len(readings["dub_101"]) == 72 * 12


def test_participants_outside_the_healthy_cohort_are_excluded(tmp_path: Path):
    """A laboratory HbA1c of 5.7% or more, or any positive islet autoantibody."""
    cgm = [row for p in range(101, 107) for row in _enough(p, 500 + p)]
    _write_release(
        tmp_path,
        cgm,
        labs=[
            _lab(101, hba1c=5.6),
            _lab(102, hba1c=5.7),
            _lab(103, IAAStatus="Positive"),
            _lab(104, ZnT8Status="positive"),
            _lab(105, GAD65Status="Positive", IA2Status="Positive"),
            # The source writes one status in lower case
            _lab(106, IA2Status="negative"),
        ],
    )

    readings, excluded = select_cohort(tmp_path)

    assert list(readings) == ["dub_101", "dub_106"]
    assert "HbA1c" in excluded[102]
    assert all("autoantibod" in excluded[p] for p in (103, 104, 105))


@pytest.mark.parametrize(
    "labs",
    [
        [_lab(101)],
        [_lab(101), _lab(102, hba1c="")],
        [_lab(101), _lab(102, IAAStatus="Borderline")],
        [_lab(101), _lab(102, GAD65Status="")],
    ],
)
def test_incomplete_laboratory_results_raise(tmp_path: Path, labs: list[str]):
    """Nobody is called normoglycemic, or left out, on a result the file lacks."""
    _write_release(tmp_path, _enough(101, 601) + _enough(102, 602), labs=labs)

    with pytest.raises(ValueError, match=rf"{LAB_FILENAME}.*102"):
        load_raw_cgm(tmp_path)


# ------------------------------------------------------------------------ cleaning


def test_timestamps_are_read_with_am_and_pm(tmp_path: Path):
    """12 AM is midnight and 12 PM is noon."""
    late = _cgm_rows(101, 601, "3/14/2001 23:52:19", [111.0, 112.0, 113.0])
    noon = _cgm_rows(101, 601, "3/15/2001 12:02:19", [114.0])
    _write_release(tmp_path, _enough(101, 601) + late + noon)

    out = clean_participant_data(load_raw_cgm(tmp_path)["dub_101"], "dub_101")

    assert out.index.name == "datetime"
    assert out.index.is_monotonic_increasing
    assert list(out.index[-4:]) == [
        pd.Timestamp("2001-03-14 23:52:19"),
        pd.Timestamp("2001-03-14 23:57:19"),
        pd.Timestamp("2001-03-15 00:02:19"),
        pd.Timestamp("2001-03-15 12:02:19"),
    ]
    assert (out["patient_id"] == "dub_101").all()


def test_glucose_is_converted_and_out_of_range_codes_become_missing(tmp_path: Path):
    tail = _cgm_rows(101, 601, "3/14/2001 08:00:07", [39, 40, 90, 400, 401])
    _write_release(tmp_path, _enough(101, 601) + tail)

    out = clean_participant_data(load_raw_cgm(tmp_path)["dub_101"], "dub_101")

    last = out["bg_mM"].iloc[-5:]
    assert last.isna().tolist() == [True, False, False, False, True]
    assert last.iloc[1] == pytest.approx(40 / 18.01559)
    assert last.iloc[2] == pytest.approx(90 / 18.01559)
    assert last.iloc[3] == pytest.approx(400 / 18.01559)


def test_readings_that_share_a_five_minute_step_are_averaged(tmp_path: Path):
    # A second reading in the last step, written before the others
    extra = _cgm_rows(101, 601, "3/13/2001 17:56:30", [130.0])
    _write_release(tmp_path, extra + _enough(101, 601))

    out = process_participant(load_raw_cgm(tmp_path)["dub_101"], "dub_101", {})

    assert out.index[0] == pd.Timestamp("2001-03-09 18:00:00")
    assert out.index[-1] == pd.Timestamp("2001-03-13 17:55:00")
    assert pd.infer_freq(pd.DatetimeIndex(out.index)) == "5min"
    assert out["bg_mM"].iloc[-2] == pytest.approx(100 / 18.01559)
    assert out["bg_mM"].iloc[-1] == pytest.approx(115 / 18.01559)


def test_two_wears_stay_in_one_series(tmp_path: Path):
    """Glucose is missing between a first wear and a second one months later."""
    _write_release(
        tmp_path,
        _enough(101, 601) + _enough(101, 655, start="9/20/2001 18:00:07"),
        visits=[_visit(101), _second_visit(101, "9/20/2001")],
    )

    out = process_participant(
        load_raw_cgm(tmp_path)["dub_101"], "dub_101", {"age_years": 4.0}
    )

    assert pd.infer_freq(pd.DatetimeIndex(out.index)) == "5min"
    assert out["bg_mM"].notna().sum() == 2 * ENOUGH
    between = out.loc["2001-03-13 18:00":"2001-09-20 17:55", "bg_mM"]
    assert len(between) == 191 * 288 and between.isna().all()
    assert (out["age_years"] == 4.0).all()


# -------------------------------------------------------------------- demographics


def test_load_demographics(tmp_path: Path):
    _write_release(
        tmp_path,
        _enough(101, 601) + _enough(102, 602),
        visits=[
            _visit(101, Age=2, Gender="Male", BMI=16.4),
            # The second visit has a weight and a height, and no demographics
            _second_visit(101, "9/20/2001"),
            _visit(
                102,
                Age=1,
                BMI="NA",
                BMIPercentile="NA",
                Race="More than one race",
                Ethnicity="Hispanic or Latino",
            ),
        ],
        labs=[_lab(101, hba1c=4.9), _lab(102, hba1c=5.3)],
    )

    demographics = load_demographics(tmp_path, ["dub_101", "dub_102"])

    assert list(demographics) == ["dub_101", "dub_102"]
    assert demographics["dub_101"] == {
        "age_years": 2.0,
        "sex": "Male",
        "bmi": 16.4,
        "hba1c_pct": 4.9,
        "ethnicity": "White, Not Hispanic or Latino",
        "diabetes_type": "normoglycemic",
        "device": "Dexcom G6 Pro",
    }
    second = demographics["dub_102"]
    assert second["age_years"] == 1.0
    assert second["sex"] == "Female"
    assert second["hba1c_pct"] == 5.3
    assert second["ethnicity"] == "More than one race, Hispanic or Latino"
    # The source gives no BMI for a one-year-old
    assert pd.isna(second["bmi"])


def test_demographics_for_an_unknown_participant_raise(tmp_path: Path):
    _write_release(tmp_path, _enough(101, 601))

    with pytest.raises(ValueError, match="dub_102"):
        load_demographics(tmp_path, ["dub_101", "dub_102"])


# -------------------------------------------------------------------------- loader


def _loader_with_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cm = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(dubose_module, "get_cache_manager", lambda: cm)
    return cm.get_absolute_path_by_type("dubose_2022", "raw")


def test_missing_raw_file_gives_download_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_with_cache(tmp_path, monkeypatch)
    _write_release(raw, _enough(101, 601))
    (raw / LAB_FILENAME).unlink()

    with pytest.raises(RuntimeError, match="public.jaeb.org/dataset/593"):
        DuBose2022DataLoader(use_cached=False)


def test_no_participant_left_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An empty result is never cached."""
    raw = _loader_with_cache(tmp_path, monkeypatch)
    _write_release(raw, _cgm_rows(101, 601, "3/9/2001 18:00:07", [100.0] * 12))

    with pytest.raises(ValueError, match="No participant"):
        DuBose2022DataLoader(use_cached=False)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_with_cache(tmp_path, monkeypatch)
    rising = [90.0 + i % 40 for i in range(ENOUGH)]
    _write_release(
        raw,
        _cgm_rows(101, 601, "3/9/2001 18:00:07", rising)
        + _cgm_rows(102, 602, "4/2/2001 18:00:07", [39.0] + [100.0] * (ENOUGH - 1))
        + _enough(103, 603),
        visits=[
            _visit(101, Age=2, Gender="Male"),
            _visit(102, "4/2/2001", Age=6, BMI=14.7),
            _visit(103),
        ],
        labs=[_lab(101), _lab(102, hba1c=4.8), _lab(103, IAAStatus="Positive")],
    )

    loader = DuBose2022DataLoader(use_cached=False)
    cached = DuBose2022DataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"dub_101", "dub_102"}
        first, second = (
            source.processed_data["dub_101"],
            source.processed_data["dub_102"],
        )
        for df in (first, second):
            assert df.index.name == "datetime"
            assert pd.infer_freq(pd.DatetimeIndex(df.index)) == "5min"
            assert df["cob"].isna().all() and df["iob"].isna().all()
        assert first.index[0] == pd.Timestamp("2001-03-09 18:00:00")
        assert second.index[0] == pd.Timestamp("2001-04-02 18:00:00")
        assert first["bg_mM"].notna().sum() == ENOUGH
        assert first["bg_mM"].iloc[0] == pytest.approx(90 / 18.01559)
        assert first["bg_mM"].iloc[39] == pytest.approx(129 / 18.01559)
        # The out-of-range code 39 is not a reading
        assert second["bg_mM"].notna().sum() == ENOUGH - 1
        demographics = source.patient_demographics
        assert demographics["sex"].to_dict() == {"dub_101": "M", "dub_102": "F"}
        assert (demographics["diabetes_type"] == "normoglycemic").all()
        assert set(demographics["ethnicity"]) == {"White, Not Hispanic or Latino"}
        # Age, BMI, HbA1c and the sensor are time-varying fields
        attributes = source.patient_attributes.set_index(["patient_id", "field"])
        assert attributes.loc[("dub_101", "age_years"), "value"] == 2.0
        assert attributes.loc[("dub_102", "age_years"), "value"] == 6.0
        assert attributes.loc[("dub_102", "bmi"), "value"] == 14.7
        assert attributes.loc[("dub_102", "hba1c_pct"), "value"] == 4.8
        assert attributes.loc[("dub_102", "device"), "value"] == "Dexcom G6 Pro"
