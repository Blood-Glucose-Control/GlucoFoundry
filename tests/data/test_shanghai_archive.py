# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the parsing the ShanghaiT1DM and ShanghaiT2DM loaders share.

They run on the ShanghaiT2DM cohort. Every file is made up.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.diabetes_datasets.shanghai_archive.tables import (
    Cohort,
    RawPeriod,
    clean_period,
    find_archive_root,
    injected_bolus_units,
    load_raw_periods,
    period_demographics,
    process_patient,
)
from src.data.diabetes_datasets.shanghai_t2dm.data_cleaner import COHORT
from tests.shanghai_archive_fixtures import (
    BASAL,
    BOLUS,
    CGM,
    DIET,
    INFUSION,
    INJECTION,
    period_table,
    summary_row,
    write_archive,
)

OTHER_COHORT = Cohort(
    dataset_name="shanghai_t2dm",
    folder="Shanghai_T1DM",
    summary_file="Shanghai_T1DM_Summary.xlsx",
    source_label="T1DM",
    diabetes_type="t1d",
)
FLAT = [97.2] * 8


def _period(name: str, table: pd.DataFrame, **summary: object) -> RawPeriod:
    return RawPeriod(name, table, pd.Series(summary_row(COHORT, **summary)))


# --- finding the archive -----------------------------------------------------


def test_archive_is_found_under_a_garbled_top_folder(tmp_path: Path):
    root = write_archive(
        tmp_path,
        COHORT,
        {"2901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT)},
    )

    assert root != tmp_path
    assert find_archive_root(tmp_path, COHORT) == root


def test_archive_is_found_without_a_top_folder(tmp_path: Path):
    tables = {"2901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT)}
    write_archive(tmp_path, COHORT, tables, top_folder=None)
    # macOS adds a folder of the same name that holds no data
    (tmp_path / "__MACOSX" / COHORT.folder).mkdir(parents=True)

    assert find_archive_root(tmp_path, COHORT) == tmp_path


def test_missing_archive_names_what_to_unzip(tmp_path: Path):
    # The other cohort alone is not enough
    write_archive(
        tmp_path,
        OTHER_COHORT,
        {"1901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT)},
    )

    with pytest.raises(FileNotFoundError, match="Shanghai_T2DM_Summary.xlsx"):
        find_archive_root(tmp_path, COHORT)


def test_two_copies_of_the_archive_raise(tmp_path: Path):
    tables = {"2901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT)}
    write_archive(tmp_path, COHORT, tables, top_folder="first")
    write_archive(tmp_path, COHORT, tables, top_folder="second")

    with pytest.raises(ValueError, match="More than one copy"):
        find_archive_root(tmp_path, COHORT)


# --- reading the tables ------------------------------------------------------


def test_periods_are_grouped_by_patient_and_only_this_cohort_is_read(tmp_path: Path):
    root = write_archive(
        tmp_path,
        COHORT,
        {
            "2901_0_20190210.xlsx": period_table("2019-02-10 09:58", FLAT),
            # Most of the source tables are .xls
            "2901_1_20190203.xls": period_table("2019-02-03 10:07", FLAT),
            "2902_0_20190301.xls": period_table("2019-03-01 08:00", FLAT),
        },
    )
    write_archive(
        tmp_path,
        OTHER_COHORT,
        {"1901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT)},
    )
    # Left behind by Office and macOS in the source archives
    (root / COHORT.folder / "~$2901_0_20190210.xlsx").write_bytes(b"lock")
    (root / COHORT.folder / "._2902_0_20190301.xls").write_bytes(b"fork")
    (root / COHORT.folder / ".DS_Store").write_bytes(b"store")

    periods = load_raw_periods(tmp_path, COHORT)

    assert {pid: [p.name for p in found] for pid, found in periods.items()} == {
        "sht_2901": ["2901_0_20190210", "2901_1_20190203"],
        "sht_2902": ["2902_0_20190301"],
    }
    first = periods["sht_2901"][0]
    assert len(first.table) == len(FLAT)
    assert first.summary["Age (years)"] == 61


def test_table_without_a_summary_row_raises(tmp_path: Path):
    root = write_archive(
        tmp_path,
        COHORT,
        {"2901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT)},
    )
    period_table("2019-03-01 08:00", FLAT).to_excel(
        root / COHORT.folder / "2902_0_20190301.xlsx", index=False
    )

    with pytest.raises(
        ValueError, match=r"without a summary row: \['2902_0_20190301'\]"
    ):
        load_raw_periods(tmp_path, COHORT)


def test_summary_row_without_a_table_raises(tmp_path: Path):
    root = write_archive(
        tmp_path,
        COHORT,
        {
            "2901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT),
            "2902_0_20190301.xlsx": period_table("2019-03-01 08:00", FLAT),
        },
    )
    (root / COHORT.folder / "2902_0_20190301.xlsx").unlink()

    with pytest.raises(
        ValueError, match=r"rows without a table: \['2902_0_20190301'\]"
    ):
        load_raw_periods(tmp_path, COHORT)


def test_summary_of_another_diabetes_type_raises(tmp_path: Path):
    write_archive(
        tmp_path,
        COHORT,
        {"2901_0_20190203.xlsx": period_table("2019-02-03 10:07", FLAT)},
        summaries={"2901_0_20190203": {"Type of Diabetes": "T1DM"}},
    )

    with pytest.raises(ValueError, match="expected only 'T2DM'"):
        load_raw_periods(tmp_path, COHORT)


# --- one period table --------------------------------------------------------


def test_glucose_is_converted_from_mg_dl_without_rounding():
    table = period_table("2019-02-03 10:07", [97.2, 153.0, None, 39.6])

    cleaned = clean_period(table, "sht_2901", "2901_0_20190203")

    assert cleaned.index.name == "datetime"
    assert cleaned.index[0] == pd.Timestamp("2019-02-03 10:07")
    assert (cleaned["patient_id"] == "sht_2901").all()
    np.testing.assert_array_equal(
        cleaned["bg_mM"].to_numpy(),
        np.array([97.2, 153.0, np.nan, 39.6]) / 18.01559,
    )


def test_glucose_header_without_a_unit_is_read_as_mg_dl():
    table = period_table("2019-02-03 10:07", [97.2, 153.0], headers={CGM: "CGM "})

    cleaned = clean_period(table, "sht_2901", "2901_0_20190203")

    assert cleaned["bg_mM"].iloc[1] == 153.0 / 18.01559


def test_glucose_header_in_another_unit_raises():
    table = period_table("2019-02-03 10:07", FLAT, headers={CGM: "CGM (mmol / L)"})

    with pytest.raises(ValueError, match="is not in mg/dL"):
        clean_period(table, "sht_2901", "2901_0_20190203")


def test_glucose_values_on_the_mmol_scale_raise():
    table = period_table("2019-02-03 10:07", [5.4, 8.5, 27.8], headers={CGM: "CGM "})

    with pytest.raises(ValueError, match="2901_0_20190203: no glucose above 30"):
        clean_period(table, "sht_2901", "2901_0_20190203")


def test_pump_boluses_and_bolus_injections_become_dose_units():
    table = period_table(
        "2019-02-03 10:07",
        [97.2] * 7,
        {
            # Text in this column is a note, or a tablet in the wrong column
            BOLUS: {
                0: 4.5,
                1: "temporarily suspend insulin delivery",
                3: "acarbose 50 mg",
                5: 2,
            },
            INJECTION: {
                2: "Novolin R, 6 IU",
                3: "insulin degludec, 14 IU",
                4: "insulin detemir, 6 IU; Novolin R, 8 IU",
                5: "insulin glulisine, 3 IU",
            },
            # Not loaded: a rate with no end, and an infusion with no duration
            BASAL: {0: 0.6, 6: "temporarily suspend insulin delivery"},
            INFUSION: {6: "500ml 0.9% sodium chloride, 12 IU Novolin R"},
        },
    )

    cleaned = clean_period(table, "sht_2901", "2901_0_20190203")

    doses = cleaned["dose_units"].tolist()
    assert doses[:6] == [4.5, 0.0, 6.0, 0.0, 8.0, 5.0]
    # No pump bolus and no injection on the row
    assert np.isnan(doses[6])
    assert set(cleaned.columns) == {"patient_id", "bg_mM", "dose_units", "msg_type"}


def test_unreadable_pump_bolus_raises():
    table = period_table("2019-02-03 10:07", FLAT, {BOLUS: {3: "about 4"}})

    with pytest.raises(ValueError, match="2901_0_20190203: can't read the pump bolus"):
        clean_period(table, "sht_2901", "2901_0_20190203")


@pytest.mark.parametrize(
    ("cell", "units"),
    [
        ("Novolin R, 6 IU", 6.0),
        ("Humulin R, 4.5 IU", 4.5),
        ("Gansulin R, 10 IU", 10.0),
        ("insulin aspart, 7 IU", 7.0),
        ("insulin glulisine, 5 IU", 5.0),
        ("  Novolin R,  6  IU ", 6.0),
        # Long-acting
        ("insulin glargine, 12 IU", 0.0),
        ("insulin\xa0glargine, 12 IU", 0.0),
        ("insulin glarigine, 12 IU", 0.0),
        ("insulin detemir, 9 IU", 0.0),
        ("insulin degludec, 14 IU", 0.0),
        # Premixed: the name ends in a number, and the comma can be missing
        ("Novolin 30R, 12 IU", 0.0),
        ("Novolin 50R, 12 IU", 0.0),
        ("Gansulin 40R, 6 IU", 0.0),
        ("Humulin 70/30  22 IU", 0.0),
        ("insulin aspart 70/30, 16 IU", 0.0),
        ("SciLin M30, 8 IU", 0.0),
        # Two insulins in one cell
        ("Humulin R, 4 IU, insulin degludec, 10 IU", 4.0),
        ("insulin glargine, 12 IU, Humulin 70/30, 10 IU", 0.0),
        ("Novolin R, 4 IU; insulin aspart, 3 IU", 7.0),
    ],
)
def test_injected_bolus_units(cell: str, units: float):
    assert injected_bolus_units(cell, "2901_0_20190203") == units


@pytest.mark.parametrize(
    "cell",
    [
        "Fiasp, 6 IU",
        "Novolin R",
        "Novolin R, 6",
        "6 IU",
        "Novolin R, 6 IU and more",
        "",
    ],
)
def test_injection_that_does_not_parse_raises(cell: str):
    with pytest.raises(ValueError, match="2901_0_20190203: can't read the injection"):
        injected_bolus_units(cell, "2901_0_20190203")


def test_rows_with_dietary_intake_are_marked_as_meals():
    table = period_table(
        "2019-02-03 10:07",
        [97.2] * 5,
        {DIET: {1: "Rice 120 g\nTofu 60 g", 3: "data not available", 4: "  "}},
        # Three source tables name the Chinese column differently
        headers={"饮食": "进食量"},
    )

    cleaned = clean_period(table, "sht_2901", "2901_0_20190203")

    assert cleaned["msg_type"].tolist() == [
        "",
        "ANNOUNCE_MEAL",
        "",
        "ANNOUNCE_MEAL",
        "",
    ]


def test_pump_headers_without_units_are_read():
    table = period_table(
        "2019-02-03 10:07",
        FLAT,
        {BOLUS: {2: 3.0}},
        headers={
            BOLUS: "CSII - bolus insulin ",
            BASAL: "胰岛素泵基础量 (Novolin R, IU / H)",
        },
    )

    assert (
        clean_period(table, "sht_2901", "2901_0_20190203")["dose_units"].iloc[2] == 3.0
    )


def test_missing_column_names_the_table():
    table = period_table("2019-02-03 10:07", FLAT).drop(columns=[INJECTION])

    with pytest.raises(
        ValueError, match=r"2901_0_20190203: expected one column .*s\.c\."
    ):
        clean_period(table, "sht_2901", "2901_0_20190203")


def test_empty_rows_without_a_date_are_dropped():
    table = period_table(
        "2019-02-03 10:07", [97.2, 99.0, None, None], {BASAL: {3: 0.5}}
    )
    table.loc[2:, "Date"] = pd.NaT

    cleaned = clean_period(table, "sht_2901", "2901_0_20190203")

    assert len(cleaned) == 2
    assert cleaned.index.notna().all()


def test_reading_without_a_date_raises():
    table = period_table("2019-02-03 10:07", [97.2, 99.0, 100.8])
    table.loc[2, "Date"] = pd.NaT

    with pytest.raises(
        ValueError, match=r"2901_0_20190203: 1 row\(s\) hold .* no date"
    ):
        clean_period(table, "sht_2901", "2901_0_20190203")


# --- the summary sheet -------------------------------------------------------


def test_period_demographics_use_the_canonical_fields():
    row = pd.Series(
        summary_row(
            COHORT,
            **{
                "Gender (Female=1, Male=2)": 2,
                "Age (years)": 58,
                "BMI (kg/m2)": 27.25,
                "Duration of Diabetes  (years)": 0.25,
                "HbA1c (mmol/mol)": 10.93 * 7.4 - 23.5,
            },
        )
    )

    fields = period_demographics(row, COHORT)

    assert fields == {
        "sex": "M",
        "diabetes_type": "t2d",
        "age_years": 58.0,
        "bmi": 27.25,
        "diabetes_duration_years": 0.25,
        "hba1c_pct": pytest.approx(7.4, abs=1e-12),
        "device": "FreeStyle Libre H",
    }


def test_period_demographics_read_the_other_sheet_s_headers_and_missing_hba1c():
    row = summary_row(COHORT, **{"HbA1c (mmol/mol)": "/"})
    # The two summary sheets differ in case and spacing here
    row["Duration of diabetes (years)"] = row.pop("Duration of Diabetes  (years)")

    fields = period_demographics(pd.Series(row), COHORT)

    assert fields["diabetes_duration_years"] == 9.0
    assert np.isnan(fields["hba1c_pct"])  # type: ignore[arg-type]


def test_unknown_gender_code_raises():
    row = pd.Series(summary_row(COHORT, **{"Gender (Female=1, Male=2)": 3}))

    with pytest.raises(ValueError, match="unknown gender code"):
        period_demographics(row, COHORT)


# --- one patient -------------------------------------------------------------


def test_periods_are_joined_in_time_order_on_a_15_minute_grid():
    # Period 1 comes before period 0, as for two patients in the source
    later = _period(
        "2901_0_20190205",
        period_table("2019-02-05 09:58", [120.6, 122.4, 124.2, 126.0]),
        **{"Age (years)": 62, "BMI (kg/m2)": 23.0, "HbA1c (mmol/mol)": "/"},
    )
    earlier = _period(
        "2901_1_20190203",
        period_table(
            "2019-02-03 10:07",
            [97.2, 99.0, 100.8, 102.6],
            {BOLUS: {1: 6.0}, DIET: {1: "Noodles 150 g"}},
        ),
    )

    frame = process_patient("sht_2901", [later, earlier], COHORT)

    assert frame.index.name == "datetime"
    assert pd.infer_freq(pd.DatetimeIndex(frame.index)) == "15min"
    # Each reading moves to the nearest quarter hour
    assert frame.index[0] == pd.Timestamp("2019-02-03 10:00")
    assert frame.index[-1] == pd.Timestamp("2019-02-05 10:45")
    assert (frame["patient_id"] == "sht_2901").all()

    first = frame.loc["2019-02-03 10:00":"2019-02-03 10:45"]
    between = frame.loc["2019-02-03 11:00":"2019-02-05 09:45"]
    second = frame.loc["2019-02-05 10:00":]
    np.testing.assert_allclose(
        first["bg_mM"], np.array([97.2, 99.0, 100.8, 102.6]) / 18.01559, rtol=1e-12
    )
    np.testing.assert_allclose(
        second["bg_mM"], np.array([120.6, 122.4, 124.2, 126.0]) / 18.01559, rtol=1e-12
    )
    assert frame["bg_mM"].notna().sum() == 8

    # Insulin and the meal stay in their period
    assert first["dose_units"].tolist() == [0.0, 6.0, 0.0, 0.0]
    assert first["msg_type"].tolist() == ["", "ANNOUNCE_MEAL", "", ""]
    assert first["iob"].iloc[0] == 0.0 and (first["iob"].iloc[1:] > 0).all()
    assert (second["dose_units"] == 0.0).all()
    assert (second["iob"] >= 0).all()

    # Between periods nothing was recorded
    assert len(between) > 100
    for column in ("bg_mM", "dose_units", "iob", "insulin_availability"):
        assert between[column].isna().all(), column
    for column in (
        "age_years",
        "bmi",
        "hba1c_pct",
        "diabetes_duration_years",
        "device",
    ):
        assert between[column].isna().all(), column
    assert (between["msg_type"] == "").all()
    assert between["hour_sin"].notna().all()

    # The patient's fields are on every row; a period's fields on its own rows
    assert (frame["sex"] == "F").all() and (frame["diabetes_type"] == "t2d").all()
    assert (first["age_years"] == 61.0).all() and (second["age_years"] == 62.0).all()
    assert (first["bmi"] == 24.5).all() and (second["bmi"] == 23.0).all()
    assert first["hba1c_pct"].tolist() == pytest.approx([8.2] * 4)
    assert second["hba1c_pct"].isna().all()
    assert (first["device"] == "FreeStyle Libre H").all()
    assert frame["cob"].isna().all()


def test_missed_reading_inside_a_period_leaves_a_gap_in_glucose_only():
    table = period_table("2019-02-03 10:07", [97.2, 99.0, 100.8, 102.6])
    table = table.drop(index=2)  # the sensor skipped one reading

    frame = process_patient("sht_2901", [_period("2901_0_20190203", table)], COHORT)

    assert len(frame) == 4
    assert frame["bg_mM"].isna().tolist() == [False, False, True, False]
    assert (frame["age_years"] == 61.0).all()


def test_times_a_fraction_of_a_second_early_keep_their_mark():
    # The later upload of the archive has such times where rows were filled in
    table = period_table("2019-02-03 10:07", [97.2, 99.0, 100.8, 102.6])
    table.loc[1:2, "Date"] -= pd.Timedelta(milliseconds=15)

    frame = process_patient("sht_2901", [_period("2901_0_20190203", table)], COHORT)

    assert pd.infer_freq(pd.DatetimeIndex(frame.index)) == "15min"
    assert frame["bg_mM"].notna().all() and len(frame) == 4


def test_overlapping_periods_raise():
    first = _period("2901_0_20190203", period_table("2019-02-03 10:07", FLAT))
    second = _period("2901_1_20190203", period_table("2019-02-03 11:30", FLAT))

    with pytest.raises(ValueError, match="2901_0_20190203 and 2901_1_20190203 overlap"):
        process_patient("sht_2901", [first, second], COHORT)


def test_periods_that_disagree_on_sex_raise():
    first = _period("2901_0_20190203", period_table("2019-02-03 10:07", FLAT))
    second = _period(
        "2901_1_20190210",
        period_table("2019-02-10 10:07", FLAT),
        **{"Gender (Female=1, Male=2)": 2},
    )

    with pytest.raises(ValueError, match="sht_2901: periods disagree on sex"):
        process_patient("sht_2901", [first, second], COHORT)
