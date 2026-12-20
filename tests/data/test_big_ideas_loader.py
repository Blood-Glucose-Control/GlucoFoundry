# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the BIG IDEAs loader, using small synthetic files shaped like the source."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.dataset_configs import get_dataset_config
from src.data.diabetes_datasets.big_ideas import big_ideas as big_ideas_module
from src.data.diabetes_datasets.big_ideas.big_ideas import BigIdeasDataLoader
from src.data.diabetes_datasets.big_ideas.data_cleaner import (
    clean_participant_data,
    diabetes_type_from_hba1c,
    load_demographics,
    read_dexcom_csv,
    read_food_log,
)

START = pd.Timestamp("2020-02-13 17:23:32")  # nearest 5-minute mark: 17:25
FOOD_COLUMNS = (
    "date,time,time_begin,time_end,logged_food,amount,unit,searched_food,"
    "calorie,total_carb,dietary_fiber,sugar,protein,total_fat"
)


def _write_dexcom(path: Path, values: list[float], start: pd.Timestamp = START) -> None:
    """A Dexcom Clarity export: metadata and alert rows, then the readings."""
    lines = [
        "Index,Timestamp (YYYY-MM-DDThh:mm:ss),Event Type,Event Subtype,Patient Info,"
        "Device Info,Source Device ID,Glucose Value (mg/dL),Insulin Value (u),"
        "Carb Value (grams),Duration (hh:mm:ss),"
        "Glucose Rate of Change (mg/dL/min),Transmitter Time (Long Integer)",
        "1,,FirstName,,2019,,,,,,,,",
        "2,,Alert,High,,,iPhone G6,200.0,,,,,",
    ]
    for i, value in enumerate(values):
        time = start + pd.Timedelta(minutes=5 * i)
        lines.append(f"{i + 3},{time},EGV,,,,iPhone G6,{value},,,,,{i}")
    lines.append(f"99,{start},Exercise,Light,,,iPhone G6,,,,00:30:00,,")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _food_row(time: pd.Timestamp, carbs: float, time_begin: str | None = None) -> str:
    begin = str(time) if time_begin is None else time_begin
    return f"{time.date()},{time.time()},{begin},,Food,1,cup,Food,100,{carbs},1,2,3,4"


def _write_food(path: Path, rows: list[str], header: str = FOOD_COLUMNS) -> None:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def test_only_glucose_readings_are_kept(tmp_path: Path):
    _write_dexcom(tmp_path / "d.csv", [61, 59])

    glucose = read_dexcom_csv(tmp_path / "d.csv")

    assert glucose.tolist() == [61, 59]
    assert glucose.index[0] == START


@pytest.mark.parametrize("time_column", ["time", "time_of_day"])
def test_food_log_time_column_names(tmp_path: Path, time_column: str):
    meal = pd.Timestamp("2020-02-13 18:00")
    header = FOOD_COLUMNS.replace("date,time,", f"date,{time_column},")
    # One source row has no time_begin; date and time are always present
    _write_food(
        tmp_path / "f.csv",
        [_food_row(meal, 85), _food_row(meal, 5, time_begin="")],
        header,
    )

    carbs = read_food_log(tmp_path / "f.csv")

    assert carbs.tolist() == [85, 5]
    assert (carbs.index == meal).all()


def test_food_log_without_a_header(tmp_path: Path):
    """Participant 003's log has no header and only 11 columns."""
    (tmp_path / "f.csv").write_text(
        "2020-02-22,10:30:00,2020-02-22 10:30:00,Nuggets,8.0,piece,Nuggets,393,19,0.1,20\n"
        "2020-02-22,14:30:00,2020-02-22 14:30:00,Gum,11.0,piece,Gum,130,33,21,0\n",
        encoding="utf-8",
    )

    carbs = read_food_log(tmp_path / "f.csv")

    assert carbs.to_dict() == {
        pd.Timestamp("2020-02-22 10:30"): 19,
        pd.Timestamp("2020-02-22 14:30"): 33,
    }


def test_food_log_time_with_a_spreadsheet_date(tmp_path: Path):
    """Two times just after midnight carry a 1900-01-01 date; ``date`` is right."""
    _write_food(
        tmp_path / "f.csv",
        ["2020-03-04,1900-01-01 00:45:00,2020-03-04 00:45:00,,Bar,2,,,124,24,2,18,4,1"],
    )

    carbs = read_food_log(tmp_path / "f.csv")

    assert carbs.to_dict() == {pd.Timestamp("2020-03-04 00:45"): 24}


def test_clean_participant_data(tmp_path: Path):
    _write_dexcom(tmp_path / "d.csv", [61 + i for i in range(12)])
    meal = pd.Timestamp("2020-02-13 17:41")
    _write_food(
        tmp_path / "f.csv",
        [
            _food_row(meal, 30),
            _food_row(meal, 12),  # two items in one meal are added up
            _food_row(START - pd.Timedelta(hours=2), 50),  # before the first reading
        ],
    )

    out = clean_participant_data(
        read_dexcom_csv(tmp_path / "d.csv"), read_food_log(tmp_path / "f.csv"), "big_1"
    )

    assert out.index.name == "datetime"
    assert pd.infer_freq(pd.DatetimeIndex(out.index)) == "5min"
    assert out["bg_mM"].iloc[0] == pytest.approx(61 / 18.01559)
    meal_bin = pd.Timestamp("2020-02-13 17:40")
    assert out.loc[meal_bin, "carbohydrate_g"] == 42
    assert out.loc[meal_bin, "msg_type"] == "ANNOUNCE_MEAL"
    others = out.drop(index=meal_bin)
    assert (others["carbohydrate_g"] == 0).all()
    assert (others["msg_type"] == "").all()


def test_food_log_that_never_overlaps_the_cgm_means_unknown_carbs(tmp_path: Path):
    """Participant 015's log is dated two weeks before their CGM recording."""
    _write_dexcom(tmp_path / "d.csv", [100] * 12)
    _write_food(tmp_path / "f.csv", [_food_row(START - pd.Timedelta(days=14), 50)])

    out = clean_participant_data(
        read_dexcom_csv(tmp_path / "d.csv"), read_food_log(tmp_path / "f.csv"), "big_15"
    )

    assert out["carbohydrate_g"].isna().all()
    assert (out["msg_type"] == "").all()


@pytest.mark.parametrize(
    ("hba1c", "expected"),
    [
        (5.2, "normoglycemic"),
        (5.6, "normoglycemic"),
        (5.7, "prediabetes"),
        (6.4, "prediabetes"),
        (6.5, "unknown"),
        (5.1, "unknown"),
        (float("nan"), "unknown"),
    ],
)
def test_diabetes_type_follows_the_source_groups(hba1c: float, expected: str):
    assert diabetes_type_from_hba1c(hba1c) == expected


def test_load_demographics(tmp_path: Path):
    path = tmp_path / "Demographics.csv"
    path.write_text(
        "ID,Gender,HbA1c\n13,MALE,5.7\n1,FEMALE,5.5\n", encoding="utf-8-sig"
    )

    assert load_demographics(path) == {
        "big_13": {"sex": "M", "hba1c_pct": 5.7, "diabetes_type": "prediabetes"},
        "big_1": {"sex": "F", "hba1c_pct": 5.5, "diabetes_type": "normoglycemic"},
    }


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cm = CacheManager(cache_root=str(tmp_path))
    raw = cm.get_absolute_path_by_type("big_ideas", "raw")
    for number in range(1, 17):
        folder = raw / f"{number:03d}"
        _write_dexcom(folder / f"Dexcom_{number:03d}.csv", [100 + i for i in range(24)])
        meal = START + pd.Timedelta(minutes=30)
        _write_food(folder / f"Food_Log_{number:03d}.csv", [_food_row(meal, 40)])
    (raw / "Demographics.csv").write_text(
        "ID,Gender,HbA1c\n"
        + "".join(f"{n},{'MALE' if n % 2 else 'FEMALE'},5.5\n" for n in range(1, 17)),
        encoding="utf-8",
    )
    monkeypatch.setattr(big_ideas_module, "get_cache_manager", lambda: cm)

    loader = BigIdeasDataLoader(use_cached=False)
    cached = BigIdeasDataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {f"big_{n}" for n in range(1, 17)}
        df = source.processed_data["big_2"]
        assert df["cob"].max() > 0
        assert df["iob"].isna().all()
        assert (df["hba1c_pct"] == 5.5).all()
        # These two food logs don't match the glucose, even where the dates overlap
        for patient_id in ("big_15", "big_16"):
            df = source.processed_data[patient_id]
            assert df["bg_mM"].notna().any()
            assert df["carbohydrate_g"].isna().all()
            assert df["cob"].isna().all()
            assert (df["msg_type"] == "").all()
        demographics = source.patient_demographics
        assert demographics.loc["big_2", "sex"] == "F"
        assert (demographics["diabetes_type"] == "normoglycemic").all()


def test_only_the_files_the_loader_reads_are_downloaded():
    """The full project is about 34 GB, mostly wearable signals."""
    paths = {file.path for file in get_dataset_config("big_ideas").downloads}
    expected = {"Demographics.csv"}
    for n in range(1, 17):
        expected |= {f"{n:03d}/Dexcom_{n:03d}.csv", f"{n:03d}/Food_Log_{n:03d}.csv"}
    assert paths == expected
