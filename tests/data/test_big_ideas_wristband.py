# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the BIG IDEAs wristband signals, using small synthetic files."""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.big_ideas import big_ideas as big_ideas_module
from src.data.diabetes_datasets.big_ideas import wristband as wristband_module
from src.data.diabetes_datasets.big_ideas.big_ideas import BigIdeasDataLoader
from src.data.diabetes_datasets.big_ideas.data_cleaner import (
    PARTICIPANTS,
    clean_participant_data,
)
from src.data.diabetes_datasets.big_ideas.wristband import (
    HEART_RATE,
    REDUCED_DIRNAME,
    read_heart_rate_csv,
    reduce_heart_rate,
)
from src.data.models import RemoteFile

# The glucose recording of every synthetic participant: 24 readings, 17:25-19:20
GLUCOSE_START = pd.Timestamp("2020-02-13 17:23:32")
HR_HEADER = "datetime, hr"
NO_FOOD = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def _write_heart_rate(path: Path, start: pd.Timestamp, values: Sequence[float]) -> None:
    """A heart rate file: one row per second, as for participants 002-014."""
    rows = [f"{start + pd.Timedelta(seconds=i)},{v}" for i, v in enumerate(values)]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Like the source: the header ends with a line feed, the rows with CR LF
    path.write_bytes((HR_HEADER + "\n" + "\r\n".join(rows) + "\r\n").encode())


def _write_glucose_and_food(raw: Path) -> None:
    for number in range(1, 17):
        folder = raw / f"{number:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        rows = "".join(
            f"{i},{GLUCOSE_START + pd.Timedelta(minutes=5 * i)},EGV,{100 + i}\n"
            for i in range(24)
        )
        (folder / f"Dexcom_{number:03d}.csv").write_text(
            "Index,Timestamp (YYYY-MM-DDThh:mm:ss),Event Type,Glucose Value (mg/dL)\n"
            + rows,
            encoding="utf-8",
        )
        (folder / f"Food_Log_{number:03d}.csv").write_text(
            "date,time,total_carb\n2020-02-13,18:00:00,40\n", encoding="utf-8"
        )
    (raw / "Demographics.csv").write_text(
        "ID,Gender,HbA1c\n" + "".join(f"{n},MALE,5.5\n" for n in range(1, 17)),
        encoding="utf-8",
    )


def _write_wristband(raw: Path) -> None:
    """Ten minutes of heart rate per participant, from 17:58:00."""
    for number in PARTICIPANTS:
        _write_heart_rate(
            raw / HEART_RATE.source_path(number),
            pd.Timestamp("2020-02-13 17:58:00"),
            [60.0 + number] * 600,
        )


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CacheManager:
    """A cache holding synthetic glucose and food files, and no wristband files."""
    manager = CacheManager(cache_root=str(tmp_path))
    _write_glucose_and_food(manager.get_absolute_path_by_type("big_ideas", "raw"))
    monkeypatch.setattr(big_ideas_module, "get_cache_manager", lambda: manager)
    return manager


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[RemoteFile]:
    """Stand in for the network: record the files asked for, fetch nothing."""
    requested: list[RemoteFile] = []

    def record(files: Sequence[RemoteFile], raw_path: Path) -> None:
        requested.extend(file for file in files if not file.is_in(raw_path))

    monkeypatch.setattr(wristband_module, "download_missing_files", record)
    return requested


def test_heart_rate_is_averaged_on_the_nearest_five_minute_mark(tmp_path: Path):
    """The reduction to the 5-minute grid, on a small sample file."""
    # 10:02:30-10:07:29 is nearest to 10:05, and 10:07:30 onwards to 10:10
    values = [60.0] * 150 + [90.0] * 150 + [120.0] * 60
    _write_heart_rate(tmp_path / "hr.csv", pd.Timestamp("2020-03-01 10:02:30"), values)
    # A second session after a break: the marks in between have no value
    with open(tmp_path / "hr.csv", "ab") as out:
        out.write(b"2020-03-01 10:31:00,70.5\r\n2020-03-01 10:31:01,71.5\r\n")

    reduced = reduce_heart_rate(read_heart_rate_csv(tmp_path / "hr.csv"))

    assert reduced.to_dict() == {
        pd.Timestamp("2020-03-01 10:05"): 75.0,
        pd.Timestamp("2020-03-01 10:10"): 120.0,
        pd.Timestamp("2020-03-01 10:30"): 71.0,
    }


def test_heart_rate_file_with_times_cut_to_the_minute(tmp_path: Path):
    """Participant 001: a byte-order mark and ``M/D/YY H:MM`` on every row."""
    rows = ["2/13/20 9:02,80"] * 60 + ["2/13/20 9:03,90"] * 60 + ["2/13/20 15:29,99.5"]
    (tmp_path / "hr.csv").write_bytes(
        ("\ufeff" + HR_HEADER + "\r\n" + "\r\n".join(rows) + "\r\n").encode()
    )

    samples = read_heart_rate_csv(tmp_path / "hr.csv")
    reduced = reduce_heart_rate(samples)

    assert samples.index[0] == pd.Timestamp("2020-02-13 09:02")
    assert samples.index[-1] == pd.Timestamp("2020-02-13 15:29")
    assert reduced.to_dict() == {
        pd.Timestamp("2020-02-13 09:00"): 80.0,
        pd.Timestamp("2020-02-13 09:05"): 90.0,
        pd.Timestamp("2020-02-13 15:30"): 99.5,
    }


def test_heart_rate_time_in_another_format_is_an_error(tmp_path: Path):
    (tmp_path / "hr.csv").write_text(HR_HEADER + "\n2020-02-13T09:02:00Z,80\n")

    with pytest.raises(ValueError):
        read_heart_rate_csv(tmp_path / "hr.csv")


def test_wristband_columns_join_the_glucose_grid():
    glucose = pd.Series(
        [100.0, 110.0, 120.0],
        index=pd.date_range("2020-02-13 17:25", periods=3, freq="5min"),
    )
    wristband = pd.DataFrame(
        {"hr_bpm": [50.0, 61.5, 70.0]},
        index=pd.DatetimeIndex(
            ["2020-02-13 17:20", "2020-02-13 17:30", "2020-02-13 17:40"]
        ),
    )

    out = clean_participant_data(glucose, NO_FOOD, "big_1", wristband)

    # Marks before and after the glucose recording are dropped
    assert out.index.equals(glucose.index)
    assert out["hr_bpm"].tolist() == pytest.approx([np.nan, 61.5, np.nan], nan_ok=True)


def test_wristband_recording_outside_the_glucose_recording_is_an_error():
    glucose = pd.Series(
        [100.0, 110.0], index=pd.date_range("2020-02-13 17:25", periods=2, freq="5min")
    )
    wristband = pd.DataFrame(
        {"hr_bpm": [50.0]}, index=pd.DatetimeIndex(["2020-07-05 12:00"])
    )

    with pytest.raises(ValueError, match="big_1"):
        clean_participant_data(glucose, NO_FOOD, "big_1", wristband)


def test_without_the_option_nothing_of_the_wristband_is_downloaded_or_returned(
    cache: CacheManager, downloads: list[RemoteFile]
):
    loader = BigIdeasDataLoader(use_cached=False)

    assert downloads == []
    assert loader.processed_data is not None
    assert "hr_bpm" not in loader.processed_data["big_2"].columns
    assert not cache.get_absolute_path_by_type("big_ideas", "interim").exists()


def test_option_downloads_the_wristband_files_of_the_included_participants(
    cache: CacheManager, downloads: list[RemoteFile]
):
    # Nothing is fetched by the stand-in, so reading the first file fails
    with pytest.raises(FileNotFoundError):
        BigIdeasDataLoader(use_cached=False, heart_rate=True)

    assert [file.path for file in downloads] == ["001/HR_001.csv"]
    assert downloads[0].url == (
        "https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3/001/HR_001.csv"
    )
    # 015 and 016 are excluded from the loader, so their files are never asked for
    paths = {HEART_RATE.remote_file(n).path for n in PARTICIPANTS}
    assert paths == {f"{n:03d}/HR_{n:03d}.csv" for n in range(1, 15)}


def test_option_adds_the_signals_on_the_grid(
    cache: CacheManager, downloads: list[RemoteFile]
):
    raw = cache.get_absolute_path_by_type("big_ideas", "raw")
    _write_wristband(raw)

    loader = BigIdeasDataLoader(use_cached=False, heart_rate=True)
    plain = BigIdeasDataLoader(use_cached=False)

    assert downloads == []
    assert loader.processed_data is not None and plain.processed_data is not None
    frame = loader.processed_data["big_2"]
    assert pd.infer_freq(pd.DatetimeIndex(frame.index)) == "5min"
    # 17:58:00-18:07:59 reaches the marks 18:00, 18:05 and 18:10
    marks = pd.date_range("2020-02-13 18:00", periods=3, freq="5min")
    assert frame.loc[marks, "hr_bpm"].tolist() == [62.0, 62.0, 62.0]
    assert frame["hr_bpm"].drop(index=marks).isna().all()
    # Everything else is what the loader returns without the option
    pd.testing.assert_frame_equal(
        frame.drop(columns="hr_bpm"), plain.processed_data["big_2"]
    )


def test_raw_wristband_files_are_needed_only_once(
    cache: CacheManager, downloads: list[RemoteFile]
):
    raw = cache.get_absolute_path_by_type("big_ideas", "raw")
    interim = cache.get_absolute_path_by_type("big_ideas", "interim")
    _write_wristband(raw)
    first = BigIdeasDataLoader(use_cached=False, heart_rate=True)
    for number in PARTICIPANTS:
        (raw / HEART_RATE.source_path(number)).unlink()

    again = BigIdeasDataLoader(use_cached=False, heart_rate=True)

    assert downloads == []
    assert sorted(p.name for p in (interim / REDUCED_DIRNAME).iterdir()) == [
        f"HR_{n:03d}.parquet" for n in PARTICIPANTS
    ]
    assert first.processed_data is not None and again.processed_data is not None
    for patient_id, frame in first.processed_data.items():
        pd.testing.assert_frame_equal(again.processed_data[patient_id], frame)


def test_cache_built_with_the_option_serves_a_loader_without_it(
    cache: CacheManager, downloads: list[RemoteFile]
):
    plain = BigIdeasDataLoader(use_cached=False)
    _write_wristband(cache.get_absolute_path_by_type("big_ideas", "raw"))
    BigIdeasDataLoader(use_cached=False, heart_rate=True)
    snapshot = cache.current_snapshot("big_ideas")

    cached = BigIdeasDataLoader(use_cached=True)

    assert cache.current_snapshot("big_ideas") == snapshot  # not processed again
    assert plain.processed_data is not None and cached.processed_data is not None
    for patient_id, frame in plain.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], frame, check_freq=False
        )


def test_cache_built_without_the_option_is_rebuilt_for_a_loader_with_it(
    cache: CacheManager, downloads: list[RemoteFile]
):
    BigIdeasDataLoader(use_cached=False)
    _write_wristband(cache.get_absolute_path_by_type("big_ideas", "raw"))

    loader = BigIdeasDataLoader(use_cached=True, heart_rate=True)
    cached = BigIdeasDataLoader(use_cached=True, heart_rate=True)

    snapshot = cache.current_snapshot("big_ideas")
    assert snapshot is not None and snapshot.extra == {"wristband_columns": ["hr_bpm"]}
    assert loader.processed_data is not None and cached.processed_data is not None
    assert loader.processed_data["big_2"]["hr_bpm"].notna().sum() == 3
    for patient_id, frame in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], frame, check_freq=False
        )
