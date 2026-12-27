# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ShanghaiT2DM loader, on a made-up archive shaped like the source.

The parsing it shares with ShanghaiT1DM is tested in ``test_shanghai_archive.py``.
"""

import tomllib
from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.data_loader import get_loader
from src.data.diabetes_datasets.shanghai_archive import loader as archive_loader
from src.data.diabetes_datasets.shanghai_archive.tables import Cohort
from src.data.diabetes_datasets.shanghai_t2dm.data_cleaner import COHORT
from src.data.diabetes_datasets.shanghai_t2dm.shanghai_t2dm import (
    ShanghaiT2DMDataLoader,
)
from tests.shanghai_archive_fixtures import (
    BOLUS,
    DIET,
    INJECTION,
    period_table,
    write_archive,
)

T1DM_FOLDER = Cohort(
    dataset_name="shanghai_t2dm",
    folder="Shanghai_T1DM",
    summary_file="Shanghai_T1DM_Summary.xlsx",
    source_label="T1DM",
    diabetes_type="t1d",
)


def _raw_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(archive_loader, "get_cache_manager", lambda: cache)
    return cache.get_absolute_path_by_type("shanghai_t2dm", "raw")


def _attribute(attributes: pd.DataFrame, patient_id: str, field: str) -> dict:
    """The values of one time-varying field, by the time each starts to hold."""
    rows = attributes[
        (attributes["patient_id"] == patient_id) & (attributes["field"] == field)
    ]
    return dict(zip(rows["valid_from"], rows["value"]))


def test_cohort_is_the_type_2_folder_of_the_archive():
    assert COHORT == Cohort(
        dataset_name="shanghai_t2dm",
        folder="Shanghai_T2DM",
        summary_file="Shanghai_T2DM_Summary.xlsx",
        source_label="T2DM",
        diabetes_type="t2d",
    )


def test_xls_reader_is_a_declared_dependency():
    """89 of the 109 source tables are .xls, which pandas reads with xlrd."""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    dependencies = tomllib.loads(pyproject.read_text())["project"]["dependencies"]

    assert any(dependency.startswith("xlrd") for dependency in dependencies)


def test_empty_raw_folder_gives_download_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _raw_folder(tmp_path, monkeypatch)

    with pytest.raises(RuntimeError, match="figshare.com"):
        ShanghaiT2DMDataLoader(use_cached=False)


def test_raw_folder_without_the_type_2_tables_says_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _raw_folder(tmp_path, monkeypatch)
    write_archive(
        raw,
        T1DM_FOLDER,
        {"1901_0_20190203.xlsx": period_table("2019-02-03 10:07", [97.2] * 8)},
    )

    with pytest.raises(FileNotFoundError, match="'Shanghai_T2DM/' and"):
        ShanghaiT2DMDataLoader(use_cached=False)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _raw_folder(tmp_path, monkeypatch)
    write_archive(
        raw,
        COHORT,
        {
            "2901_0_20190210.xlsx": period_table(
                "2019-02-10 09:58", [120.6 + 1.8 * i for i in range(40)]
            ),
            "2901_1_20190203.xls": period_table(
                "2019-02-03 10:07",
                [97.2 + 1.8 * i for i in range(48)],
                {
                    BOLUS: {4: 5.0},
                    INJECTION: {20: "Novolin R, 6 IU", 30: "insulin degludec, 14 IU"},
                    DIET: {5: "Rice 120 g", 21: "data not available"},
                },
            ),
            "2902_0_20190301.xls": period_table("2019-03-01 08:00", [153.0] * 48),
        },
        summaries={
            "2901_0_20190210": {
                "Age (years)": 62,
                "HbA1c (mmol/mol)": 10.93 * 7.6 - 23.5,
            },
            "2902_0_20190301": {
                "Gender (Female=1, Male=2)": 2,
                "HbA1c (mmol/mol)": "/",
            },
        },
    )
    # The archive holds the other cohort too; this loader must not return it
    write_archive(
        raw,
        T1DM_FOLDER,
        {"1901_0_20190203.xlsx": period_table("2019-02-03 10:07", [97.2] * 8)},
    )

    loader = ShanghaiT2DMDataLoader(use_cached=False)
    cached = ShanghaiT2DMDataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"sht_2901", "sht_2902"}
        two_periods, one_period = (
            source.processed_data["sht_2901"],
            source.processed_data["sht_2902"],
        )
        for df in (two_periods, one_period):
            assert df.index.name == "datetime"
            assert pd.infer_freq(pd.DatetimeIndex(df.index)) == "15min"
            assert (df["diabetes_type"] == "t2d").all()
        assert two_periods.index[0] == pd.Timestamp("2019-02-03 10:00")
        assert two_periods["bg_mM"].notna().sum() == 88
        assert two_periods["bg_mM"].iloc[0] == 97.2 / 18.01559
        assert two_periods["bg_mM"].iloc[-1] == pytest.approx(
            (120.6 + 1.8 * 39) / 18.01559
        )
        # The pump bolus and the short-acting injection, not the long-acting one
        assert two_periods["dose_units"].sum() == 11.0
        assert (two_periods["msg_type"] == "ANNOUNCE_MEAL").sum() == 2
        assert one_period["bg_mM"].notna().sum() == 48
        assert (one_period["dose_units"] == 0.0).all()

        demographics = source.patient_demographics
        assert demographics["sex"].to_dict() == {"sht_2901": "F", "sht_2902": "M"}
        assert (demographics["diabetes_type"] == "t2d").all()
        # The summary sheet has a row per period, so these change between periods
        attributes = source.patient_attributes
        assert _attribute(attributes, "sht_2901", "age_years") == {
            pd.Timestamp("2019-02-03 10:00"): 61.0,
            pd.Timestamp("2019-02-10 10:00"): 62.0,
        }
        assert _attribute(attributes, "sht_2901", "hba1c_pct") == {
            pd.Timestamp("2019-02-03 10:00"): pytest.approx(8.2),
            pd.Timestamp("2019-02-10 10:00"): pytest.approx(7.6),
        }
        assert _attribute(attributes, "sht_2902", "device") == {
            pd.Timestamp("2019-03-01 08:00"): "FreeStyle Libre H"
        }
        assert _attribute(attributes, "sht_2902", "bmi") == {
            pd.Timestamp("2019-03-01 08:00"): 24.5
        }
        assert _attribute(attributes, "sht_2902", "hba1c_pct") == {}


def test_get_loader_builds_the_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw = _raw_folder(tmp_path, monkeypatch)
    write_archive(
        raw,
        COHORT,
        {"2901_0_20190203.xlsx": period_table("2019-02-03 10:07", [97.2] * 8)},
    )

    loader = get_loader("shanghai_t2dm", use_cached=False)

    assert isinstance(loader, ShanghaiT2DMDataLoader)
    assert loader.dataset_name == "shanghai_t2dm"
    assert loader.processed_data is not None and list(loader.processed_data) == [
        "sht_2901"
    ]
