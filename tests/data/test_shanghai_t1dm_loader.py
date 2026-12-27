# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ShanghaiT1DM loader, on a made-up archive shaped like the source.

The parsing it shares with ShanghaiT2DM is tested in ``test_shanghai_archive.py``.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.data_loader import get_loader
from src.data.diabetes_datasets.shanghai_archive import loader as archive_loader
from src.data.diabetes_datasets.shanghai_archive.tables import Cohort
from src.data.diabetes_datasets.shanghai_t1dm.data_cleaner import COHORT
from src.data.diabetes_datasets.shanghai_t1dm.shanghai_t1dm import (
    ShanghaiT1DMDataLoader,
)
from src.data.diabetes_datasets.shanghai_t2dm.data_cleaner import (
    COHORT as T2DM_COHORT,
)
from src.data.diabetes_datasets.shanghai_t2dm.shanghai_t2dm import (
    ShanghaiT2DMDataLoader,
)
from tests.shanghai_archive_fixtures import (
    BASAL,
    BOLUS,
    DIET,
    INFUSION,
    INJECTION,
    period_table,
    write_archive,
)


def _cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CacheManager:
    cache = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(archive_loader, "get_cache_manager", lambda: cache)
    return cache


def test_cohort_is_the_type_1_folder_of_the_archive():
    assert COHORT == Cohort(
        dataset_name="shanghai_t1dm",
        folder="Shanghai_T1DM",
        summary_file="Shanghai_T1DM_Summary.xlsx",
        source_label="T1DM",
        diabetes_type="t1d",
    )


def test_empty_raw_folder_gives_download_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _cache(tmp_path, monkeypatch).get_absolute_path_by_type("shanghai_t1dm", "raw")

    with pytest.raises(RuntimeError, match="figshare.com"):
        ShanghaiT1DMDataLoader(use_cached=False)


def test_raw_folder_without_the_type_1_tables_says_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _cache(tmp_path, monkeypatch).get_absolute_path_by_type(
        "shanghai_t1dm", "raw"
    )
    write_archive(
        raw,
        T2DM_COHORT,
        {"2901_0_20190203.xlsx": period_table("2019-02-03 10:07", [97.2] * 8)},
    )

    with pytest.raises(FileNotFoundError, match="'Shanghai_T1DM/' and"):
        ShanghaiT1DMDataLoader(use_cached=False)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _cache(tmp_path, monkeypatch).get_absolute_path_by_type(
        "shanghai_t1dm", "raw"
    )
    write_archive(
        raw,
        COHORT,
        {
            "1901_0_20190203.xls": period_table(
                "2019-02-03 10:07",
                [97.2 + 1.8 * i for i in range(48)],
                {
                    BOLUS: {4: 5.0, 9: "temporarily suspend insulin delivery"},
                    BASAL: {0: 0.6, 9: "temporarily suspend insulin delivery"},
                    INFUSION: {12: "500ml 0.9% sodium chloride, 12 IU Novolin R"},
                    INJECTION: {20: "Gansulin R, 6 IU", 30: "insulin detemir, 14 IU"},
                    DIET: {5: "Rice 120 g"},
                },
            ),
            "1901_1_20190210.xlsx": period_table("2019-02-10 09:58", [153.0] * 40),
            "1902_0_20190301.xls": period_table("2019-03-01 08:00", [120.6] * 48),
        },
        summaries={
            "1901_1_20190210": {"HbA1c (mmol/mol)": 10.93 * 7.6 - 23.5},
            "1902_0_20190301": {
                "Gender (Female=1, Male=2)": 2,
                "HbA1c (mmol/mol)": "/",
            },
        },
    )

    loader = ShanghaiT1DMDataLoader(use_cached=False)
    cached = ShanghaiT1DMDataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    assert set(cached.processed_data) == set(loader.processed_data)
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"sho_1901", "sho_1902"}
        two_periods = source.processed_data["sho_1901"]
        assert two_periods.index.name == "datetime"
        assert pd.infer_freq(pd.DatetimeIndex(two_periods.index)) == "15min"
        assert two_periods.index[0] == pd.Timestamp("2019-02-03 10:00")
        assert two_periods["bg_mM"].notna().sum() == 88
        assert two_periods["bg_mM"].iloc[0] == 97.2 / 18.01559
        # The pump bolus and the short-acting injection. Not the basal rate, the
        # infusion or the long-acting injection
        assert two_periods["dose_units"].sum() == 11.0
        assert (two_periods["msg_type"] == "ANNOUNCE_MEAL").sum() == 1

        demographics = source.patient_demographics
        assert demographics["sex"].to_dict() == {"sho_1901": "F", "sho_1902": "M"}
        assert (demographics["diabetes_type"] == "t1d").all()
        hba1c = source.patient_attributes.query("field == 'hba1c_pct'")
        assert hba1c["patient_id"].tolist() == ["sho_1901", "sho_1901"]
        assert hba1c["value"].tolist() == pytest.approx([8.2, 7.6])


def test_both_loaders_read_one_copy_of_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache = _cache(tmp_path, monkeypatch)
    raw = cache.get_absolute_path_by_type("shanghai_t1dm", "raw")
    table = period_table("2019-02-03 10:07", [97.2] * 8)
    write_archive(raw, COHORT, {"1901_0_20190203.xlsx": table})
    write_archive(raw, T2DM_COHORT, {"2901_0_20190203.xlsx": table})
    # As the READMEs say: the other loader's raw/ can be a link to this one's
    other_raw = cache.get_absolute_path_by_type("shanghai_t2dm", "raw")
    other_raw.parent.mkdir(parents=True)
    other_raw.symlink_to(raw, target_is_directory=True)

    type_1 = ShanghaiT1DMDataLoader(use_cached=False).processed_data
    type_2 = ShanghaiT2DMDataLoader(use_cached=False).processed_data

    assert type_1 is not None and list(type_1) == ["sho_1901"]
    assert type_2 is not None and list(type_2) == ["sht_2901"]
    assert (type_1["sho_1901"]["diabetes_type"] == "t1d").all()
    assert (type_2["sht_2901"]["diabetes_type"] == "t2d").all()


def test_get_loader_builds_the_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw = _cache(tmp_path, monkeypatch).get_absolute_path_by_type(
        "shanghai_t1dm", "raw"
    )
    write_archive(
        raw,
        COHORT,
        {"1901_0_20190203.xlsx": period_table("2019-02-03 10:07", [97.2] * 8)},
    )

    loader = get_loader("shanghai_t1dm", use_cached=False)

    assert isinstance(loader, ShanghaiT1DMDataLoader)
    assert loader.dataset_name == "shanghai_t1dm"
    assert loader.processed_data is not None
    assert list(loader.processed_data) == ["sho_1901"]
