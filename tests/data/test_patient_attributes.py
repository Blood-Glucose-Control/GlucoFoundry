# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for time-varying demographic attributes + per-episode resolution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.demographic_resolution import (
    _comparable_timestamps,
    resolve_attribute_at,
    resolve_episode_demographics,
)
from src.data.diabetes_datasets.dataset_base import (
    ATTRIBUTE_INTERVAL_COLUMNS,
    DatasetBase,
)


def _loader(processed_data, demographic_map=None):
    class _DummyLoader(DatasetBase):
        DEMOGRAPHIC_COLUMN_MAP = demographic_map or {}

        @property
        def dataset_name(self):
            return "dummy"

        @property
        def description(self):
            return "dummy"

        def load_raw(self):
            return None

        def _process_and_cache_data(self):
            raise AssertionError("should not process in these tests")

    loader = _DummyLoader()
    loader.processed_data = processed_data
    return loader


def _frame(index, **cols) -> pd.DataFrame:
    return pd.DataFrame(cols, index=pd.DatetimeIndex(index, name="datetime"))


def test_device_change_creates_two_intervals() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    df = _frame(idx, bg_mM=[6.0] * 6, device=["A", "A", "A", "B", "B", "B"])
    attrs = _loader({"p1": df}).patient_attributes
    dev = attrs[attrs["field"] == "device"].sort_values("valid_from")
    assert list(dev["value"]) == ["A", "B"]
    assert dev.iloc[0]["valid_from"] == idx[0]
    assert dev.iloc[0]["valid_to"] == idx[3]  # exclusive end = start of next run
    assert pd.isna(dev.iloc[1]["valid_to"])  # final run is open-ended


def test_constant_field_single_open_interval() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    attrs = _loader(
        {"p1": _frame(idx, bg_mM=[6.0] * 4, device=["iLet"] * 4)}
    ).patient_attributes
    dev = attrs[attrs["field"] == "device"]
    assert len(dev) == 1
    assert pd.isna(dev.iloc[0]["valid_to"])


def test_sparse_continuous_field_intervals() -> None:
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    df = _frame(idx, bg_mM=[6.0] * 5, hba1c_pct=[7.0, np.nan, np.nan, 7.5, np.nan])
    attrs = _loader({"p1": df}).patient_attributes
    h = attrs[attrs["field"] == "hba1c_pct"].sort_values("valid_from")
    assert list(h["value"]) == [7.0, 7.5]  # continuous values kept as-is
    assert h.iloc[0]["valid_from"] == idx[0]
    assert h.iloc[0]["valid_to"] == idx[3]  # holds until the next measurement


def test_no_timevarying_columns_returns_empty() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    attrs = _loader(
        {"p1": _frame(idx, bg_mM=[6.0] * 3, sex=["F"] * 3)}
    ).patient_attributes
    assert attrs.empty
    assert list(attrs.columns) == ATTRIBUTE_INTERVAL_COLUMNS


def test_no_processed_data_returns_empty() -> None:
    attrs = _loader(None).patient_attributes
    assert attrs.empty
    assert list(attrs.columns) == ATTRIBUTE_INTERVAL_COLUMNS


def test_attributes_cached() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    loader = _loader({"p1": _frame(idx, bg_mM=[6.0] * 3, device=["A"] * 3)})
    assert loader.patient_attributes is loader.patient_attributes


def test_resolve_attribute_at() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    df = _frame(idx, bg_mM=[6.0] * 6, device=["A", "A", "A", "B", "B", "B"])
    attrs = _loader({"p1": df}).patient_attributes
    assert resolve_attribute_at(attrs, "p1", "device", idx[0]) == "A"
    assert resolve_attribute_at(attrs, "p1", "device", idx[2]) == "A"
    assert resolve_attribute_at(attrs, "p1", "device", idx[3]) == "B"
    assert resolve_attribute_at(attrs, "p1", "device", idx[5]) == "B"
    # Before the first interval, or an unknown patient/field -> None.
    assert (
        resolve_attribute_at(attrs, "p1", "device", idx[0] - pd.Timedelta(days=1))
        is None
    )
    assert resolve_attribute_at(attrs, "pX", "device", idx[0]) is None


def test_resolve_episode_demographics_combines_static_and_timevarying() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    df = _frame(
        idx,
        bg_mM=[6.0] * 6,
        device=["A", "A", "A", "B", "B", "B"],
        sex=["F"] * 6,
    )
    loader = _loader({"p1": df})
    episodes = pd.DataFrame(
        {
            "episode_id": ["e0", "e1"],
            "patient_id": ["p1", "p1"],
            "anchor": [idx[1], idx[4]],
        }
    )
    out = resolve_episode_demographics(
        loader.patient_demographics, loader.patient_attributes, episodes
    ).set_index("episode_id")
    assert out.loc["e0", "device"] == "A"  # resolved as of the anchor
    assert out.loc["e1", "device"] == "B"
    assert out.loc["e0", "sex"] == "F"  # static joined by patient_id


def test_resolve_episode_demographics_no_attributes() -> None:
    # No time-varying data: static fields still join, no extra columns crash.
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    loader = _loader({"p1": _frame(idx, bg_mM=[6.0] * 3, sex=["F"] * 3)})
    episodes = pd.DataFrame({"patient_id": ["p1"], "anchor": [idx[0]]})
    out = resolve_episode_demographics(
        loader.patient_demographics, loader.patient_attributes, episodes
    )
    assert out.loc[0, "sex"] == "F"


def test_resolve_episode_demographics_custom_patient_col_keeps_anchor() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    df = _frame(idx, bg_mM=[6.0] * 6, device=["A", "A", "A", "B", "B", "B"])
    loader = _loader({"p1": df})
    anchors = [idx[1].isoformat(), idx[4].isoformat()]
    episodes = pd.DataFrame({"pid": ["p1", "p1"], "anchor": anchors})
    out = resolve_episode_demographics(
        loader.patient_demographics,
        loader.patient_attributes,
        episodes,
        patient_col="pid",
    )
    assert list(out["device"]) == ["A", "B"]
    assert list(out["anchor"]) == anchors  # caller's key column left untouched


def test_dataset_info_reports_demographics_coverage() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    loader = _loader(
        {
            "p1": _frame(idx, bg_mM=[6.0] * 3, sex=["F"] * 3, device=["A"] * 3),
            "p2": _frame(idx, bg_mM=[6.0] * 3, sex=["M"] * 3),
        }
    )
    coverage = loader.dataset_info["demographics_coverage"]
    assert coverage == {
        "device": {"temporality": "time_varying", "n_patients": 1, "fraction": 0.5},
        "sex": {"temporality": "static", "n_patients": 2, "fraction": 1.0},
    }


def test_dataset_info_converts_only_missing_mmol_columns() -> None:
    idx = pd.date_range("2024-01-01", periods=1)
    info = _loader(
        {
            "mg": _frame(idx, bg_mg_dl=["70"]),
            "mmol": _frame(idx, bg_mM=[3.9], bg_mg_dl=[70]),
        }
    ).dataset_info
    summary = info["glucose_summary_mmol_l"]
    assert isinstance(summary, dict)
    assert summary["min"] == pytest.approx(3.885523593732, abs=1e-12)
    assert summary["max"] == 3.9


def test_dataset_info_date_span_covers_all_patients() -> None:
    early = pd.date_range("2024-01-03 06:00", periods=3, freq="h")
    late = pd.date_range("2024-01-10 22:00", periods=3, freq="h")
    info = _loader(
        {
            "p_late": _frame(late, bg_mM=[6.0] * 3),
            "p_early": _frame(early, bg_mM=[6.0] * 3),
        }
    ).dataset_info
    assert info["date_span"] == {
        "start": early[0],
        "end": late[-1],
        "num_days": 9,  # Jan 3 .. Jan 11 inclusive
    }


def test_resolve_preserves_colliding_caller_columns() -> None:
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    df = _frame(idx, bg_mM=[6.0] * 6, device=["A", "A", "A", "B", "B", "B"])
    loader = _loader({"p1": df})
    episodes = pd.DataFrame(
        {"patient_id": ["p1", "p1"], "_ts": [idx[1], idx[4]], "_row": [7, 8]}
    )
    out = resolve_episode_demographics(
        loader.patient_demographics,
        loader.patient_attributes,
        episodes,
        timestamp_col="_ts",
    )
    assert list(out["_ts"]) == [idx[1], idx[4]]
    assert list(out["_row"]) == [7, 8]
    assert list(out["device"]) == ["A", "B"]


def test_all_null_mapped_source_falls_back_to_canonical() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    df = _frame(idx, bg_mM=[6.0] * 3, Sensor=[np.nan] * 3, device=["A"] * 3)
    attrs = _loader({"p1": df}, {"Sensor": "device"}).patient_attributes
    assert list(attrs.loc[attrs["field"] == "device", "value"]) == ["A"]


def test_tz_aware_constant_attributes_resolve() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    attrs = _loader(
        {"p1": _frame(idx, bg_mM=[6.0] * 3, device=["A"] * 3)}
    ).patient_attributes
    assert attrs["valid_to"].dtype == attrs["valid_from"].dtype
    assert resolve_attribute_at(attrs, "p1", "device", idx[1]) == "A"
    episodes = pd.DataFrame({"patient_id": ["p1"], "anchor": [idx[1].isoformat()]})
    out = resolve_episode_demographics(pd.DataFrame(), attrs, episodes)
    assert out.loc[0, "device"] == "A"


def test_comparable_timestamps_normalizes_mixed_offsets() -> None:
    values = pd.Series(
        ["2024-03-09T00:00:00-05:00", None, "2024-03-11T00:00:00-04:00"],
        index=[7, 2, 9],
    )
    expected = pd.Series(
        ["2024-03-09T05:00:00Z", None, "2024-03-11T04:00:00Z"],
        index=values.index,
        dtype="datetime64[ns, UTC]",
    )
    pd.testing.assert_series_equal(_comparable_timestamps(values), expected)


def test_comparable_timestamps_keeps_naive_values_naive() -> None:
    values = pd.Series(["2024-03-09T00:00:00", None], index=[7, 2])
    expected = pd.Series(values, dtype="datetime64[ns]")
    pd.testing.assert_series_equal(_comparable_timestamps(values), expected)


def test_resolve_named_tz_anchors_across_dst() -> None:
    # Daily data spanning the 2024-03-10 DST change; ISO anchors carry -05:00/-04:00.
    idx = pd.date_range("2024-03-07", periods=6, freq="D", tz="America/Toronto")
    df = _frame(idx, bg_mM=[6.0] * 6, device=["A", "A", "A", "B", "B", "B"])
    loader = _loader({"p1": df})
    anchors = [idx[1].isoformat(), idx[4].isoformat()]
    episodes = pd.DataFrame({"patient_id": ["p1", "p1"], "anchor": anchors})
    out = resolve_episode_demographics(
        loader.patient_demographics, loader.patient_attributes, episodes
    )
    assert list(out["device"]) == ["A", "B"]
    assert list(out["anchor"]) == anchors


def test_resolve_rejects_overlapping_episode_columns() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    loader = _loader(
        {"p1": _frame(idx, bg_mM=[6.0] * 3, device=["A"] * 3, sex=["F"] * 3)}
    )
    episodes = pd.DataFrame(
        {"patient_id": ["p1"], "anchor": [idx[0]], "device": ["X"], "sex": ["M"]}
    )
    with pytest.raises(ValueError, match=r"\['device', 'sex'\]"):
        resolve_episode_demographics(
            loader.patient_demographics, loader.patient_attributes, episodes
        )


def test_resolve_rejects_mixed_tz_awareness() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    attrs = _loader(
        {"p1": _frame(idx, bg_mM=[6.0] * 3, device=["A"] * 3)}
    ).patient_attributes
    episodes = pd.DataFrame({"patient_id": ["p1"], "anchor": ["2024-01-02T00:00:00"]})
    with pytest.raises(ValueError, match="timezone-aware and timezone-naive"):
        resolve_episode_demographics(pd.DataFrame(), attrs, episodes)
