import numpy as np
import pandas as pd
import pytest

from src.data.diabetes_datasets.tamborlane_2008.data_cleaner import (
    clean_tamborlane_2008_data,
    extract_cgm_features,
    process_single_patient_tamborlane,
    validate_tamborlane_data,
)


def _synthetic_patient(n: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.date_range("2020-01-01", periods=n, freq="5min"),
            "patient_id": ["tam_001"] * n,
            "bg_mM": np.linspace(5.0, 9.0, n),
            "msg_type": [""] * n,
        }
    )


def test_process_single_patient_sets_datetime_as_index_only():
    """Regression for the 'datetime is both an index level and a column label'
    failure: the cleaner must set datetime as the index *only* (drop the column),
    like every other dataset cleaner, so the downstream merge_asof on "datetime"
    in ensure_regular_time_intervals() is unambiguous.
    """
    df = _synthetic_patient()

    pid, processed = process_single_patient_tamborlane(
        ("tam_001", df, pd.Timestamp("2020-01-01"))
    )

    assert pid == "tam_001"
    assert not processed.empty
    assert isinstance(processed.index, pd.DatetimeIndex)
    assert processed.index.name == "datetime"
    # datetime must live only on the index, never also as a column.
    assert "datetime" not in processed.columns
    assert "patient_id" in processed.columns


def test_device_dttm_keeps_real_timestamps_and_gaps():
    """The public release has only DeviceDtTm, with mixed fractional precision
    across files; readings must keep their real times, not a synthetic clock."""
    times = [
        "2000-04-28 18:20:14.010000000",
        "2000-04-28 18:25:14.000000",
        "2000-04-28 18:30:14",
        # One-hour gap, then two more readings.
        "2000-04-28 19:30:14",
        "2000-04-28 19:35:14",
    ]
    raw = pd.DataFrame(
        {
            "RecID": range(len(times)),
            "PtID": 220,
            "DeviceDtTm": times[::-1],
            "Glucose": [129, 131, 133, 140, 142][::-1],
        }
    )
    cleaned = clean_tamborlane_2008_data(raw)
    assert cleaned["datetime"].notna().all()
    assert cleaned["datetime"].is_monotonic_increasing

    _, processed = process_single_patient_tamborlane(
        ("tam_220", cleaned, pd.Timestamp("2008-01-01"))
    )
    assert processed.index.min() == pd.Timestamp("2000-04-28 18:20")
    assert processed.index.max() == pd.Timestamp("2000-04-28 19:35")
    assert processed.loc["2000-04-28 18:20", "bg_mg_dl"] == pytest.approx(129)
    readings = processed["bg_mM"].notna()
    assert readings.sum() == 5
    # The one-hour gap is preserved as 11 empty 5-minute slots.
    assert (~readings).sum() == 11


def test_mixed_timestamp_sources_are_filled_row_by_row():
    raw = pd.DataFrame(
        {
            "PtID": 221,
            "DeviceDtTm": ["2000-04-28 18:20:14", None, None, None],
            "DeviceDate": [None, "2000-04-28", None, None],
            "DeviceTime": [None, "18:25:14", None, None],
            "Timestamp": [None, None, None, "2000-04-28 18:35:14"],
            "timestamp": [None, None, "2000-04-28 18:30:14", None],
            "Glucose": [129, None, 133, None],
            "GlucoseValue": [None, 131, None, 135],
        }
    )

    cleaned = clean_tamborlane_2008_data(raw)

    assert cleaned["datetime"].tolist() == list(
        pd.to_datetime(
            [
                "2000-04-28 18:20:14",
                "2000-04-28 18:25:14",
                "2000-04-28 18:30:14",
                "2000-04-28 18:35:14",
            ]
        )
    )
    assert cleaned["bg_mg_dl"].tolist() == [129, 131, 133, 135]


def test_tamborlane_uses_known_cadence_for_drifting_and_duplicate_timestamps():
    base = pd.Timestamp("2000-04-28 18:20:00")
    drifted = base + pd.to_timedelta(np.arange(4) * 299.99, unit="s")
    timestamps = [base] * 6 + list(drifted[1:])
    raw = pd.DataFrame(
        {
            "RecID": range(len(timestamps)),
            "PtID": 222,
            "DeviceDtTm": timestamps,
            "Glucose": [129, 131, 133, 135, 137, 139, 141, 143, 145],
        }
    )

    cleaned = clean_tamborlane_2008_data(raw)
    _, processed = process_single_patient_tamborlane(
        ("tam_222", cleaned, pd.Timestamp("2008-01-01"))
    )

    assert processed.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=5)).all()
    assert processed.loc["2000-04-28 18:20", "bg_mg_dl"] == pytest.approx(134)


def test_range_flags_and_time_in_range_exclude_missing_glucose_bins():
    df = pd.DataFrame(
        {"bg_mM": [5.0] * 5 + [np.nan] * 11},
        index=pd.date_range("2000-04-28 18:20", periods=16, freq="5min"),
    )
    df.index.name = "datetime"

    featured = extract_cgm_features(df)

    for column in (
        "in_range",
        "below_range",
        "above_range",
        "hypo_mild",
        "hypo_severe",
        "hyper_mild",
        "hyper_severe",
    ):
        assert featured[column].iloc[:5].notna().all()
        assert featured[column].iloc[5:].isna().all()
    assert validate_tamborlane_data(featured)["time_in_range"] == pytest.approx(100.0)
