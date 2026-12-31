"""Tests for how ``create_physiological_features`` treats the time grid."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing.feature_engineering import create_physiological_features

GRID = pd.date_range("2024-01-01", periods=6, freq="5min", name="datetime")


def _on_grid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": "p1",
            "bg_mM": [5.0, np.nan, 6.0, 0.0, 7.0, 7.5],
            "carbohydrate_g": [0.0, 30.0, 0.0, 0.0, 0.0, 0.0],
            "dose_units": [0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "calories": [np.nan, 1.5, np.nan, 2.0, 2.5, np.nan],
            "step_count": np.nan,
        },
        index=GRID,
    )


def test_rows_already_on_a_grid_are_kept_as_they_are():
    """Nothing is combined: a missing value stays missing, not 0."""
    df = _on_grid()
    out = create_physiological_features(df)
    pd.testing.assert_frame_equal(out[df.columns], df, check_freq=False)
    assert (out["iob"] > 0).any() and (out["cob"] > 0).any()


def test_the_callers_frame_is_not_changed():
    df = _on_grid()
    before = df.copy(deep=True)
    create_physiological_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_a_dose_between_two_marks_is_an_error_not_dropped():
    df = _on_grid()
    dose = pd.DataFrame(
        {"patient_id": "p1", "dose_units": 3.0},
        index=pd.DatetimeIndex(["2024-01-01 00:12"], name="datetime"),
    )
    with pytest.raises(ValueError, match="not on a regular time grid"):
        create_physiological_features(pd.concat([df, dose]).sort_index())
    resampled = create_physiological_features(
        pd.concat([df, dose]).sort_index(), use_aggregation=True
    )
    assert resampled["dose_units"].sum() == 5.0
