"""Tests for reduce_features_multi_patient: which patients it keeps."""

import pandas as pd

from src.data.preprocessing.split_or_combine_patients import (
    reduce_features_multi_patient,
)


def _patient(freq: str) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=4, freq=freq, name="datetime")
    return pd.DataFrame(
        {"bg_mM": [5.0, 6.0, 7.0, 8.0], "iob": [0.1, 0.2, 0.3, 0.4]}, index=index
    )


def test_keeps_only_patients_sampled_at_interval_mins():
    patients = {"five": _patient("5min"), "fifteen": _patient("15min")}

    combined = reduce_features_multi_patient(
        patients_dict=patients,
        interval_mins=15,
        x_features=["iob"],
        y_feature=["bg_mM"],
    )

    assert combined["id"].unique().tolist() == ["fifteen"]
    assert list(combined.columns) == ["iob", "bg_mM", "id"]
