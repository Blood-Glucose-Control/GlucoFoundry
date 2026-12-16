"""Input validation tests for TimesFM 3.0 training data."""

import pytest

from src.models.timesfm3.model import TimesFM3Forecaster


def test_timesfm3_rejects_dataset_name_input() -> None:
    model = TimesFM3Forecaster.__new__(TimesFM3Forecaster)

    with pytest.raises(ValueError, match="DataFrame or dict/list/tuple"):
        list(model._iter_series("aleppo_2017"))
