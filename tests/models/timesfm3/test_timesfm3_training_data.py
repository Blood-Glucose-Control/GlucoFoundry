"""The windows TimesFM 3.0 is fine-tuned on. Runs without the timesfm3 package."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from src.data.preprocessing.gap_handling import build_training_data  # noqa: E402
from src.models.timesfm3 import TimesFM3Config, TimesFM3Forecaster  # noqa: E402

CONTEXT, FORECAST = 24, 12


def _windows(participants: int, steps: int, share: float = 0.0, **settings):
    """The windows of p0, p1, ... whose glucose is 1000 * participant + step."""
    table = pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": f"p{i}",
                    "datetime": pd.date_range("2024-01-01", periods=steps, freq="5min"),
                    "bg_mM": 1000.0 * i + np.arange(steps),
                    "iob": np.where(np.arange(steps) == 3, np.nan, 2.0),
                }
            )
            for i in range(participants)
        ],
        ignore_index=True,
    )
    model = object.__new__(TimesFM3Forecaster)
    model.config = TimesFM3Config(
        context_length=CONTEXT, forecast_length=FORECAST, **settings
    )
    data = build_training_data(
        table, min_length=CONTEXT + FORECAST, early_stopping_participants=share
    )
    return model._prepare_training_data(data)[:2]


def _participants(windows) -> set[int]:
    return {int(context[0] // 1000) for context, _, _ in windows}


def test_no_cap_by_default() -> None:
    train, _ = _windows(3, CONTEXT + 1000 * FORECAST, window_stride=6)

    assert len(train) == 3 * 1999


def test_a_cap_draws_from_all_participants() -> None:
    train, early_stopping = _windows(
        10, CONTEXT + 40 * FORECAST, share=0.5, max_train_windows=60
    )

    assert len(train) == len(early_stopping) == 60
    assert len(_participants(train)) == len(_participants(early_stopping)) == 5


def test_nobody_held_out_means_no_validation_windows() -> None:
    assert _windows(3, 100)[1] is None


def test_covariates_cover_the_context_and_missing_ones_are_zero() -> None:
    train, _ = _windows(1, CONTEXT + FORECAST, covariate_cols=["iob"])

    ((_, covariates, _),) = train
    assert covariates.tolist() == [[2.0] * 3 + [0.0] + [2.0] * (CONTEXT - 4)]
