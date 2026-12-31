"""What TimesFM trains on, and what it is evaluated on after each epoch."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.data.preprocessing.gap_handling import build_training_data  # noqa: E402
from src.models.timesfm.config import TimesFMConfig  # noqa: E402
from src.models.timesfm.model import TimesFMForecaster  # noqa: E402

CONTEXT, FORECAST = 24, 12


def _loaders(lengths: list[int], share: float = 0.0, **settings):
    """The loaders for participants p0, p1, ... with records of these lengths."""
    table = pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": f"p{i}",
                    "datetime": pd.date_range("2024-01-01", periods=n, freq="5min"),
                    "bg_mM": np.arange(n, dtype=float),
                }
            )
            for i, n in enumerate(lengths)
        ],
        ignore_index=True,
    )
    model = object.__new__(TimesFMForecaster)
    model.config = TimesFMConfig(
        context_length=CONTEXT, forecast_length=FORECAST, **settings
    )
    data = build_training_data(
        table,
        min_length=CONTEXT + FORECAST,
        early_stopping_participants=share,
    )
    return model._prepare_training_data(data)[:2]


def test_a_series_of_exactly_one_window_is_trained_on() -> None:
    """Nothing is cut off the end of a series for the evaluation."""
    train, _ = _loaders([CONTEXT + FORECAST])

    ((context, forecast),) = train.dataset.samples
    assert context.tolist() == list(range(CONTEXT))
    assert forecast.tolist() == list(range(CONTEXT, CONTEXT + FORECAST))


def test_the_stride_between_training_windows_can_be_set() -> None:
    lengths = [CONTEXT + 3 * FORECAST]

    assert len(_loaders(lengths)[0].dataset) == 3
    assert len(_loaders(lengths, window_stride=6)[0].dataset) == 5


def test_nobody_held_out_means_no_evaluation() -> None:
    _, evaluation = _loaders([60, 60], share=0)

    assert evaluation is None


def test_the_evaluation_can_use_fewer_windows() -> None:
    lengths = [CONTEXT + 10 * FORECAST] * 2

    _, all_windows = _loaders(lengths, share=0.5)
    _, some = _loaders(lengths, share=0.5, eval_subsample=4)

    assert len(all_windows.dataset) == 10
    assert len(some.dataset) == 4


def test_the_evaluation_can_be_turned_off() -> None:
    _, evaluation = _loaders([60, 60], share=0.5, eval_during_training=False)

    assert evaluation is None
