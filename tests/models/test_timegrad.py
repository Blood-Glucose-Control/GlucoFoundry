"""TimeGrad's own rules on top of the shared training step."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pts")

from src.models.timegrad.config import TimeGradConfig  # noqa: E402
from src.models.timegrad.model import TimeGradForecaster  # noqa: E402


def test_timegrad_trains_on_a_series_of_one_window(tmp_path) -> None:
    """Its sampler fills up the lags it reads before the context."""
    config = TimeGradConfig(
        context_length=24,
        forecast_length=12,
        num_epochs=1,
        num_batches_per_epoch=2,
        diff_steps=2,
        use_cpu=True,
        early_stopping_participants=0,
    )
    assert config.required_series_length == 24 + 12
    table = pd.DataFrame(
        {
            "patient_id": "a",
            "datetime": pd.date_range("2024-01-01", periods=36, freq="5min"),
            "bg_mM": 7 + np.sin(np.arange(36) / 5),
        }
    )
    model = TimeGradForecaster(config)

    model.fit(table, output_dir=str(tmp_path))

    assert np.isfinite(model.predict(table.tail(24))).all()
