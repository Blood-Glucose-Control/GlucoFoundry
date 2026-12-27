"""A TimeGrad forecast leaves torch's gradients on.

A sweep worker trains one trial, scores it with forecasts and then trains the
next one. With the gradients left off, that next training fails. Run in ``.venvs/timegrad``. The series is made up and the network is the
smallest one that goes through every step.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.workflows.forecasting.modeling import create_model_and_config

CONTEXT_LENGTH = 24
FORECAST_LENGTH = 6


def _small_timegrad():
    model, _ = create_model_and_config(
        "timegrad",
        context_length=CONTEXT_LENGTH,
        forecast_length=FORECAST_LENGTH,
        num_epochs=1,
        num_batches_per_epoch=2,
        batch_size=4,
        num_cells=8,
        num_layers=1,
        residual_layers=1,
        residual_channels=4,
        diff_steps=2,
        num_samples=2,
        use_cpu=True,
    )
    return model


def _series(n_steps: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": "p1",
            "datetime": pd.date_range("2024-01-01", periods=n_steps, freq="5min"),
            "bg_mM": 6.0 + np.sin(np.arange(n_steps) / 20.0),
        }
    )


def test_a_forecast_leaves_gradients_on(tmp_path: Path) -> None:
    training = _series(600)
    model = _small_timegrad()
    model.fit(training, output_dir=str(tmp_path))

    # enable_grad puts torch's setting back at the end, also when the test fails.
    with torch.enable_grad():
        forecast = model.predict(training.iloc[:CONTEXT_LENGTH])
        gradients_on = torch.is_grad_enabled()

    assert forecast.shape == (FORECAST_LENGTH,)
    assert gradients_on
