"""TimeGrad trains, predicts, saves and loads in its own environment (#298).

Run in ``.venvs/timegrad`` (``make test-timegrad``). Nothing is downloaded:
TimeGrad trains from scratch, here on a small made-up series with the smallest
network that still goes through every step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.timegrad import TimeGradConfig, TimeGradForecaster
from src.workflows.forecasting.modeling import create_model

CONTEXT_LENGTH = 24
FORECAST_LENGTH = 6

SMALL_SETTINGS: dict[str, Any] = {
    "context_length": CONTEXT_LENGTH,
    "forecast_length": FORECAST_LENGTH,
    "num_epochs": 1,
    "num_batches_per_epoch": 2,
    "batch_size": 4,
    "num_cells": 8,
    "num_layers": 1,
    "residual_layers": 2,
    "residual_channels": 4,
    "diff_steps": 2,
    "num_samples": 3,
    "use_cpu": True,
}


def _series(n_steps: int, patient_id: str = "p1") -> pd.DataFrame:
    steps = np.arange(n_steps)
    return pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01", periods=n_steps, freq="5min"),
            "bg_mM": 7.0 + np.sin(steps / 40.0),
            "patient_id": patient_id,
        }
    )


@pytest.fixture(scope="module")
def training_frame() -> pd.DataFrame:
    return pd.concat([_series(3000, "p1"), _series(3000, "p2")], ignore_index=True)


@pytest.fixture(scope="module")
def fitted(
    training_frame: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory
) -> TimeGradForecaster:
    torch.manual_seed(0)
    model = create_model("timegrad", SMALL_SETTINGS)
    model.fit(training_frame, output_dir=str(tmp_path_factory.mktemp("timegrad_fit")))
    return model


def test_create_model_builds_a_timegrad_forecaster() -> None:
    model = create_model("timegrad", SMALL_SETTINGS)

    assert isinstance(model, TimeGradForecaster)
    assert isinstance(model.config, TimeGradConfig)
    assert model.device == "cpu"
    assert model.predictor is None


def test_predict_before_fit_is_an_error() -> None:
    model = create_model("timegrad", SMALL_SETTINGS)

    with pytest.raises(ValueError, match="no trained predictor"):
        model._predict(_series(CONTEXT_LENGTH))


def test_fit_then_predict_returns_one_value_per_forecast_step(
    fitted: TimeGradForecaster,
) -> None:
    forecast = fitted.predict(_series(CONTEXT_LENGTH))

    assert np.asarray(forecast).shape == (FORECAST_LENGTH,)
    assert np.isfinite(forecast).all()


def test_predict_quantiles_are_ordered(fitted: TimeGradForecaster) -> None:
    quantiles = fitted._predict(
        _series(CONTEXT_LENGTH), quantile_levels=[0.1, 0.5, 0.9]
    )

    assert quantiles.shape == (3, FORECAST_LENGTH)
    assert np.isfinite(quantiles).all()
    assert (np.diff(quantiles, axis=0) >= 0).all()


def test_saved_weights_load_into_a_new_model(
    fitted: TimeGradForecaster, tmp_path: Any
) -> None:
    fitted.save(str(tmp_path))

    loaded = TimeGradForecaster.load(str(tmp_path))

    assert loaded.predictor is not None
    assert fitted.predictor is not None
    saved = fitted.predictor.prediction_net.state_dict()
    restored = loaded.predictor.prediction_net.state_dict()
    assert saved.keys() == restored.keys()
    for name, tensor in saved.items():
        torch.testing.assert_close(restored[name], tensor)
    assert np.asarray(loaded.predict(_series(CONTEXT_LENGTH))).shape == (
        FORECAST_LENGTH,
    )


def test_a_series_too_short_to_train_on_is_left_out(
    training_frame: pd.DataFrame,
) -> None:
    model = create_model("timegrad", SMALL_SETTINGS)
    frame = pd.concat([training_frame, _series(10, "short")], ignore_index=True)

    dataset = model._dataframe_to_list_dataset(frame)

    assert len(list(dataset)) == 2


# --- One thread for prediction on CPU (#298) --------------------------------


def test_cpu_prediction_runs_on_one_thread_and_restores_the_count(
    fitted: TimeGradForecaster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TimeGrad's many small operations run far slower on many threads."""
    assert fitted.predictor is not None
    threads_at_start = torch.get_num_threads()
    seen: list[int] = []
    predict = fitted.predictor.predict

    def _recording_predict(*args: Any, **kwargs: Any) -> Any:
        for forecast in predict(*args, **kwargs):
            seen.append(torch.get_num_threads())
            yield forecast

    monkeypatch.setattr(fitted.predictor, "predict", _recording_predict)
    torch.set_num_threads(4)
    try:
        fitted.predict(_series(CONTEXT_LENGTH))
        assert seen == [1]
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(threads_at_start)
