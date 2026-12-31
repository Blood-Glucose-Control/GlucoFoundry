"""A forecast reads the glucose column the config names, as ``fit()`` does."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

CONTEXT = pd.DataFrame({"glucose": np.arange(1.0, 7.0), "bg_mM": -1.0})


def test_sundial_forecasts_from_the_configured_column() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.models.sundial.config import SundialConfig
    from src.models.sundial.model import SundialForecaster

    class RepeatsTheLastValue:
        def generate(self, sequences, max_new_tokens, num_samples):
            return sequences[:, -1:].expand(num_samples, max_new_tokens)[None]

    model = object.__new__(SundialForecaster)
    model.config = SundialConfig(target_col="glucose", forecast_length=3)
    model.device = torch.device("cpu")
    model.model = RepeatsTheLastValue()

    assert model._predict(CONTEXT).tolist() == [6.0] * 3


def test_timegrad_forecasts_from_the_configured_column() -> None:
    pytest.importorskip("pts")
    from src.models.timegrad.config import TimeGradConfig
    from src.models.timegrad.model import TimeGradForecaster

    class RepeatsTheLastValue:
        def predict(self, dataset, num_samples):
            for entry in dataset:
                last = entry["target"][:, -1:]
                yield SimpleNamespace(samples=np.tile(last, (num_samples, 3, 1)))

    model = object.__new__(TimeGradForecaster)
    model.config = TimeGradConfig(target_col="glucose", forecast_length=3)
    model.device = "cpu"
    model.predictor = RepeatsTheLastValue()
    context = CONTEXT.assign(datetime=pd.date_range("2024", periods=6, freq="5min"))

    assert model._predict(context).tolist() == [6.0] * 3
