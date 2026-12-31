"""The windows Toto is fine-tuned on, and how often it is validated."""
# pyright: reportMissingImports=false

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("toto")

from src.data.preprocessing.gap_handling import build_training_data  # noqa: E402
from src.models.toto.config import TotoConfig  # noqa: E402
from src.models.toto.model import TotoForecaster  # noqa: E402

PATCH = 64


def _model(**settings) -> TotoForecaster:
    model = object.__new__(TotoForecaster)
    model.config = TotoConfig(**settings)
    model._patch_size = PATCH
    model.device = "cpu"
    return model


def _loaders(model: TotoForecaster, participants: int, steps: int, share: float = 0.0):
    """Loaders for p0, p1, ... whose glucose is ``10_000 * participant + step``."""
    table = pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": f"p{i}",
                    "datetime": pd.date_range("2024-01-01", periods=steps, freq="5min"),
                    "bg_mM": 10_000.0 * i + np.arange(steps),
                    "iob": np.where(np.arange(steps) == 3, np.nan, np.arange(steps)),
                }
            )
            for i in range(participants)
        ],
        ignore_index=True,
    )
    data = build_training_data(
        table,
        min_length=model.config.required_series_length,
        early_stopping_participants=share,
    )
    return model._prepare_training_data(data)[:2]


@pytest.mark.parametrize("forecast", [96, 24])
def test_the_shortest_series_gives_one_window(forecast) -> None:
    """A window is the context and one patch, also for a horizon under a patch."""
    model = _model(context_length=512, forecast_length=forecast)

    train, early_stopping = _loaders(model, 1, model.config.required_series_length)

    (window,) = [train.dataset[i] for i in range(len(train.dataset))]
    assert window.series.tolist() == [list(range(512 + PATCH))]
    assert window.input_slice == slice(0, 512)
    assert window.target_slice == slice(PATCH, 512 + PATCH)
    assert early_stopping is None


def test_all_of_a_long_series_is_trained_on() -> None:
    """The library draws about one window from each series and keeps to those."""
    model = _model(context_length=512, forecast_length=96)

    train, _ = _loaders(model, 1, 512 + PATCH + 50 * 96)

    starts = [int(train.dataset[i].series[0, 0]) for i in range(len(train.dataset))]
    assert starts == [96 * i for i in range(51)]


def test_the_context_is_cut_to_whole_patches() -> None:
    model = _model(context_length=150, forecast_length=96)

    train, _ = _loaders(model, 1, 246)

    assert train.dataset[0].series.shape == (1, 2 * PATCH + PATCH)


def test_covariates_are_channels_and_missing_ones_are_zero() -> None:
    model = _model(context_length=128, forecast_length=96, covariate_cols=["iob"])

    train, _ = _loaders(model, 1, 224)

    window = train.dataset[0]
    assert window.num_exogenous_variables == 1
    # The library moves a covariate one patch back, over the context.
    assert window.series[1, :128].tolist() == list(range(PATCH, 128 + PATCH))
    frame = pd.DataFrame({"bg_mM": [6.0, 7.0], "iob": [1.0, np.nan]})
    assert model._build_variates(frame)[1].tolist() == [1.0, 0.0]


def test_validation_uses_at_most_100_windows_from_all_held_out() -> None:
    model = _model(context_length=128, forecast_length=96)

    train, early_stopping = _loaders(model, 10, 10_000, share=0.5)

    def participants(loader) -> set[int]:
        first = [loader.dataset[i].series[0, 0] for i in range(len(loader.dataset))]
        return {int(value) // 10_000 for value in first}

    assert len(early_stopping.dataset) == 100
    assert len(participants(early_stopping)) == 5
    assert participants(train).isdisjoint(participants(early_stopping))


def test_training_by_steps_validates_twenty_times() -> None:
    """An epoch can be longer than the whole training."""
    kwargs = _model(max_steps=3000)._build_trainer_kwargs(None, None)

    assert kwargs["max_steps"] == 3000
    assert kwargs["val_check_interval"] == 150
    assert kwargs["check_val_every_n_epoch"] is None


def test_training_by_epochs_validates_after_each() -> None:
    kwargs = _model(num_epochs=2)._build_trainer_kwargs(None, None)

    assert kwargs["max_epochs"] == 2
    assert "val_check_interval" not in kwargs


def test_the_forecast_reads_the_configured_columns() -> None:
    model = _model(target_col="glucose", time_col="time")
    times = pd.date_range("2024-01-01", periods=2, freq="5min")
    frame = pd.DataFrame({"glucose": [6.0, 7.0], "bg_mM": -1.0, "time": times})

    assert model._build_variates(frame)[0].tolist() == [6.0, 7.0]
    assert list(model._extract_timestamps(frame)) == list(times)
