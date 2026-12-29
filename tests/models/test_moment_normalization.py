"""MOMENT normalizes inside the model; the wrapper passes glucose through (#245)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.config.schemas.model_configs import (
    MODEL_REGISTRY,
    build_model_runtime_config,
)
from src.models.moment.config import MomentConfig
from src.models.moment.model import MomentForecaster


class _RecordingMoment:
    """Stand-in for MOMENTPipeline that records its input and forecasts 1..n."""

    def __init__(self) -> None:
        self.x_enc: torch.Tensor | None = None
        self.input_mask: torch.Tensor | None = None

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def init(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self

    def forecast(self, *, x_enc: torch.Tensor, input_mask: torch.Tensor):
        self.x_enc = x_enc
        self.input_mask = input_mask
        batch_size, _, full_len = x_enc.shape
        steps = torch.arange(1, full_len + 1, dtype=torch.float32)
        return SimpleNamespace(forecast=steps.repeat(batch_size, 1, 1))


@pytest.fixture
def model(monkeypatch) -> MomentForecaster:
    from src.models.moment import model as moment_model

    monkeypatch.setattr(
        moment_model, "_optional_moment_import", lambda: _RecordingMoment
    )
    return MomentForecaster(
        MomentConfig(
            context_length=4,
            forecast_length=2,
            training_mode="zero_shot",
            use_cpu=True,
        )
    )


def test_wrapper_normalization_is_not_a_moment_setting() -> None:
    assert (
        "use_wrapper_normalization"
        not in MODEL_REGISTRY["moment"].schema_type.model_fields
    )
    config = MomentConfig()
    assert not hasattr(config, "use_wrapper_normalization")
    assert "use_wrapper_normalization" not in config.to_dict()
    with pytest.raises(ValueError, match="use_wrapper_normalization"):
        build_model_runtime_config("moment", {"use_wrapper_normalization": False})


def test_forecast_batch_gives_the_model_raw_values_and_returns_its_forecast(
    model: MomentForecaster,
) -> None:
    contexts = np.array([[[5.0], [6.0], [7.0], [9.0]]], dtype=np.float32)

    preds = model._forecast_batch(contexts, prediction_length=2)

    recorder = model.model
    # The context reaches MOMENT in mmol/L, not as z-scores.
    assert recorder.x_enc[0, 0, :4].tolist() == [5.0, 6.0, 7.0, 9.0]
    assert recorder.input_mask[0].tolist() == [1, 1, 1, 1, 0, 0]
    # The forecast is returned as MOMENT gave it: the last two of its six steps.
    assert preds.dtype == np.float32
    assert preds.tolist() == [[5.0, 6.0]]


def test_forecast_batch_fills_a_missing_reading_with_the_context_mean(
    model: MomentForecaster,
) -> None:
    contexts = np.array([[[4.0], [np.nan], [8.0], [6.0]]], dtype=np.float32)

    model._forecast_batch(contexts, prediction_length=2)

    assert model.model.x_enc[0, 0, :4].tolist() == [4.0, 6.0, 8.0, 6.0]


def test_training_inputs_are_the_raw_context_values(
    model: MomentForecaster,
) -> None:
    contexts = torch.tensor([[[5.0], [6.0], [7.0], [9.0]]])
    targets = torch.tensor([[10.0, 11.0]])

    x_enc, input_mask, forecast_len = model._build_forecast_inputs(
        contexts, torch.tensor([4]), targets
    )

    assert x_enc[0, 0].tolist() == [5.0, 6.0, 7.0, 9.0, 0.0, 0.0]
    assert input_mask[0].tolist() == [1, 1, 1, 1, 0, 0]
    assert forecast_len == 2


def test_config_rejects_a_setting_it_does_not_know() -> None:
    """A removed or misspelled setting is an error, not silently dropped."""
    with pytest.raises(TypeError, match="use_wrapper_normalization"):
        MomentConfig(use_wrapper_normalization=True)
    with pytest.raises(TypeError, match="resolution_min"):
        MomentConfig(context_length=4, resolution_min=5)


def test_saved_config_with_a_removed_setting_does_not_load() -> None:
    """A checkpoint trained with a setting that no longer exists must not load
    as if the setting had never been there."""
    saved = MomentConfig(context_length=4, forecast_length=2).to_dict()
    assert MomentConfig.from_dict(saved).context_length == 4  # round trip

    saved["use_wrapper_normalization"] = True
    with pytest.raises(TypeError, match="use_wrapper_normalization"):
        MomentConfig.from_dict(saved)
