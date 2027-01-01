"""``training_mode="from_scratch"`` trains TTM from random weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

#: No random initialisation gives a whole tensor this value.
PRETRAINED = 0.5


def _panel(n_rows: int) -> pd.DataFrame:
    """Two made-up patients with a wave of glucose in five-minute steps."""
    steps = np.arange(n_rows)
    return pd.concat(
        pd.DataFrame(
            {
                "patient_id": patient_id,
                "datetime": pd.date_range("2024-01-01", periods=n_rows, freq="5min"),
                "bg_mM": 7.5 + 2 * np.sin(steps * 0.05 + phase),
            }
        )
        for phase, patient_id in enumerate(["a", "b"])
    )


@pytest.fixture
def tiny_ttm(monkeypatch: pytest.MonkeyPatch):
    """A TTM of a few hundred weights, all ``PRETRAINED``, in place of the hub's."""
    from tsfm_public.models.tinytimemixer import (
        TinyTimeMixerConfig,
        TinyTimeMixerForPrediction,
    )

    from src.models.ttm import TTMConfig
    from src.models.ttm import model as ttm_model
    from src.models.ttm.model import TTMForecaster

    def _get_model(**kwargs):
        config = TinyTimeMixerConfig(
            context_length=16,
            prediction_length=4,
            patch_length=4,
            patch_stride=4,
            d_model=8,
            decoder_d_model=8,
            num_layers=1,
            decoder_num_layers=1,
            loss=kwargs["loss"],
        )
        with torch.random.fork_rng(devices=[]):  # loading weights draws no numbers
            model = TinyTimeMixerForPrediction(config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(PRETRAINED)
        return model

    def _forecaster(**config_kwargs) -> TTMForecaster:
        return TTMForecaster(
            TTMConfig(context_length=16, forecast_length=4, **config_kwargs)
        )

    monkeypatch.setattr(ttm_model, "get_model", _get_model)
    return _forecaster


def _pretrained_tensors(model) -> set[str]:
    return {
        name
        for name, parameter in model.model.named_parameters()
        if bool((parameter == PRETRAINED).all())
    }


def test_from_scratch_starts_without_the_pretrained_weights(tiny_ttm) -> None:
    fine_tuned = tiny_ttm(training_mode="fine_tune", loss_function="mae")
    from_scratch = tiny_ttm(training_mode="from_scratch", loss_function="mae")

    names = {name for name, _ in from_scratch.model.named_parameters()}
    assert _pretrained_tensors(fine_tuned) == names
    assert _pretrained_tensors(from_scratch) == set()
    # The same architecture, and still the configured loss.
    assert from_scratch.model.config.to_dict() == fine_tuned.model.config.to_dict()
    assert all(p.requires_grad for p in from_scratch.model.parameters())


def test_from_scratch_starts_from_the_same_weights_each_time(tiny_ttm) -> None:
    """Whatever the caller's random state is, which it leaves alone."""
    torch.manual_seed(1)
    first = tiny_ttm(training_mode="from_scratch").model.state_dict()
    after_first = torch.rand(3)
    torch.manual_seed(2)
    second = tiny_ttm(training_mode="from_scratch").model.state_dict()

    assert all(torch.equal(first[name], tensor) for name, tensor in second.items())
    torch.manual_seed(1)
    assert torch.equal(torch.rand(3), after_first)


def test_from_scratch_cannot_predict_before_it_is_fitted(tiny_ttm) -> None:
    model = tiny_ttm(training_mode="from_scratch")
    panel = _panel(n_rows=16)

    with pytest.raises(RuntimeError, match="from_scratch.*random weights"):
        model.predict(panel[panel["patient_id"] == "a"])
    with pytest.raises(RuntimeError, match="from_scratch.*random weights"):
        model.predict_batch(panel, episode_col="patient_id")


def test_from_scratch_rejects_a_frozen_backbone() -> None:
    from src.models.ttm import TTMConfig

    with pytest.raises(ValueError, match="freeze_backbone.*from_scratch"):
        TTMConfig(training_mode="from_scratch", freeze_backbone=True)


@pytest.mark.slow
@pytest.mark.parametrize("forecast_length", [96, 12])
def test_a_real_model_trained_from_scratch_learns_and_loads(
    tmp_path: Path, forecast_length: int
) -> None:
    """At 12 steps the architecture is one that needs a frequency token."""
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    settings = {
        "forecast_length": forecast_length,
        "num_epochs": 3,
        "batch_size": 32,
        "learning_rate": 1e-3,
        "warmup_steps": 0,
        "logging_steps": 1,
        "use_cpu": True,
        "fp16": False,
        "dataloader_num_workers": 0,
    }
    model = TTMForecaster(TTMConfig(training_mode="from_scratch", **settings))
    pretrained = TTMForecaster(TTMConfig(**settings)).model.state_dict()
    start = model.model.state_dict()
    assert start.keys() == pretrained.keys()
    assert not [name for name in start if torch.equal(start[name], pretrained[name])]
    panel = _panel(n_rows=800)
    window = panel[panel["patient_id"] == "a"].tail(512)

    model.fit(panel, output_dir=str(tmp_path))
    loaded = TTMForecaster.load(str(tmp_path))

    losses = [e["loss"] for e in model.training_history["log_history"] if "loss" in e]
    assert losses[-1] < losses[0] / 2
    np.testing.assert_allclose(loaded.predict(window), model.predict(window), rtol=1e-6)
