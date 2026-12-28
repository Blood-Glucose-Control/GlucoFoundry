"""TTM trains with the settings its config gives (#297).

These tests load ``ibm-granite/granite-timeseries-ttm-r2`` and run on the CPU
with made-up data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

pytestmark = pytest.mark.slow

LOSSES = {
    "mse": torch.nn.functional.mse_loss,
    "mae": torch.nn.functional.l1_loss,
    "huber": torch.nn.functional.huber_loss,
    # TinyTimeMixer's pinball loss is at quantile 0.5, which halves the MAE.
    "pinball": lambda forecast, truth: torch.nn.functional.l1_loss(forecast, truth) / 2,
}


def _forecaster(**config_kwargs):
    from src.models.ttm import TTMForecaster
    from src.models.ttm.config import TTMConfig

    settings = {
        "num_epochs": 1,
        "batch_size": 32,
        "use_cpu": True,
        "fp16": False,
        "dataloader_num_workers": 0,
    }
    return TTMForecaster(TTMConfig(**{**settings, **config_kwargs}))


def _panel() -> pd.DataFrame:
    """Two made-up patients, 1000 five-minute steps each."""
    n_rows = 1000
    rng = np.random.default_rng(3)
    return pd.concat(
        pd.DataFrame(
            {
                "patient_id": patient_id,
                "datetime": pd.date_range("2024-01-01", periods=n_rows, freq="5min"),
                "bg_mM": 7.5
                + np.sin(np.arange(n_rows) * 0.05) * 2
                + rng.normal(0, 0.5, n_rows),
            }
        )
        for patient_id in ("p1", "p2")
    )


def _assert_loss_is(model, loss_function: str) -> None:
    """The weights compute *loss_function* between their forecast and the truth."""
    generator = torch.Generator().manual_seed(0)
    past = torch.randn(4, model.config.context_length, 1, generator=generator)
    future = torch.randn(4, model.config.forecast_length, 1, generator=generator)

    model.model.eval()
    with torch.no_grad():
        output = model.model(past_values=past, future_values=future)

    expected = {
        name: loss(output.prediction_outputs, future).item()
        for name, loss in LOSSES.items()
    }
    assert len({round(value, 4) for value in expected.values()}) == len(LOSSES)
    assert output.loss.item() == pytest.approx(expected[loss_function], rel=1e-4)


@pytest.mark.parametrize("loss_function", sorted(LOSSES))
def test_the_weights_are_trained_on_the_configured_loss(loss_function: str) -> None:
    _assert_loss_is(_forecaster(loss_function=loss_function), loss_function)


def test_the_default_loss_is_mse() -> None:
    _assert_loss_is(_forecaster(), "mse")


def test_a_loaded_checkpoint_keeps_its_loss(tmp_path: Path) -> None:
    from src.models.ttm import TTMForecaster

    _forecaster(loss_function="huber").save(str(tmp_path))

    _assert_loss_is(TTMForecaster.load(str(tmp_path)), "huber")


@pytest.mark.parametrize(
    ("settings", "clipped_at"),
    [
        ({}, {1.0}),
        ({"gradient_clip_val": 0.25}, {0.25}),
        ({"gradient_clip_val": 0}, set()),
    ],
    ids=["default", "set", "zero-turns-it-off"],
)
def test_training_clips_gradients_at_gradient_clip_val(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    settings: dict[str, float],
    clipped_at: set[float],
) -> None:
    # Not at the top: other environments import this file to skip its tests.
    import accelerate

    seen: set[float] = set()
    clip = accelerate.Accelerator.clip_grad_norm_

    def _record(self, parameters, max_norm, norm_type=2):
        seen.add(max_norm)
        return clip(self, parameters, max_norm, norm_type)

    monkeypatch.setattr(accelerate.Accelerator, "clip_grad_norm_", _record)

    _forecaster(**settings).fit(_panel(), output_dir=str(tmp_path))

    assert seen == clipped_at


def test_training_logs_its_loss_every_logging_steps(tmp_path: Path) -> None:
    """The first step is always logged; the last entry sums up the run."""
    model = _forecaster(batch_size=64, fewshot_percent=100, logging_steps=3)

    model.fit(_panel(), output_dir=str(tmp_path))

    history = model.training_history
    logged = [entry["step"] for entry in history["log_history"] if "loss" in entry]
    assert history["global_step"] >= 6
    assert logged == [1, *range(3, history["global_step"] + 1, 3)]
