"""TTM trains and predicts with the real weights at the shapes it accepts (#299).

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

COVARIATES = ["iob", "insulin_availability"]
#: The token TSFM gives 5-minute data (``DEFAULT_FREQUENCY_MAPPING["5min"]``).
FIVE_MINUTE_TOKEN = 3


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Five made-up patients, 1000 five-minute steps each."""
    rng = np.random.default_rng(42)
    n_rows = 1000
    patients = []
    for patient_id in range(1, 6):
        glucose = 7.5 + np.sin(np.arange(n_rows) * 0.05) * 2
        patients.append(
            pd.DataFrame(
                {
                    "patient_id": str(patient_id),
                    "datetime": pd.date_range(
                        "2024-01-01", periods=n_rows, freq="5min"
                    ),
                    "bg_mM": np.clip(glucose + rng.normal(0, 0.5, n_rows), 3.0, 20.0),
                    "iob": np.clip(rng.exponential(2.0, n_rows), 0, 10),
                    "insulin_availability": np.clip(rng.exponential(1.5, n_rows), 0, 8),
                }
            )
        )
    return pd.concat(patients, ignore_index=True)


def _forecaster(**config_kwargs):
    from src.models.ttm.config import TTMConfig
    from src.models.ttm.model import TTMForecaster

    settings = {"use_cpu": True, "fp16": False, "dataloader_num_workers": 0}
    return TTMForecaster(TTMConfig(**{**settings, **config_kwargs}))


def _zero_shot(**config_kwargs):
    return _forecaster(training_mode="zero_shot", num_epochs=0, **config_kwargs)


def _fine_tuned(panel: pd.DataFrame, output_dir: Path, **config_kwargs):
    """Fit for one epoch at a learning rate that moves the weights."""
    model = _forecaster(
        num_epochs=1,
        batch_size=32,
        learning_rate=1e-3,
        warmup_steps=0,
        **config_kwargs,
    )
    before = {name: tensor.clone() for name, tensor in model.model.state_dict().items()}
    model.fit(panel, output_dir=str(output_dir))
    after = model.model.state_dict()
    assert any(not torch.equal(before[name], after[name]) for name in before), (
        "fitting changed no weight"
    )
    return model


def _one_window(panel: pd.DataFrame, context_length: int) -> pd.DataFrame:
    """The last ``context_length`` steps of one patient."""
    return panel[panel["patient_id"] == "1"].tail(context_length)


def _assert_one_glucose_forecast(forecast: np.ndarray, forecast_length: int) -> None:
    assert forecast.shape == (forecast_length,)
    assert np.isfinite(forecast).all()
    # mmol/L, not scaled units: the made-up glucose stays between 3 and 20.
    assert 3.0 < forecast.mean() < 20.0


def _frequency_tokens(model, run) -> set[int]:
    """The frequency tokens the weights were given while ``run`` ran."""
    seen: list[torch.Tensor] = []

    def _record(_module, _args, kwargs) -> None:
        token = kwargs.get("freq_token")
        if token is not None:
            seen.append(token.detach().flatten().cpu())

    hook = model.model.register_forward_pre_hook(_record, with_kwargs=True)
    try:
        run()
    finally:
        hook.remove()
    return {int(token) for tokens in seen for token in tokens}


@pytest.mark.parametrize(
    "covariate_cols", [[], COVARIATES], ids=["glucose-only", "covariates"]
)
class TestDefaultShape:
    """Context length 512, forecast length 96: the shape the configs use."""

    def test_zero_shot_predicts(
        self, panel: pd.DataFrame, covariate_cols: list[str]
    ) -> None:
        model = _zero_shot(covariate_cols=covariate_cols)

        forecast = model.predict(_one_window(panel, 512))

        _assert_one_glucose_forecast(forecast, 96)

    def test_fine_tunes_then_predicts(
        self, panel: pd.DataFrame, tmp_path: Path, covariate_cols: list[str]
    ) -> None:
        model = _fine_tuned(panel, tmp_path, covariate_cols=covariate_cols)

        forecast = model.predict(_one_window(panel, 512))

        assert model.is_fitted
        _assert_one_glucose_forecast(forecast, 96)


def _covariates_observed(model, window: pd.DataFrame) -> list[bool]:
    """Per covariate the weights were given: did it have any observed value?"""
    seen: list[torch.Tensor] = []

    def _record(_module, _args, kwargs) -> None:
        # Channel 0 is glucose, the covariates follow.
        seen.append(kwargs["past_observed_mask"][..., 1:].bool().any(dim=(0, 1)))

    hook = model.model.register_forward_pre_hook(_record, with_kwargs=True)
    try:
        forecast = model.predict(window)
    finally:
        hook.remove()
    _assert_one_glucose_forecast(forecast, model.config.forecast_length)
    return seen[0].tolist()


# At forecast length 12 the zero-shot pipeline is built another way: the weights
# need a frequency token.
@pytest.mark.parametrize("forecast_length", [96, 12])
def test_zero_shot_gives_the_weights_every_listed_covariate(
    panel: pd.DataFrame, forecast_length: int
) -> None:
    """An all-NaN covariate goes in as unobserved, and only for its own window (#265)."""
    model = _zero_shot(covariate_cols=COVARIATES, forecast_length=forecast_length)
    window = _one_window(panel, 512)

    assert _covariates_observed(model, window.assign(iob=np.nan)) == [False, True]
    assert _covariates_observed(model, window) == [True, True]


@pytest.mark.parametrize("context_length", [512, 52])
class TestShortForecast:
    """Forecast length 12 loads a revision that needs a frequency token."""

    def test_zero_shot_predicts_with_the_frequency_token(
        self, panel: pd.DataFrame, context_length: int
    ) -> None:
        model = _zero_shot(context_length=context_length, forecast_length=12)
        assert model.model.config.resolution_prefix_tuning
        window = _one_window(panel, context_length)
        forecasts: list[np.ndarray] = []

        tokens = _frequency_tokens(
            model, lambda: forecasts.append(model.predict(window))
        )

        assert tokens == {FIVE_MINUTE_TOKEN}
        _assert_one_glucose_forecast(forecasts[0], 12)

    def test_fine_tunes_then_predicts_with_the_frequency_token(
        self, panel: pd.DataFrame, tmp_path: Path, context_length: int
    ) -> None:
        model = _forecaster(
            context_length=context_length,
            forecast_length=12,
            num_epochs=1,
            batch_size=32,
            covariate_cols=COVARIATES,
        )
        assert model.model.config.resolution_prefix_tuning

        training_tokens = _frequency_tokens(
            model, lambda: model.fit(panel, output_dir=str(tmp_path))
        )
        window = _one_window(panel, context_length)
        forecasts: list[np.ndarray] = []
        predict_tokens = _frequency_tokens(
            model, lambda: forecasts.append(model.predict(window))
        )

        assert training_tokens == {FIVE_MINUTE_TOKEN}
        assert predict_tokens == {FIVE_MINUTE_TOKEN}
        _assert_one_glucose_forecast(forecasts[0], 12)

    def test_zero_shot_batch_predicts_with_the_frequency_token(
        self, panel: pd.DataFrame, context_length: int
    ) -> None:
        model = _zero_shot(context_length=context_length, forecast_length=12)
        episodes = pd.concat(
            panel[panel["patient_id"] == patient_id]
            .tail(context_length)
            .assign(episode_id=f"episode-{patient_id}")
            for patient_id in ("1", "2")
        )
        forecasts: list[dict[str, np.ndarray]] = []

        tokens = _frequency_tokens(
            model,
            lambda: forecasts.append(
                model.predict_batch(episodes, episode_col="episode_id")
            ),
        )

        assert tokens == {FIVE_MINUTE_TOKEN}
        assert set(forecasts[0]) == {"episode-1", "episode-2"}
        for forecast in forecasts[0].values():
            _assert_one_glucose_forecast(forecast, 12)


def test_a_context_length_the_model_card_lacks_is_an_error() -> None:
    """For 64 steps ``get_model`` loads the 52-step model."""
    with pytest.raises(ValueError, match="context_length=64.*context length is 52"):
        _forecaster(context_length=64, forecast_length=12)
