"""TTM names its sampling interval ``interval_mins`` like every other model (#267)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("tsfm_public")

import torch  # noqa: E402


class _Weights(torch.nn.Linear):
    """Stands in for the model ``get_model`` returns."""

    def __init__(self, context_length: int = 512) -> None:
        super().__init__(1, 1)
        self.config = SimpleNamespace(context_length=context_length)


def _patient(freq: str) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=4, freq=freq, name="datetime")
    return pd.DataFrame({"bg_mM": [5.0, 6.0, 7.0, 8.0]}, index=index)


def _forecaster(monkeypatch: pytest.MonkeyPatch, **config_kwargs):
    from src.models.ttm.config import TTMConfig
    from src.models.ttm.model import TTMForecaster

    def _no_weights(self: TTMForecaster) -> None:
        self.model = object()

    monkeypatch.setattr(TTMForecaster, "_initialize_model", _no_weights)
    return TTMForecaster(TTMConfig(**config_kwargs))


def test_ttm_dict_input_keeps_the_patients_sampled_at_interval_mins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, interval_mins=15)

    data = model._normalize_training_input(
        {"five": _patient("5min"), "fifteen": _patient("15min")}
    )

    assert data["id"].unique().tolist() == ["fifteen"]


def test_ttm_zero_shot_pipeline_uses_interval_mins_as_its_frequency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.models.ttm import model as ttm_model

    captured: dict = {}

    def _pipeline(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(ttm_model, "TimeSeriesForecastingPipeline", _pipeline)
    model = _forecaster(monkeypatch, interval_mins=15)

    model._build_zero_shot_pipeline(
        model=object(),
        column_specifiers={"timestamp_column": "datetime"},
        id_columns=["patient_id"],
        target_columns=["bg_mM"],
    )

    assert captured["freq"] == "15min"


def test_ttm_loads_its_weights_at_the_interval_mins_frequency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.models.ttm import model as ttm_model
    from src.models.ttm.config import TTMConfig

    captured: dict = {}

    def _get_model(**kwargs):
        captured.update(kwargs)
        return _Weights()

    monkeypatch.setattr(ttm_model, "get_model", _get_model)

    ttm_model.TTMForecaster(TTMConfig(interval_mins=15))

    assert captured["freq"] == "15min"


def test_ttm_rejects_weights_with_another_context_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``get_model`` returns the nearest shorter model, not an error (#299)."""
    from src.models.ttm import model as ttm_model
    from src.models.ttm.config import TTMConfig

    monkeypatch.setattr(
        ttm_model, "get_model", lambda **kwargs: _Weights(context_length=52)
    )

    with pytest.raises(ValueError, match="context_length=64.*context length is 52"):
        ttm_model.TTMForecaster(TTMConfig(context_length=64, forecast_length=12))


def test_ttm_rejects_a_checkpoint_with_another_context_length(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from src.models.ttm import model as ttm_model
    from src.models.ttm.config import TTMConfig

    monkeypatch.setattr(ttm_model, "get_model", lambda **kwargs: _Weights())
    model = ttm_model.TTMForecaster(TTMConfig())
    monkeypatch.setattr(
        ttm_model, "get_model", lambda **kwargs: _Weights(context_length=1024)
    )

    with pytest.raises(ValueError, match="context_length=512.*context length is 1024"):
        model._load_checkpoint(str(tmp_path))
