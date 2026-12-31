"""Runtime helper contract tests for Moirai training/prediction preparation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("gluonts")
pytest.importorskip("uni2ts")


def _stub_initialize_model(self):
    self.model = SimpleNamespace(module=SimpleNamespace(patch_sizes=[4, 8]))
    return self.model


def _build_forecaster(monkeypatch) -> Any:
    from src.models.moirai.config import (  # pyright: ignore[reportMissingImports]
        MoiraiConfig,
    )
    from src.models.moirai.model import (  # pyright: ignore[reportMissingImports]
        MoiraiForecaster,
    )

    monkeypatch.setattr(MoiraiForecaster, "_initialize_model", _stub_initialize_model)
    return MoiraiForecaster(
        MoiraiConfig(
            context_length=4,
            forecast_length=2,
            batch_size=2,
            patch_size=4,
            target_col="bg_mM",
            covariate_cols=["iob"],
            past_covariate_dim=1,
        )
    )


def _build_known_future_forecaster(monkeypatch) -> Any:
    from src.models.moirai.config import (  # pyright: ignore[reportMissingImports]
        MoiraiConfig,
    )
    from src.models.moirai.model import (  # pyright: ignore[reportMissingImports]
        MoiraiForecaster,
    )

    monkeypatch.setattr(MoiraiForecaster, "_initialize_model", _stub_initialize_model)
    return MoiraiForecaster(
        MoiraiConfig(
            context_length=4,
            forecast_length=2,
            batch_size=2,
            patch_size=4,
            target_col="bg_mM",
            covariate_cols=["iob"],
            past_covariate_dim=1,
            known_covariate_cols=["total_insulin"],
            known_covariate_dim=1,
        )
    )


def _series(**columns: Any) -> Any:
    """The six steps of one participant, as fit() hands them to the model."""
    from src.data.preprocessing.gap_handling import build_training_data

    frame = pd.DataFrame(
        {
            "patient_id": "p1",
            "datetime": pd.date_range("2024-01-01", periods=6, freq="5min"),
            "bg_mM": [5.0, 5.5, 6.0, 6.5, 6.8, 7.1],
            **columns,
        }
    )
    data = build_training_data(frame, min_length=6, early_stopping_participants=0)
    return data.train


def test_prepare_training_tensors_builds_full_window_known_future_covariates(
    monkeypatch,
):
    model = _build_known_future_forecaster(monkeypatch)

    tensors = model._prepare_training_tensors(
        _series(
            iob=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            total_insulin=[1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        )
    )

    past_covariates = tensors[6]
    known_covariates = tensors[8]
    known_observed = tensors[9]

    assert past_covariates is not None
    assert past_covariates.shape == (1, 4, 1)  # context-length past covariate

    assert known_covariates is not None
    # Known-future covariate spans the full context+horizon window.
    assert known_covariates.shape == (1, 6, 1)
    assert known_observed is not None
    assert known_observed.shape == (1, 6, 1)
    torch.testing.assert_close(
        known_covariates[0, :, 0],
        torch.tensor([1.0, 0.0, 0.0, 2.0, 0.0, 0.0]),
    )


def test_a_missing_covariate_is_masked_not_read_as_zero(monkeypatch):
    model = _build_known_future_forecaster(monkeypatch)

    tensors = model._prepare_training_tensors(
        _series(
            iob=[0.1, np.nan, 0.3, 0.4, 0.5, 0.6],
            total_insulin=[1.0, 0.0, 0.0, 2.0, np.nan, 0.0],
        )
    )

    assert tensors[7][0, :, 0].tolist() == [True, False, True, True]
    assert tensors[9][0, :, 0].tolist() == [True, True, True, True, False, True]


def test_an_absent_covariate_column_is_an_error(monkeypatch):
    model = _build_known_future_forecaster(monkeypatch)

    with pytest.raises(ValueError, match="total_insulin"):
        model._prepare_training_tensors(_series(iob=0.1))


def test_the_data_config_no_longer_splits_the_data():
    """fit() holds participants out, by early_stopping_participants."""
    from src.models.moirai.config import MoiraiConfig, MoiraiDataConfig

    with pytest.raises(TypeError, match="split_config"):
        MoiraiDataConfig(split_config={"train": 1.0})
    assert "split_config" not in MoiraiConfig().to_dict()["data_config"]


def test_prepare_training_data_builds_patched_loader_from_tensor_contract(monkeypatch):
    model = _build_forecaster(monkeypatch)

    class _FakeConvertModel:
        module = SimpleNamespace(patch_sizes=[4, 8])

        @staticmethod
        def _convert(
            patch_size,
            *,
            past_target,
            past_observed_target,
            past_is_pad,
            future_target,
            future_observed_target,
            future_is_pad,
            feat_dynamic_real=None,
            observed_feat_dynamic_real=None,
            past_feat_dynamic_real=None,
            past_observed_feat_dynamic_real=None,
        ):
            _ = (
                patch_size,
                past_is_pad,
                future_is_pad,
                feat_dynamic_real,
                observed_feat_dynamic_real,
                past_feat_dynamic_real,
                past_observed_feat_dynamic_real,
            )
            target = torch.cat([past_target, future_target], dim=1)
            observed = torch.cat([past_observed_target, future_observed_target], dim=1)
            seq_len = target.shape[1]
            batch_size = target.shape[0]
            sample_id = torch.zeros((batch_size, seq_len, 1), dtype=torch.long)
            time_id = (
                torch.arange(seq_len, dtype=torch.long)
                .view(1, seq_len, 1)
                .repeat(batch_size, 1, 1)
            )
            variate_id = torch.zeros((batch_size, seq_len, 1), dtype=torch.long)
            prediction_mask = torch.cat(
                [
                    torch.zeros_like(past_observed_target, dtype=torch.bool),
                    torch.ones_like(future_observed_target, dtype=torch.bool),
                ],
                dim=1,
            )
            return target, observed, sample_id, time_id, variate_id, prediction_mask

    model.model = _FakeConvertModel()

    fake_tensors = (
        torch.randn(3, 4, 1),
        torch.randn(3, 2, 1),
        torch.ones(3, 4, 1, dtype=torch.bool),
        torch.ones(3, 2, 1, dtype=torch.bool),
        torch.zeros(3, 4, dtype=torch.long),
        torch.zeros(3, 2, dtype=torch.long),
        None,
        None,
        None,
        None,
    )
    monkeypatch.setattr(model, "_prepare_training_tensors", lambda _: fake_tensors)

    loader, val_loader, test_loader = model._prepare_training_data(
        SimpleNamespace(train=[])
    )

    assert val_loader is None
    assert test_loader is None
    assert len(loader.dataset) == 3
    sample = loader.dataset[0]
    assert "patch_size" in sample
    assert int(sample["patch_size"][0]) == 4


def test_predict_impl_returns_expected_quantile_and_mean_shapes(monkeypatch):
    model = _build_forecaster(monkeypatch)

    class _Forecast:
        def __init__(self):
            self.samples = np.array(
                [
                    [1.0, 2.0],
                    [2.0, 3.0],
                    [3.0, 4.0],
                    [4.0, 5.0],
                ],
                dtype=np.float32,
            )
            self.mean = np.array([2.5, 3.5], dtype=np.float32)

    class _Predictor:
        @staticmethod
        def predict(_dataset):
            return [_Forecast()]

    monkeypatch.setattr(model, "_get_or_create_predictor", lambda **_: _Predictor())
    monkeypatch.setattr(
        model, "_normalize_predict_input", lambda _data: ("dataset", True)
    )

    quantiles = model._predict_impl(data=object(), quantile_levels=[0.5], batch_size=2)
    means = model._predict_impl(data=object(), quantile_levels=None, batch_size=2)

    assert quantiles.shape == (1, 2)
    assert means.shape == (2,)
    np.testing.assert_allclose(means, np.array([2.5, 3.5], dtype=np.float32))


def test_predict_impl_handles_quantile_native_forecasts(monkeypatch):
    """Moirai-2 emits GluonTS ``QuantileForecast`` (no ``.samples``); quantile
    extraction must fall back to ``.quantile(q)`` instead of raw samples."""
    model = _build_forecaster(monkeypatch)

    class _QuantileForecast:
        # No `.samples`; quantiles are queried via `.quantile(q)`.
        mean = np.array([0.5, 1.5], dtype=np.float32)

        @staticmethod
        def quantile(q):
            return np.array([q, q + 1.0], dtype=np.float32)

    class _Predictor:
        @staticmethod
        def predict(_dataset):
            return [_QuantileForecast()]

    monkeypatch.setattr(model, "_get_or_create_predictor", lambda **_: _Predictor())
    monkeypatch.setattr(
        model, "_normalize_predict_input", lambda _data: ("dataset", True)
    )

    levels = [0.1, 0.5, 0.9]
    quantiles = model._predict_impl(data=object(), quantile_levels=levels, batch_size=2)

    assert quantiles.shape == (len(levels), 2)
    # Each requested level q maps to that forecast's .quantile(q) row.
    np.testing.assert_allclose(quantiles[:, 0], np.array(levels, dtype=np.float32))


@pytest.mark.parametrize("fitted", [False, True], ids=["zero_shot", "fine_tuned"])
@pytest.mark.parametrize(
    ("package", "forecaster_name", "settings"),
    [
        ("moirai", "MoiraiForecaster", {"context_length": 288}),
        ("moirai2", "Moirai2LoraForecaster", {"variant": "moirai_moe", "lora_r": 4}),
    ],
    ids=["moirai", "moirai2"],
)
def test_a_checkpoint_loads_as_its_own_model_class(
    monkeypatch, tmp_path, package, forecaster_name, settings, fitted
):
    """The saved config and weights come back through the class that saved them."""
    import importlib

    forecaster = getattr(
        importlib.import_module(f"src.models.{package}.model"), forecaster_name
    )

    def initialize(self):
        self.model = SimpleNamespace(module=torch.nn.Linear(2, 1))
        return self.model

    monkeypatch.setattr(forecaster, "_initialize_model", initialize)
    model = forecaster(forecaster.config_class(**settings))
    if model.model is None:
        model._initialize_model()
    torch.nn.init.constant_(model.model.module.weight, 3.0)
    model.is_fitted = fitted
    model.save(str(tmp_path))

    loaded = forecaster.load(str(tmp_path))

    assert type(loaded.config) is forecaster.config_class
    assert loaded.config.model_type == package
    for name, value in settings.items():
        assert getattr(loaded.config, name) == value
    # Only a fine-tuned model saves weights; a zero-shot one is built afresh.
    assert bool((loaded.model.module.weight == 3.0).all()) is fitted
