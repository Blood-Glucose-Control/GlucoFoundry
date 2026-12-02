"""
Tests for BaselinesForecaster (dependency-light numpy/scikit-learn family).

Covers config validation, per-variant point-forecast behavior on tiny synthetic
contexts, the linear (Ridge) fit/predict/save/load path, and factory/schema
routing.

Run:
    .venv/bin/python -m pytest tests/models/test_baselines.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.base.registry import ModelRegistry
from src.models.baselines import (
    BaselinesConfig,
    BaselinesForecaster,
    create_default_baselines_config,
)
from src.workflows.forecasting.modeling import GenericModelConfig, ModelFactory


class TestBaselinesConfig:
    def test_model_type_and_defaults(self) -> None:
        cfg = BaselinesConfig()
        assert cfg.model_type == "baselines"
        assert cfg.model_name == "naive_last"
        assert cfg.ridge_alpha == 1.0
        assert cfg.interval_mins == 5

    @pytest.mark.parametrize(
        "name", ["naive_last", "mean", "drift", "seasonal_naive", "linear"]
    )
    def test_valid_model_names(self, name: str) -> None:
        assert BaselinesConfig(model_name=name).model_name == name

    def test_invalid_model_name_raises_actionable_error(self) -> None:
        with pytest.raises(ValueError, match="model_name must be one of"):
            BaselinesConfig(model_name="bogus")

    def test_invalid_ridge_alpha_raises(self) -> None:
        with pytest.raises(ValueError, match="ridge_alpha must be > 0"):
            BaselinesConfig(model_name="linear", ridge_alpha=0.0)

    def test_steps_per_day_tracks_interval(self) -> None:
        assert BaselinesConfig(interval_mins=5).steps_per_day == 288
        assert BaselinesConfig(interval_mins=480).steps_per_day == 3

    def test_create_default_helper(self) -> None:
        cfg = create_default_baselines_config(model_name="drift")
        assert isinstance(cfg, BaselinesConfig)
        assert cfg.model_name == "drift"


class TestBaselinesForecasterContract:
    def test_registry_registration(self) -> None:
        assert ModelRegistry.get("baselines") is BaselinesForecaster

    def test_config_class_binding(self) -> None:
        assert BaselinesForecaster.config_class is BaselinesConfig

    @pytest.mark.parametrize(
        ("name", "expected_zero_shot"),
        [
            ("naive_last", True),
            ("mean", True),
            ("drift", True),
            ("seasonal_naive", True),
            ("linear", False),
        ],
    )
    def test_supports_zero_shot(self, name: str, expected_zero_shot: bool) -> None:
        model = BaselinesForecaster(BaselinesConfig(model_name=name))
        assert model.supports_zero_shot is expected_zero_shot

    def test_point_forecast_only(self) -> None:
        model = BaselinesForecaster(BaselinesConfig(model_name="mean"))
        assert model.supports_probabilistic_forecast is False
        context = pd.DataFrame({"bg_mM": [5.0, 6.0, 7.0]})
        with pytest.raises(NotImplementedError):
            model.predict(context, quantile_levels=[0.1, 0.5, 0.9])


def _context(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"bg_mM": values})


class TestBaselineVariantForecasts:
    def test_naive_last_repeats_last_value(self) -> None:
        model = BaselinesForecaster(
            BaselinesConfig(model_name="naive_last", forecast_length=3)
        )
        preds = model.predict(_context([1.0, 2.0, 3.0, 4.0, 5.0]))
        assert preds.shape == (3,)
        np.testing.assert_allclose(preds, [5.0, 5.0, 5.0])

    def test_mean_repeats_context_mean(self) -> None:
        model = BaselinesForecaster(
            BaselinesConfig(model_name="mean", forecast_length=4)
        )
        preds = model.predict(_context([1.0, 2.0, 3.0, 4.0, 5.0]))
        assert preds.shape == (4,)
        np.testing.assert_allclose(preds, [3.0, 3.0, 3.0, 3.0])

    def test_drift_extrapolates_linear_trend(self) -> None:
        model = BaselinesForecaster(
            BaselinesConfig(model_name="drift", forecast_length=3)
        )
        # last=5, first=1, slope=(5-1)/(5-1)=1 -> 6, 7, 8
        preds = model.predict(_context([1.0, 2.0, 3.0, 4.0, 5.0]))
        np.testing.assert_allclose(preds, [6.0, 7.0, 8.0])

    def test_drift_single_point_is_flat(self) -> None:
        model = BaselinesForecaster(
            BaselinesConfig(model_name="drift", forecast_length=2)
        )
        np.testing.assert_allclose(model.predict(_context([7.0])), [7.0, 7.0])

    def test_seasonal_naive_repeats_last_season(self) -> None:
        # interval_mins=480 -> steps_per_day == 3 (one season = 3 steps)
        model = BaselinesForecaster(
            BaselinesConfig(
                model_name="seasonal_naive", forecast_length=2, interval_mins=480
            )
        )
        # last season == [4, 5, 6]; forecast steps map to y[-3], y[-2] -> [4, 5]
        preds = model.predict(_context([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        np.testing.assert_allclose(preds, [4.0, 5.0])

    def test_seasonal_naive_falls_back_to_naive_last(self) -> None:
        # default interval_mins=5 -> season=288 >> context length -> naive_last
        model = BaselinesForecaster(
            BaselinesConfig(model_name="seasonal_naive", forecast_length=3)
        )
        preds = model.predict(_context([1.0, 2.0, 9.0]))
        np.testing.assert_allclose(preds, [9.0, 9.0, 9.0])

    def test_missing_target_column_raises(self) -> None:
        model = BaselinesForecaster(BaselinesConfig(model_name="mean"))
        with pytest.raises(ValueError, match="missing target column"):
            model.predict(pd.DataFrame({"other": [1.0, 2.0]}))

    def test_predict_sorts_by_time_col(self) -> None:
        # Rows out of chronological order; the latest datetime holds bg 5.0.
        data = pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    ["2025-01-01 00:10", "2025-01-01 00:00", "2025-01-01 00:05"]
                ),
                "bg_mM": [5.0, 1.0, 3.0],
            }
        )
        model = BaselinesForecaster(
            BaselinesConfig(model_name="naive_last", forecast_length=2)
        )
        # Time-sorted series is [1.0, 3.0, 5.0]; naive_last -> 5.0, not raw last 3.0.
        np.testing.assert_allclose(model.predict(data), [5.0, 5.0])


def _synthetic_panel(n_patients: int = 3, n_steps: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(n_patients):
        start = pd.Timestamp("2020-01-01")
        series = 5.0 + np.cumsum(rng.normal(0, 0.05, n_steps))
        for i, value in enumerate(series):
            rows.append(
                {
                    "patient_id": f"p{pid}",
                    "datetime": start + pd.Timedelta(minutes=5 * i),
                    "bg_mM": float(value),
                }
            )
    return pd.DataFrame(rows)


class TestLinearVariant:
    def test_fit_predict_shape_and_finiteness(self, tmp_path) -> None:
        df = _synthetic_panel()
        cfg = BaselinesConfig(
            model_name="linear", context_length=48, forecast_length=12
        )
        model = BaselinesForecaster(cfg)
        metrics = model.fit(df, output_dir=str(tmp_path / "fit"))

        assert metrics["train_metrics"]["model_name"] == "linear"
        assert metrics["train_metrics"]["n_windows"] > 0
        assert model.is_fitted is True

        episode = df[df.patient_id == "p0"].iloc[:80]
        preds = np.asarray(model.predict(episode), dtype=float)
        assert preds.shape == (12,)
        assert np.isfinite(preds).all()

    def test_short_context_is_left_padded(self, tmp_path) -> None:
        df = _synthetic_panel()
        cfg = BaselinesConfig(
            model_name="linear", context_length=48, forecast_length=12
        )
        model = BaselinesForecaster(cfg)
        model.fit(df, output_dir=str(tmp_path / "fit"))

        short_episode = df[df.patient_id == "p0"].iloc[:10]
        preds = np.asarray(model.predict(short_episode), dtype=float)
        assert preds.shape == (12,)
        assert np.isfinite(preds).all()

    def test_predict_before_fit_raises(self) -> None:
        model = BaselinesForecaster(
            BaselinesConfig(model_name="linear", context_length=48, forecast_length=12)
        )
        with pytest.raises(RuntimeError, match="requires training"):
            model.predict(_context([1.0] * 48))

    def test_training_raises_when_series_too_short(self, tmp_path) -> None:
        short = pd.DataFrame(
            {
                "patient_id": ["p0"] * 10,
                "datetime": pd.date_range("2020-01-01", periods=10, freq="5min"),
                "bg_mM": np.arange(10.0),
            }
        )
        model = BaselinesForecaster(
            BaselinesConfig(model_name="linear", context_length=48, forecast_length=12)
        )
        with pytest.raises(ValueError, match="consecutive"):
            model.fit(short, output_dir=str(tmp_path / "fit"))

    def test_save_load_roundtrip(self, tmp_path) -> None:
        df = _synthetic_panel()
        cfg = BaselinesConfig(
            model_name="linear", context_length=48, forecast_length=12, ridge_alpha=0.5
        )
        model = BaselinesForecaster(cfg)
        model.fit(df, output_dir=str(tmp_path / "fit"))
        episode = df[df.patient_id == "p0"].iloc[:80]
        preds = np.asarray(model.predict(episode), dtype=float)

        save_dir = tmp_path / "saved"
        model.save(str(save_dir))
        assert (save_dir / "baselines_ridge.joblib").exists()

        reloaded = BaselinesForecaster.load(str(save_dir))
        assert reloaded.is_fitted is True
        assert reloaded.config.model_name == "linear"
        assert reloaded.config.ridge_alpha == 0.5
        reloaded_preds = np.asarray(reloaded.predict(episode), dtype=float)
        np.testing.assert_allclose(preds, reloaded_preds)

    def test_stateless_variant_writes_no_ridge_checkpoint(self, tmp_path) -> None:
        model = BaselinesForecaster(BaselinesConfig(model_name="naive_last"))
        save_dir = tmp_path / "naive_saved"
        model.save(str(save_dir))
        assert not (save_dir / "baselines_ridge.joblib").exists()


class TestBaselinesFactoryRouting:
    def test_factory_routes_model_name_and_ignores_covariates(self) -> None:
        config = GenericModelConfig(
            model_type="baselines",
            model_path="",
            context_length=48,
            forecast_length=12,
            extra_config={
                "model_name": "drift",
                "ridge_alpha": 0.25,
                "covariate_cols": ["iob"],
            },
        )
        model = ModelFactory.create_model(config)
        assert isinstance(model, BaselinesForecaster)
        assert model.config.model_name == "drift"
        assert model.config.ridge_alpha == 0.25
        assert model.config.covariate_cols == ["iob"]

    def test_factory_default_model_name(self) -> None:
        config = GenericModelConfig(
            model_type="baselines",
            model_path="",
            context_length=48,
            forecast_length=12,
        )
        model = ModelFactory.create_model(config)
        assert model.config.model_name == "naive_last"

    def test_factory_reports_unknown_runtime_field(self) -> None:
        config = GenericModelConfig(
            model_type="baselines",
            model_path="",
            extra_config={"unknown_field": True},
        )
        with pytest.raises(ValueError, match="unknown_field"):
            ModelFactory.create_model(config)
