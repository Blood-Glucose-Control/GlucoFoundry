"""
Tests for AutoGluonBaseModel shared base class.

Verifies config validation, flat_df → TimeSeriesDataFrame conversion,
and save/load round-trip using NaiveBaselineForecaster as the concrete impl.

Run:
    .venvs/autogluon/bin/python -m pytest tests/models/test_autogluon_base.py -v
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("autogluon.timeseries")

from src.config.schemas.model_configs import MODEL_REGISTRY  # noqa: E402
from src.data.preprocessing.gap_handling import build_training_data  # noqa: E402
from src.models.base.checkpoint_helpers import CHECKPOINT_PATH_KEY  # noqa: E402
from src.models.naive_baseline import (  # noqa: E402
    NaiveBaselineConfig,
    NaiveBaselineForecaster,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_flat_df(n_patients=2, n_days=3, include_iob=False):
    """Flat DataFrame with DatetimeIndex-aware rows at 5-min cadence."""
    frames = []
    rng = np.random.default_rng(0)
    for i in range(1, n_patients + 1):
        n = n_days * 288
        df = pd.DataFrame(
            {
                "datetime": pd.date_range(f"2024-{i:02d}-01", periods=n, freq="5min"),
                "bg_mM": rng.normal(8.0, 1.5, n).clip(2.2, 22.0),
                "patient_id": float(i),
            }
        )
        if include_iob:
            df["iob"] = rng.exponential(0.5, n).clip(0, 5)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _training_data(flat_df, **settings):
    return build_training_data(flat_df, min_length=60, **settings)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", ["naive_baseline", "chronos2", "tide"])
class TestEarlyStoppingData:
    """The three places that call TimeSeriesPredictor.fit()."""

    @pytest.fixture
    def fit_arguments(self, model_type, monkeypatch, tmp_path):
        """What the predictor's fit() is called with, given fit()'s settings."""

        def fit(**settings):
            seen = {}

            class Predictor:
                path = str(tmp_path)

                def __init__(self, **kwargs):
                    pass

                def fit(self, **kwargs):
                    seen.update(kwargs)

            monkeypatch.setattr("autogluon.timeseries.TimeSeriesPredictor", Predictor)
            forecaster = MODEL_REGISTRY[model_type].forecaster_class()
            config = forecaster.config_class(
                context_length=48, forecast_length=12, **settings
            )
            forecaster(config).fit(_make_flat_df(n_patients=4), str(tmp_path))
            return seen

        return fit

    def test_held_out_participants_are_the_tuning_data(self, fit_arguments):
        arguments = fit_arguments(early_stopping_participants=0.25)

        def people(frame):
            return {item.split("_seg_")[0] for item in frame.item_ids}

        assert len(people(arguments["tuning_data"])) == 1
        assert len(people(arguments["train_data"])) == 3
        assert not people(arguments["tuning_data"]) & people(arguments["train_data"])

    def test_autogluon_splits_the_series_itself_if_nobody_is(self, fit_arguments):
        assert "tuning_data" not in fit_arguments(early_stopping_participants=0)


class TestAutoGluonBaseModel:
    """Tests for AutoGluonBaseModel via NaiveBaselineForecaster."""

    def test_model_instantiation(self):
        """Model can be instantiated and is initially unfitted."""
        cfg = NaiveBaselineConfig(context_length=512, forecast_length=96)
        model = NaiveBaselineForecaster(cfg)
        assert not model.is_fitted

    def test_supports_zero_shot_false(self):
        """Naive baseline does not support zero-shot prediction."""
        cfg = NaiveBaselineConfig()
        model = NaiveBaselineForecaster(cfg)
        assert model.supports_zero_shot is False

    def test_prepare_training_data_returns_tsdf(self):
        """_prepare_training_data converts flat_df to TimeSeriesDataFrame."""
        from autogluon.timeseries import TimeSeriesDataFrame

        cfg = NaiveBaselineConfig(context_length=512, forecast_length=96)
        model = NaiveBaselineForecaster(cfg)
        data = _training_data(_make_flat_df(n_patients=3, n_days=3))
        train, tuning, _ = model._prepare_training_data(data)
        assert isinstance(train, TimeSeriesDataFrame)
        assert list(train.item_ids) == [s.series_id for s in data.train]
        assert isinstance(tuning, TimeSeriesDataFrame)
        assert list(tuning.item_ids) == [s.series_id for s in data.early_stopping]

    def test_prepare_training_data_with_covariate(self):
        """_prepare_training_data preserves covariate columns."""
        from autogluon.timeseries import TimeSeriesDataFrame

        cfg = NaiveBaselineConfig(
            context_length=512, forecast_length=96, covariate_cols=["iob"]
        )
        model = NaiveBaselineForecaster(cfg)
        data = _training_data(_make_flat_df(n_patients=2, n_days=3, include_iob=True))
        train, tuning, _ = model._prepare_training_data(data)
        assert isinstance(train, TimeSeriesDataFrame)
        assert "iob" in train.columns
        assert "iob" in tuning.columns

    def test_save_load_roundtrip(self):
        """_save_checkpoint and _load_checkpoint round-trip without errors."""
        from autogluon.timeseries import TimeSeriesPredictor

        cfg = NaiveBaselineConfig(
            context_length=48, forecast_length=12, eval_metric="WQL"
        )
        model = NaiveBaselineForecaster(cfg)

        data = _training_data(_make_flat_df(n_patients=2, n_days=3))
        tsdf, _, _ = model._prepare_training_data(data)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Manually fit a predictor so we have something to save
            predictor = TimeSeriesPredictor(
                prediction_length=cfg.forecast_length,
                path=os.path.join(tmpdir, "ag_predictor"),
                eval_metric=cfg.eval_metric,
                verbosity=0,
            )
            predictor.fit(tsdf, hyperparameters={"Naive": {}})
            model.predictor = predictor
            model.is_fitted = True

            ckpt_dir = os.path.join(tmpdir, "checkpoint")
            os.makedirs(ckpt_dir)
            model._save_checkpoint(ckpt_dir)

            # Verify JSON reference was written
            json_path = os.path.join(ckpt_dir, model._PREDICTOR_JSON_NAME)
            assert os.path.exists(json_path)
            with open(json_path) as f:
                data = json.load(f)
            assert CHECKPOINT_PATH_KEY in data

            # Load into a fresh model
            model2 = NaiveBaselineForecaster(cfg)
            model2._load_checkpoint(ckpt_dir)
            assert model2.is_fitted
            assert model2.predictor is not None
