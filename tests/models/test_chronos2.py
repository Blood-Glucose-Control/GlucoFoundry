"""
Chronos-2 model class tests.

Focuses on core integration requirements and key edge cases.
Real-data validation lives in scripts/test_chronos2_parity.py (watgpu).

Requires the shared AutoGluon virtual environment (.venvs/autogluon) which includes
AutoGluon. Tests are automatically skipped in other environments via conftest.py.

Run:
    make test-autogluon                              # recommended
    .venvs/autogluon/bin/python -m pytest tests/models/ -v -k chronos2
    pytest tests/models/test_chronos2.py -v -m slow  # GPU-only slow tests
"""
# pyright: reportMissingImports=false

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

# All Chronos-2 tests require AutoGluon — skip the whole module outside the
# shared autogluon venv (conftest.py also enforces this at collection time).
from src.data.preprocessing.gap_handling import (
    TrainingSeries,
    build_training_data,
)
from src.models.autogluon_data_utils import (
    build_autogluon_context_frame,
    format_series_for_autogluon,
)
from src.models.chronos2.config import Chronos2Config
from src.models.chronos2.model import Chronos2Forecaster
from src.models.chronos2.utils import build_overnight_episodes

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_patient_df(n_days=5, include_iob=True, start="2024-01-01"):
    """Single-patient DataFrame with DatetimeIndex, 5-min intervals."""
    n = n_days * 288  # 288 points per day at 5-min
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {"bg_mM": rng.normal(8.0, 2.0, n).clip(2.2, 22.0)},
        index=pd.date_range(start, periods=n, freq="5min", name="datetime"),
    )
    if include_iob:
        df["iob"] = rng.exponential(0.5, n).clip(0, 5)
    return df


def _series(frame, series_id="seg"):
    return TrainingSeries(series_id=series_id, patient_id="p", frame=frame)


def _make_flat_df(n_patients=3, n_days=5, include_iob=True):
    """Flat DataFrame mimicking registry output (concatenated patients)."""
    frames = []
    for i in range(1, n_patients + 1):
        pdf = _make_patient_df(
            n_days=n_days, include_iob=include_iob, start=f"2024-{i:02d}-01"
        )
        pdf = pdf.reset_index()
        pdf["patient_id"] = float(i)  # Brown 2019 uses float64 patient IDs
        frames.append(pdf)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Core integration tests
# ---------------------------------------------------------------------------


class TestChronos2:
    """Each test maps to a pipeline requirement or real failure mode."""

    def test_config_and_factory(self):
        """Config produces valid AutoGluon hyperparams; factory creates model."""
        # Hyperparameters must be correct or training is silently wrong
        cfg = Chronos2Config(training_mode="fine_tune", max_steps=5000)
        hp = cfg.get_autogluon_hyperparameters()
        assert hp["Chronos2"]["fine_tune"] is True
        assert hp["Chronos2"]["fine_tune_steps"] == 5000
        assert hp["Chronos2"]["context_length"] == 512

        # Zero-shot must disable fine-tuning
        zs_cfg = Chronos2Config(training_mode="zero_shot", max_steps=0)
        hp_zs = zs_cfg.get_autogluon_hyperparameters()
        assert hp_zs["Chronos2"]["fine_tune"] is False

    def test_training_settings_reach_autogluon_under_its_names(self, tmp_path):
        """AutoGluon reads the shared names' values under its own names (#267).

        AutoGluon only warns about a hyperparameter it does not know, and then
        trains with its default, so a wrong name would not fail on its own.
        """
        from autogluon.timeseries.models import Chronos2Model

        cfg = Chronos2Config(
            training_mode="fine_tune",
            learning_rate=3e-5,
            max_steps=250,
            batch_size=48,
            eval_batch_size=96,
        )
        hyperparameters = cfg.get_autogluon_hyperparameters()["Chronos2"]

        model = Chronos2Model(
            path=str(tmp_path),
            freq="5min",
            prediction_length=12,
            hyperparameters=hyperparameters,
        )

        assert set(hyperparameters) <= set(model.allowed_hyperparameters)
        assert model.get_hyperparameter("fine_tune_lr") == 3e-5
        assert model.get_hyperparameter("fine_tune_steps") == 250
        assert model.get_hyperparameter("fine_tune_batch_size") == 48
        assert model.get_hyperparameter("batch_size") == 96

    def test_autogluon_knows_every_optional_setting_it_is_handed(self, tmp_path):
        """Those left out of the hyperparameters until they are set."""
        from autogluon.timeseries.models import Chronos2Model

        cfg = Chronos2Config(
            training_mode="fine_tune",
            fine_tune_lora_config={"r": 8},
            fine_tune_context_length=256,
            fine_tune_eval_max_items=10,
            target_scaler="standard",
            covariate_scaler="global",
            batch_size=48,
            eval_batch_size=96,
            logging_steps=20,
            checkpoint_save_steps=100,
            extra_fine_tune_trainer_kwargs={"weight_decay": 0.1},
        )
        hyperparameters = cfg.get_autogluon_hyperparameters()["Chronos2"]

        model = Chronos2Model(
            path=str(tmp_path),
            freq="5min",
            prediction_length=12,
            hyperparameters=hyperparameters,
        )

        assert set(hyperparameters) <= set(model.allowed_hyperparameters)
        trainer_kwargs = model.get_hyperparameters()["fine_tune_trainer_kwargs"]
        assert trainer_kwargs["logging_steps"] == 20

    def test_unset_batch_sizes_are_autogluons_defaults(self, tmp_path):
        from autogluon.timeseries.models import Chronos2Model

        hyperparameters = Chronos2Config().get_autogluon_hyperparameters()["Chronos2"]
        model = Chronos2Model(
            path=str(tmp_path),
            freq="5min",
            prediction_length=12,
            hyperparameters=hyperparameters,
        )

        assert model.get_hyperparameter("fine_tune_batch_size") == 32
        assert model.get_hyperparameter("batch_size") == 256

    def test_checkpoint_save_steps_hyperparams(self):
        """checkpoint_save_steps wires the correct fine_tune_trainer_kwargs.

        Critical invariant: save_total_limit must be None (not 0 or an int)
        so that the HuggingFace Trainer does NOT prune intermediate checkpoints.
        Chronos-2's pipeline hardcodes save_total_limit=1; we must override it.
        """
        cfg = Chronos2Config(training_mode="fine_tune", checkpoint_save_steps=5000)
        hp = cfg.get_autogluon_hyperparameters()

        assert "fine_tune_trainer_kwargs" in hp["Chronos2"], (
            "fine_tune_trainer_kwargs missing — checkpoints will not be saved"
        )
        trainer_kwargs = hp["Chronos2"]["fine_tune_trainer_kwargs"]
        assert trainer_kwargs["save_strategy"] == "steps"
        assert trainer_kwargs["save_steps"] == 5000
        assert trainer_kwargs["save_only_model"] is True
        # None tells HF Trainer to keep all checkpoints; 0 or any int would
        # still limit saves and defeat the purpose of the sweep.
        assert trainer_kwargs["save_total_limit"] is None, (
            f"save_total_limit={trainer_kwargs['save_total_limit']!r} — "
            "must be None to override Chronos-2's hardcoded save_total_limit=1"
        )

        # Without checkpoint_save_steps, fine_tune_trainer_kwargs must be absent
        # so we don't accidentally inject an empty dict into AutoGluon.
        cfg_no_ckpt = Chronos2Config(training_mode="fine_tune")
        hp_no_ckpt = cfg_no_ckpt.get_autogluon_hyperparameters()
        assert "fine_tune_trainer_kwargs" not in hp_no_ckpt["Chronos2"]

    def test_midnight_episodes(self):
        """Episodes are midnight-anchored with correct dimensions."""
        episodes = build_overnight_episodes(
            _make_patient_df(n_days=10),
            "bg_mM",
            ["iob"],
            interval_mins=5,
            context_len=512,
            horizon=72,
        )
        assert len(episodes) > 0

        ep = episodes[0]
        assert ep["anchor"].hour == 0 and ep["anchor"].minute == 0
        assert ep["context_df"].shape[0] == 512
        assert ep["target_bg"].shape == (72,)
        assert ep["future_covariates"]["iob"].shape == (72,)
        assert not np.isnan(ep["target_bg"]).any()
        # Context ends exactly one interval before midnight anchor
        assert ep["context_df"].index[-1] + pd.Timedelta(minutes=5) == ep["anchor"]

    def test_insufficient_data(self):
        """Short data and missing covariates → empty results, not crashes."""
        # Too short for context + horizon (288 < 512+72)
        assert (
            build_overnight_episodes(
                _make_patient_df(n_days=1),
                "bg_mM",
                ["iob"],
                interval_mins=5,
                context_len=512,
                horizon=72,
            )
            == []
        )

        # No covariate columns at all
        assert (
            build_overnight_episodes(
                _make_patient_df(n_days=10, include_iob=False),
                "bg_mM",
                ["iob"],
                interval_mins=5,
                context_len=512,
                horizon=72,
            )
            == []
        )

    def test_midnight_episodes_without_covariates_are_glucose_only(self):
        """No covariates requested: episodes are built from glucose alone."""
        episodes = build_overnight_episodes(
            _make_patient_df(n_days=10, include_iob=True),
            "bg_mM",
            interval_mins=5,
            context_len=512,
            horizon=72,
        )
        assert len(episodes) > 0
        assert episodes[0]["covariates_at_midnight"] == {}

    def test_segments_without_covariates_are_glucose_only(self):
        """No covariates requested: the AutoGluon frame has only the target."""
        segment = _make_patient_df(n_days=2, include_iob=True)
        ts = format_series_for_autogluon([_series(segment)], "bg_mM")
        assert list(ts.columns) == ["target"]

    def test_evaluation_plots_without_covariates_plot_none(self, monkeypatch, tmp_path):
        """No covariates requested: no covariate is drawn on the plots."""
        import src.models.chronos2.visualization as viz

        seen = []

        def _capture(selected, **kwargs):
            seen.append(kwargs["covariate_cols"])
            return str(tmp_path / kwargs["filename"])

        monkeypatch.setattr(viz, "_plot_episode_grid", _capture)
        episode = {"anchor": pd.Timestamp("2024-01-02")}
        viz.plot_evaluation_episodes(
            [episode], [{"pred": np.ones(3), "rmse": 1.0}], str(tmp_path)
        )
        assert seen and all(cols == [] for cols in seen)

    def test_data_pipeline(self):
        """Core pipeline: table → series → TimeSeriesDataFrame with covariates."""
        data = build_training_data(
            _make_flat_df(n_patients=2, n_days=5),
            min_length=584,
            early_stopping_participants=0,
        )
        ts = format_series_for_autogluon(data.train, "bg_mM", ["iob"])

        assert ts.num_items == len(data.train) > 0
        assert ts["target"].isna().sum() == 0
        assert ts["iob"].isna().sum() == 0

    def test_covariate_robustness(self):
        """Missing covariate column → zeros; NaN → forward-filled."""
        seg_no_iob = _make_patient_df(n_days=2, include_iob=False)
        ts1 = format_series_for_autogluon([_series(seg_no_iob)], "bg_mM", ["iob"])
        assert (ts1["iob"] == 0.0).all()

        seg_nan = _make_patient_df(n_days=2, include_iob=True)
        seg_nan.iloc[10:20, seg_nan.columns.get_loc("iob")] = np.nan
        ts2 = format_series_for_autogluon([_series(seg_nan)], "bg_mM", ["iob"])
        assert ts2["iob"].isna().sum() == 0

    def test_build_autogluon_context_frame_single_target(self):
        frame = _make_patient_df(n_days=1).reset_index()
        frame["episode_id"] = "ep_0"

        context = build_autogluon_context_frame(
            frame,
            target_col="bg_mM",
            time_col="datetime",
            item_id_column="episode_id",
            covariate_cols=["iob"],
        )

        assert context.index.names == ["item_id", "timestamp"]
        assert "target" in context.columns
        assert "iob" in context.columns
        assert set(context.index.get_level_values("item_id")) == {"ep_0"}

    def test_build_autogluon_context_frame_fills_missing_covariate(self):
        frame = _make_patient_df(n_days=1, include_iob=False).reset_index()
        frame["episode_id"] = "ep_0"

        context = build_autogluon_context_frame(
            frame,
            target_col="bg_mM",
            time_col="datetime",
            item_id_column="episode_id",
            covariate_cols=["iob"],
            fill_missing_covariates=True,
        )

        assert "iob" in context.columns
        assert float(context["iob"].sum()) == 0.0

    def test_zero_shot_predict_output_shape(self):
        """Zero-shot path (predictor=None) returns array of shape (forecast_length,).

        Mocks Chronos2Pipeline to avoid a model download. Tests the new
        unified _predict() zero-shot branch introduced in this PR.
        """
        import unittest.mock as mock

        import torch

        config = Chronos2Config(forecast_length=12, context_length=24)
        model = Chronos2Forecaster(config)
        assert model.predictor is None  # confirm zero-shot state

        # Build a dummy pipeline that returns (quantiles, mean) tensors
        fake_mean = torch.zeros(1, 1, config.forecast_length)
        fake_pipeline = mock.MagicMock()
        fake_pipeline.predict_quantiles.return_value = (None, fake_mean)

        # Inject the fake pipeline directly — avoids patching the lazy
        # import inside _predict() which is never bound to this module's
        # namespace and cannot be monkeypatched via module path.
        model._zs_pipeline = fake_pipeline

        data = pd.DataFrame(
            {"bg_mM": np.random.rand(config.context_length)},
            index=pd.date_range(
                "2024-01-01", periods=config.context_length, freq="5min"
            ),
        )
        result = model.predict(data)

        assert isinstance(result, np.ndarray)
        assert result.shape == (config.forecast_length,)

    def test_zero_shot_predict_missing_column_raises(self):
        """Zero-shot path raises ValueError when target column is absent."""
        config = Chronos2Config(forecast_length=12, context_length=24)
        model = Chronos2Forecaster(config)
        import unittest.mock as mock

        fake_pipeline = mock.MagicMock()
        model._zs_pipeline = fake_pipeline

        data = pd.DataFrame({"wrong_col": np.random.rand(24)})
        with pytest.raises(ValueError, match="bg_mM"):
            model._predict(data)


# ---------------------------------------------------------------------------
# Multi-target (joint co-target forecasting)
# ---------------------------------------------------------------------------


class TestZeroShotCovariates:
    """Zero-shot Chronos-2 passes past-only covariates to the pipeline (#179)."""

    @staticmethod
    def _model_with_fake_pipeline(covariate_cols, forecast_length=6, **settings):
        import unittest.mock as mock

        import torch

        config = Chronos2Config(
            forecast_length=forecast_length,
            context_length=8,
            covariate_cols=covariate_cols,
            **settings,
        )
        model = Chronos2Forecaster(config)
        fake = mock.MagicMock()

        def predict_quantiles(inputs, prediction_length, **kwargs):
            n = len(inputs)
            return (
                [torch.zeros(1, prediction_length, 3) for _ in range(n)],
                [torch.zeros(1, prediction_length) for _ in range(n)],
            )

        fake.predict_quantiles.side_effect = predict_quantiles
        model._zs_pipeline = fake
        return model, fake

    @staticmethod
    def _panel():
        frames = []
        for ep, n in (("e0", 10), ("e1", 6)):
            frames.append(
                pd.DataFrame(
                    {
                        "episode_id": ep,
                        "bg_mM": np.linspace(5, 7, n),
                        "iob": np.r_[np.full(n - 2, np.nan), 1.0, 2.0],
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def test_batch_passes_past_covariates(self):
        model, fake = self._model_with_fake_pipeline(["iob"])
        out = model.predict_batch(
            self._panel(), episode_col="episode_id", quantile_levels=[0.1, 0.5, 0.9]
        )

        inputs = fake.predict_quantiles.call_args.args[0]
        assert set(out) == {"e0", "e1"}
        assert [len(i["target"]) for i in inputs] == [8, 6]  # trimmed to context
        assert list(inputs[0]["past_covariates"]) == ["iob"]
        assert len(inputs[0]["past_covariates"]["iob"]) == 8
        assert "future_covariates" not in inputs[0]
        assert np.isnan(inputs[1]["past_covariates"]["iob"][0])  # NaN kept

    def test_batch_without_covariates_uses_glucose_tensor(self):
        model, fake = self._model_with_fake_pipeline([])
        model.predict_batch(
            self._panel(), episode_col="episode_id", quantile_levels=[0.1, 0.5, 0.9]
        )
        inputs = fake.predict_quantiles.call_args.args[0]
        assert tuple(inputs.shape) == (2, 1, 8)

    def test_missing_covariate_column_is_skipped(self, caplog):
        model, fake = self._model_with_fake_pipeline(["iob", "cob"])
        model.predict_batch(self._panel(), episode_col="episode_id")
        inputs = fake.predict_quantiles.call_args.args[0]
        assert list(inputs[0]["past_covariates"]) == ["iob"]
        assert "cob" in caplog.text

    @pytest.mark.parametrize("covariate_cols", [[], ["iob"]])
    def test_eval_batch_size_reaches_the_pipeline(self, covariate_cols):
        """For one series and for a panel; ``batch_size`` is for training."""
        model, fake = self._model_with_fake_pipeline(
            covariate_cols, batch_size=4, eval_batch_size=2
        )
        frame = self._panel().query("episode_id == 'e0'").drop(columns="episode_id")

        model.predict_batch(self._panel(), episode_col="episode_id")
        assert fake.predict_quantiles.call_args.kwargs["batch_size"] == 2
        model.predict(frame)
        assert fake.predict_quantiles.call_args.kwargs["batch_size"] == 2

    def test_an_unset_eval_batch_size_is_left_to_the_pipeline(self):
        model, fake = self._model_with_fake_pipeline([], batch_size=4)
        model.predict_batch(self._panel(), episode_col="episode_id")
        assert "batch_size" not in fake.predict_quantiles.call_args.kwargs

    def test_single_series_predict_passes_covariates(self):
        model, fake = self._model_with_fake_pipeline(["iob"])
        frame = self._panel().query("episode_id == 'e0'").drop(columns="episode_id")
        model.predict(frame)
        inputs = fake.predict_quantiles.call_args.args[0]
        assert list(inputs[0]["past_covariates"]) == ["iob"]


class TestMultitarget:
    """Joint co-target mode: joint_target_cols=["bg_mM", "iob"] stacks each column
    as a separate AutoGluon item, so Chronos-2 trains on both jointly."""

    def test_is_multitarget_requires_two_or_more_targets(self):
        assert not Chronos2Config().is_multitarget  # default: empty list
        assert Chronos2Config(joint_target_cols=["bg_mM", "iob"]).is_multitarget
        # Single-entry joint_target_cols is rejected (ambiguous — use target_col instead)
        with pytest.raises(ValueError, match="joint_target_cols has 1 entry"):
            Chronos2Config(joint_target_cols=["bg_mM"])

    def test_segments_stacked_as_separate_items(self):
        """2 segments x 2 targets → 4 items named seg_0__bg_mM, seg_0__iob, etc."""
        rng = np.random.default_rng(42)
        series = []
        for i in range(2):
            idx = pd.date_range("2024-01-01", periods=20, freq="5min")
            frame = pd.DataFrame(
                {"bg_mM": rng.normal(7, 1, 20), "iob": rng.exponential(0.5, 20)},
                index=idx + pd.Timedelta(days=i),
            )
            series.append(_series(frame, f"seg_{i}"))

        ts = format_series_for_autogluon(series, target_cols=["bg_mM", "iob"])

        assert ts.num_items == 4
        assert list(ts.columns) == ["target"]
        assert sorted(ts.index.get_level_values(0).unique()) == [
            "seg_0__bg_mM",
            "seg_0__iob",
            "seg_1__bg_mM",
            "seg_1__iob",
        ]
        # Values match originals
        np.testing.assert_array_almost_equal(
            ts.loc["seg_0__bg_mM"]["target"].values, series[0].frame["bg_mM"].values
        )

    def test_inference_extracts_primary_target_only(self):
        """_prepare_autogluon_data stacks both targets, but _ag_item_id
        maps episode IDs to the primary target (bg_mM) for extraction."""
        config = Chronos2Config(joint_target_cols=["bg_mM", "iob"])
        model = Chronos2Forecaster(config)

        data = pd.DataFrame(
            {
                "datetime": pd.date_range("2024-01-01", periods=30, freq="5min"),
                "bg_mM": np.ones(30) * 7.0,
                "iob": np.ones(30) * 0.5,
                "episode_id": "ep_0",
            }
        )
        ts = model._prepare_autogluon_data(data)

        # Both targets present as items
        assert "ep_0__bg_mM" in ts.index.get_level_values(0)
        assert "ep_0__iob" in ts.index.get_level_values(0)
        # Extraction targets primary only
        assert model._ag_item_id("ep_0") == "ep_0__bg_mM"


# ---------------------------------------------------------------------------
# GPU-only end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestChronos2GPU:
    """Run with: pytest tests/models/test_chronos2.py -m slow"""

    def test_fit_predict(self):
        """Full pipeline: config → fit → predict."""
        config = Chronos2Config(max_steps=1)
        model = Chronos2Forecaster(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = os.path.join(tmpdir, "ag_predictor")
            model.fit(_make_flat_df(n_patients=2, n_days=10), output_dir=output_dir)
            assert model.is_fitted and model.predictor is not None

            pred_input = _make_flat_df(n_patients=1, n_days=10).tail(
                config.context_length
            )
            prediction = model.predict(pred_input)
            assert isinstance(prediction, np.ndarray)
            assert prediction.shape == (config.forecast_length,)

    def test_save_and_load(self):
        """Trained model persists and reloads correctly."""
        config = Chronos2Config(max_steps=1)
        model = Chronos2Forecaster(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = os.path.join(tmpdir, "ag_predictor")
            model.fit(_make_flat_df(n_patients=2, n_days=10), output_dir=output_dir)
            model.save(tmpdir)

            loaded = Chronos2Forecaster.load(tmpdir, config=config)
            assert loaded.is_fitted and loaded.predictor is not None
