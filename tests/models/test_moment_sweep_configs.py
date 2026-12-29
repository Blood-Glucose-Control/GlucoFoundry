"""Lightweight tests for MOMENT sweep configs and probabilistic contract."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing.gap_handling import build_training_data
from src.models.moment.config import MomentConfig
from src.models.moment.model import MomentForecaster


class _DummyMomentPipeline:
    """Minimal stand-in for MOMENTPipeline used in unit tests."""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def init(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self


@pytest.fixture
def patched_moment_import(monkeypatch):
    from src.models.moment import model as moment_model

    monkeypatch.setattr(
        moment_model, "_optional_moment_import", lambda: _DummyMomentPipeline
    )
    return moment_model


def test_moment_declares_non_probabilistic(patched_moment_import):
    model = MomentForecaster(
        MomentConfig(
            model_path="AutonLab/MOMENT-1-small",
            context_length=512,
            forecast_length=72,
            training_mode="zero_shot",
            use_cpu=True,
        )
    )
    assert model.supports_probabilistic_forecast is False


def test_moment_quantile_request_raises(patched_moment_import):
    model = MomentForecaster(
        MomentConfig(
            model_path="AutonLab/MOMENT-1-small",
            context_length=512,
            forecast_length=72,
            training_mode="zero_shot",
            use_cpu=True,
        )
    )

    with pytest.raises(NotImplementedError, match="does not support probabilistic"):
        model.predict(
            pd.DataFrame({"bg_mM": np.linspace(6.0, 8.0, 520)}),
            quantile_levels=[0.1, 0.5, 0.9],
        )


def test_moment_predict_batch_chunks(monkeypatch, patched_moment_import):
    model = MomentForecaster(
        MomentConfig(
            model_path="AutonLab/MOMENT-1-small",
            context_length=16,
            forecast_length=4,
            training_mode="zero_shot",
            batch_size=2,
            use_cpu=True,
        )
    )

    call_sizes = []

    def _fake_forecast_batch(contexts, prediction_length, context_lengths=None):
        call_sizes.append(contexts.shape[0])
        return np.full((contexts.shape[0], prediction_length), 7.0, dtype=np.float32)

    monkeypatch.setattr(model, "_forecast_batch", _fake_forecast_batch)

    panel = []
    for i in range(5):
        ep = pd.DataFrame(
            {
                "episode_id": [f"ep_{i}"] * 20,
                "bg_mM": np.linspace(6.0 + i, 8.0 + i, 20),
            }
        )
        panel.append(ep)
    panel_df = pd.concat(panel, ignore_index=True)

    preds = model.predict_batch(panel_df, episode_col="episode_id")
    assert len(preds) == 5
    assert sorted(call_sizes) == [1, 2, 2]
    for v in preds.values():
        assert v.shape == (4,)


def test_moment_predict_batch_with_covariates(monkeypatch, patched_moment_import):
    model = MomentForecaster(
        MomentConfig(
            model_path="AutonLab/MOMENT-1-small",
            context_length=16,
            forecast_length=4,
            training_mode="zero_shot",
            batch_size=2,
            use_cpu=True,
            covariate_cols=["iob"],
        )
    )

    seen_shapes = []

    def _fake_forecast_batch(contexts, prediction_length, context_lengths=None):
        seen_shapes.append(tuple(contexts.shape))
        return np.full((contexts.shape[0], prediction_length), 7.0, dtype=np.float32)

    monkeypatch.setattr(model, "_forecast_batch", _fake_forecast_batch)

    panel = []
    for i in range(3):
        ep = pd.DataFrame(
            {
                "episode_id": [f"ep_{i}"] * 20,
                "bg_mM": np.linspace(6.0 + i, 8.0 + i, 20),
                "iob": np.linspace(0.1, 0.5, 20),
            }
        )
        panel.append(ep)
    panel_df = pd.concat(panel, ignore_index=True)

    preds = model.predict_batch(panel_df, episode_col="episode_id")
    assert len(preds) == 3
    # contexts shape: [batch, time, channels] with target+covariate => 2 channels
    assert all(len(s) == 3 and s[2] == 2 for s in seen_shapes)


def _moment(context_length=16, forecast_length=4, **settings) -> MomentForecaster:
    return MomentForecaster(
        MomentConfig(
            model_path="AutonLab/MOMENT-1-small",
            context_length=context_length,
            forecast_length=forecast_length,
            use_cpu=True,
            **settings,
        )
    )


def _training_contexts(
    participants: int = 1, steps: int = 200, share: float = 0.0, **settings
) -> list[list[np.ndarray]]:
    """Contexts to train on, and to stop early on.

    Glucose is ``10_000 * participant + step``.
    """
    table = pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": f"p{i}",
                    "datetime": pd.date_range(
                        "2024-01-01 06:00", periods=steps, freq="5min"
                    ),
                    "bg_mM": 10_000.0 * i + np.arange(steps),
                    "iob": np.where(np.arange(steps) % 3 == 1, 2.0, np.nan),
                }
            )
            for i in range(participants)
        ],
        ignore_index=True,
    )
    data = build_training_data(table, min_length=20, early_stopping_participants=share)
    loaders = _moment(**settings)._prepare_training_data(data)
    return [
        [window["context"] for window in loader.dataset] if loader else []
        for loader in loaders
    ]


def _starts(contexts: list[np.ndarray]) -> list[int]:
    return [int(context[0, 0]) for context in contexts]


def test_moment_windows_step_by_the_forecast_length_by_default(patched_moment_import):
    train, early_stopping, _ = _training_contexts()

    assert _starts(train) == list(range(0, 181, 4))
    assert early_stopping == []


def test_moment_window_stride_sets_the_step(patched_moment_import):
    train, _, _ = _training_contexts(window_stride=8)

    assert _starts(train) == list(range(0, 181, 8))


def test_moment_uses_every_window_by_default(patched_moment_import):
    train, _, _ = _training_contexts(steps=5_019, window_stride=1)

    assert len(train) == 5_000


def test_a_cap_on_the_windows_draws_from_all_participants(patched_moment_import):
    train, early_stopping, _ = _training_contexts(
        participants=10, share=0.5, max_train_windows=60
    )

    assert len(train) == len(early_stopping) == 60
    for contexts in (train, early_stopping):
        assert len({start // 10_000 for start in _starts(contexts)}) == 5


def test_a_missing_covariate_takes_the_last_value_then_zero(patched_moment_import):
    train, _, _ = _training_contexts(covariate_cols=["iob"], window_stride=16)

    assert train[0][:, 1].tolist() == [0.0] + [2.0] * 15  # recorded from step 1 on
    assert train[1][:, 1].tolist() == [2.0] * 16  # the last value is before it


def test_the_data_config_no_longer_splits_the_data():
    """fit() holds participants out, by early_stopping_participants."""
    with pytest.raises(TypeError, match="split_config"):
        MomentConfig(data_config={"split_config": {"train": 1.0}})


@pytest.mark.parametrize("batch", [False, True])
def test_moment_forecasts_from_the_last_context_steps(
    monkeypatch, patched_moment_import, batch
):
    model = _moment(context_length=12, covariate_cols=["iob"], target_col="glucose")
    seen = []

    def forecast(contexts, prediction_length, context_lengths=None):
        seen.append(contexts)
        return np.full((len(contexts), prediction_length), 7.0, dtype=np.float32)

    monkeypatch.setattr(model, "_forecast_batch", forecast)
    context = pd.DataFrame(
        {
            "episode_id": "a",
            "glucose": np.arange(20.0),
            "bg_mM": -1.0,
            "iob": [0.5] * 10 + [np.nan] * 10,
        }
    )
    context.loc[15, "glucose"] = np.nan

    if batch:
        forecasts = model.predict_batch(context, episode_col="episode_id")["a"]
    else:
        forecasts = model.predict(context)

    assert forecasts.tolist() == [7.0] * 4
    # A row without glucose or a covariate stays in its place.
    glucose = [8.0, 9, 10, 11, 12, 13, 14, np.nan, 16, 17, 18, 19]
    np.testing.assert_array_equal(seen[0][0, :, 0], glucose)
    assert seen[0][0, :, 1].tolist() == [0.5] * 12


def test_moment_needs_some_glucose_to_forecast_from(patched_moment_import):
    with pytest.raises(ValueError, match="10 glucose readings"):
        _moment().predict(pd.DataFrame({"bg_mM": [6.0] * 9 + [np.nan] * 7}))
