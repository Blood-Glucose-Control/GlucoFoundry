"""Offline tests for the CGM-JEPA encoder + quantile-head forecaster.

All tests use a randomly initialised encoder (``pretrained_subfolder=None``) so
they never touch the network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.config.schemas.model_configs import (  # noqa: E402
    build_model_runtime_config,
)
from src.data.preprocessing.gap_handling import build_training_data  # noqa: E402
from src.models.cgm_jepa import CgmJepaConfig, CgmJepaForecaster  # noqa: E402
from src.models.cgm_jepa.encoder import CgmJepaEncoder  # noqa: E402
from src.models.cgm_jepa.model import (  # noqa: E402
    pinball_loss,
    prepare_contexts,
)

CTX, HOR = 96, 12


def _cfg(**kw) -> CgmJepaConfig:
    base = dict(
        context_length=CTX,
        forecast_length=HOR,
        pretrained_subfolder=None,
        num_epochs=3,
        batch_size=32,
        learning_rate=3e-3,
        use_cpu=True,
        head_hidden=32,
    )
    base.update(kw)
    return CgmJepaConfig(**base)


def _contexts(n: int) -> np.ndarray:
    """Contexts in mg/dL."""
    rng = np.random.default_rng(0)
    t = np.arange(CTX)
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    glucose = 140 + 40 * np.sin(2 * np.pi * t / 60 + phase)
    return (glucose + rng.normal(0, 2, glucose.shape)).astype(np.float32)


def _table(participants: int = 4, steps: int = 300) -> pd.DataFrame:
    """Records with the same glucose as ``_contexts``, in mmol/L."""
    t = np.arange(steps)
    rng = np.random.default_rng(0)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": f"p{i}",
                    "datetime": pd.date_range("2024-01-01", periods=steps, freq="5min"),
                    "bg_mM": (
                        140
                        + 40 * np.sin(2 * np.pi * t / 60 + i)
                        + rng.normal(0, 2, steps)
                    )
                    / 18.018,
                }
            )
            for i in range(participants)
        ],
        ignore_index=True,
    )


def test_prepare_contexts_pads_and_fills_nan():
    out = prepare_contexts([np.array([100.0, np.nan, 110.0]), np.full(500, 90.0)], CTX)
    assert out.shape == (2, CTX)
    assert np.isfinite(out).all()
    assert out[0, 0] == 100.0 and out[0, -1] == 110.0  # left-pad with first value
    assert out[0, -2] == 100.0  # NaN forward-filled


def test_context_length_must_match_patch():
    with pytest.raises(ValueError, match="multiple"):
        CgmJepaForecaster(_cfg(context_length=100))


def test_context_length_must_cover_one_hour_change():
    with pytest.raises(ValueError, match="at least 24"):
        CgmJepaForecaster(_cfg(context_length=12))


def test_pinball_matches_manual():
    pred = torch.tensor([[[1.0], [3.0]]])  # (B=1, Q=2, H=1)
    target = torch.tensor([[2.0]])
    q = torch.tensor([0.1, 0.9])
    # q=.1: err=+1 -> .1 ; q=.9: err=-1 -> .1 ; mean = .1
    assert pinball_loss(pred, target, q).item() == pytest.approx(0.1)


def test_fit_reduces_loss_and_freezes_encoder(tmp_path):
    model = CgmJepaForecaster(_cfg(freeze_encoder=True))
    assert model.net is not None
    before = {k: v.clone() for k, v in model.net.encoder.state_dict().items()}
    metrics = model.fit(_table(8), output_dir=str(tmp_path))
    hist = metrics["training_history"]["train_loss"]
    assert hist[-1] < hist[0]
    after = model.net.encoder.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # encoder untouched


def test_finetune_updates_encoder(tmp_path):
    model = CgmJepaForecaster(_cfg(freeze_encoder=False, num_epochs=2))
    assert model.net is not None
    w0 = model.net.encoder.encoder_norm.weight.clone()
    model.net.encoder.encoder_norm.weight.data += 0.0  # no-op, keep reference
    model.fit(_table(), output_dir=str(tmp_path))
    assert not torch.equal(w0, model.net.encoder.encoder_norm.weight)


def test_predict_arrays_shapes_and_monotone_median_access(tmp_path):
    model = CgmJepaForecaster(_cfg(quantile_levels=[0.1, 0.5, 0.9]))
    x = _contexts(64)
    model.fit(_table(), output_dir=str(tmp_path))
    point = model.predict_arrays(list(x[:5]))
    assert point.shape == (5, 1, HOR)
    qs = model.predict_arrays(list(x[:5]), [0.1, 0.5, 0.9])
    assert qs.shape == (5, 3, HOR)
    np.testing.assert_allclose(qs[:, 1:2], point, atol=1e-5)
    with pytest.raises(ValueError, match="not trained"):
        model.predict_arrays(list(x[:2]), [0.25])


def test_dataframe_api_uses_mmol_units(tmp_path):
    model = CgmJepaForecaster(_cfg())
    x = _contexts(64)
    model.fit(_table(), output_dir=str(tmp_path))
    frame = pd.DataFrame({"bg_mM": x[0] / 18.018})
    # Preserve the existing adapter convention independently in each direction.
    np.testing.assert_allclose(model._glucose_mgdl(frame), x[0], rtol=1e-6)
    pred = model.predict(frame)
    np.testing.assert_allclose(
        pred, model.predict_arrays([x[0]])[0, 0] / 18.018, rtol=1e-6
    )
    assert pred.shape == (HOR,)
    assert 2.0 < float(np.mean(pred)) < 20.0  # plausible mmol/L, not mg/dL
    q = model.predict(frame, quantile_levels=[0.1, 0.5, 0.9])
    assert q.shape == (3, HOR)


def test_save_load_roundtrip(tmp_path):
    model = CgmJepaForecaster(_cfg())
    x = _contexts(64)
    model.fit(_table(), output_dir=str(tmp_path))
    expected = model.predict_arrays(list(x[:4]))
    model.save(str(tmp_path))
    loaded = CgmJepaForecaster.load(str(tmp_path))
    assert loaded.is_fitted
    np.testing.assert_allclose(loaded.predict_arrays(list(x[:4])), expected, atol=1e-5)


def test_checkpoint_rebuilds_non_default_encoder(tmp_path):
    model = CgmJepaForecaster(_cfg())
    # Swap in an encoder whose shape differs from the defaults
    model.net = model._build_net(CgmJepaEncoder(mlp_ratio=2.0, kernel_size=5))
    model.model, model.is_fitted = model.net, True
    x = _contexts(4)
    expected = model.predict_arrays(list(x))
    model.save(str(tmp_path))
    loaded = CgmJepaForecaster.load(str(tmp_path))
    assert loaded.net.encoder.config == model.net.encoder.config
    np.testing.assert_allclose(loaded.predict_arrays(list(x)), expected, atol=1e-5)


def test_untrained_head_predicts_last_value():
    model = CgmJepaForecaster(_cfg(quantile_levels=[0.1, 0.5, 0.9]))
    x = _contexts(4)
    out = model.predict_arrays(list(x), [0.1, 0.5, 0.9])
    expected = np.broadcast_to(x[:, -1, None, None], out.shape)
    np.testing.assert_allclose(out, expected, atol=1e-4)


def test_predicted_quantiles_never_cross(tmp_path):
    model = CgmJepaForecaster(_cfg(quantile_levels=[0.1, 0.5, 0.9]))
    x = _contexts(64)
    model.fit(_table(), output_dir=str(tmp_path))
    qs = model.predict_arrays(list(x), [0.1, 0.5, 0.9])
    assert (np.diff(qs, axis=1) >= 0).all()


def test_validation_split_and_early_stopping(tmp_path):
    model = CgmJepaForecaster(
        _cfg(num_epochs=30, early_stopping_patience=1, learning_rate=1.0)
    )
    metrics = model.fit(_table(), output_dir=str(tmp_path))
    hist = metrics["training_history"]
    assert len(hist["val_loss"]) == len(hist["train_loss"]) < 30  # stopped early
    assert metrics["best_val_loss"] == pytest.approx(min(hist["val_loss"]))


def test_a_cap_on_the_windows_draws_from_all_participants():
    model = CgmJepaForecaster(_cfg(max_train_windows=40))
    data = build_training_data(
        _table(10), min_length=CTX + HOR, early_stopping_participants=0.5
    )

    train, early_stopping, _ = model._prepare_training_data(data)

    for loader, series in ((train, data.train), (early_stopping, data.early_stopping)):
        first_steps = [one.frame["bg_mM"].to_numpy() * 18.018 for one in series]
        windows = loader.dataset.tensors[0].numpy()
        assert len(windows) == 40
        drawn_from = {
            i
            for i, values in enumerate(first_steps)
            if np.isin(windows[:, 0], values.astype(np.float32)).any()
        }
        assert drawn_from == set(range(5))


def test_the_config_no_longer_splits_the_data():
    """fit() holds participants out, by early_stopping_participants."""
    with pytest.raises(ValueError, match="val_fraction"):
        build_model_runtime_config("cgm_jepa", {"val_fraction": 0.2})
    assert "val_fraction" not in CgmJepaConfig().to_dict()


@pytest.mark.parametrize("batch", [False, True])
def test_the_forecast_reads_the_configured_glucose_column(batch):
    model = CgmJepaForecaster(_cfg(target_col="glucose"))
    model.is_fitted = True
    frame = pd.DataFrame(
        {"glucose": np.full(CTX, 6.0), "bg_mM": 1.0, "episode_id": "a"}
    )

    if batch:
        forecast = model.predict_batch(frame, episode_col="episode_id")["a"]
    else:
        forecast = model.predict(frame)

    # An untrained head repeats the last value.
    np.testing.assert_allclose(forecast, 6.0, rtol=1e-5)


def test_no_validation_when_nobody_is_held_out(tmp_path):
    model = CgmJepaForecaster(_cfg(early_stopping_participants=0))
    metrics = model.fit(_table(), output_dir=str(tmp_path))
    assert "val_loss" not in metrics["training_history"]
    assert metrics["best_val_loss"] is None
