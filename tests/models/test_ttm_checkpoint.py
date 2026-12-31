"""A TTM model saved with ``save()`` loads back with ``load()`` (#300)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.base.checkpoint_helpers import write_checkpoint_json

SAVED_SETTINGS = {
    "context_length": 512,
    "forecast_length": 12,
    "covariate_cols": ["iob"],
    "interval_mins": 15,
    "use_cpu": True,
}


class _SavableTTM:
    """Stand-in for TinyTimeMixer that saves and loads the way the real one does.

    ``save_pretrained`` writes the weights and TinyTimeMixer's own
    ``config.json`` into the directory it is given, over any ``config.json``
    already there.
    """

    HUB_CONFIG = {
        "model_type": "tinytimemixer",
        "context_length": 512,
        "adaptive_patching_levels": 3,
    }

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.config = SimpleNamespace(context_length=512)

    def parameters(self) -> list:
        return []

    def save_pretrained(self, save_directory) -> None:
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.safetensors").write_text(self.weights)
        (directory / "config.json").write_text(json.dumps(self.HUB_CONFIG))


def _get_model(model_path: str, **kwargs) -> _SavableTTM:
    directory = Path(model_path)
    if not directory.is_dir():
        return _SavableTTM(weights="pretrained")  # a model card on the hub
    hub_config = json.loads((directory / "config.json").read_text())
    if hub_config != _SavableTTM.HUB_CONFIG:
        raise ValueError(f"{directory / 'config.json'} is not a TinyTimeMixer config")
    return _SavableTTM(weights=(directory / "model.safetensors").read_text())


@pytest.fixture
def stand_in_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.models.ttm import model as ttm_model

    monkeypatch.setattr(ttm_model, "get_model", _get_model)


@pytest.fixture
def saved_model_dir(stand_in_weights: None, tmp_path: Path) -> str:
    """A directory holding a model saved with non-default settings and weights."""
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    model = TTMForecaster(TTMConfig(**SAVED_SETTINGS))
    model.model.weights = "fine-tuned"
    model_dir = str(tmp_path / "model.pt")
    model.save(model_dir)
    return model_dir


def test_save_keeps_the_wrapper_config_beside_the_library_files(
    saved_model_dir: str,
) -> None:
    from src.models.ttm import TTMConfig

    saved = Path(saved_model_dir)

    wrapper_config = json.loads((saved / "config.json").read_text())
    assert wrapper_config == TTMConfig(**SAVED_SETTINGS).to_dict()
    library_config = json.loads((saved / "hf_model" / "config.json").read_text())
    assert library_config == _SavableTTM.HUB_CONFIG
    assert not (saved / "model.safetensors").exists()


def test_a_saved_model_loads_with_no_config_given(saved_model_dir: str) -> None:
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    loaded = TTMForecaster.load(saved_model_dir)

    assert loaded.config == TTMConfig(**SAVED_SETTINGS)
    assert loaded.model.weights == "fine-tuned"


def test_a_checkpoint_with_the_library_files_at_the_top_level_does_not_load(
    stand_in_weights: None, tmp_path: Path
) -> None:
    """The layout before #300. It must not load the pretrained model instead."""
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    _SavableTTM(weights="fine-tuned").save_pretrained(tmp_path)

    with pytest.raises(FileNotFoundError, match="hf_model"):
        TTMForecaster.load(str(tmp_path), TTMConfig(**SAVED_SETTINGS))


def test_a_config_json_that_is_not_the_wrappers_is_named_as_such(
    stand_in_weights: None, tmp_path: Path
) -> None:
    """Before #300 the top-level ``config.json`` was TinyTimeMixer's own."""
    from src.models.ttm.model import TTMForecaster

    _SavableTTM(weights="fine-tuned").save_pretrained(tmp_path)

    with pytest.raises(ValueError, match="adaptive_patching_levels"):
        TTMForecaster.load(str(tmp_path))


def test_ttm_config_round_trips_through_its_dict() -> None:
    from src.models.ttm import TTMConfig

    config = TTMConfig(**SAVED_SETTINGS)

    assert TTMConfig.from_dict(config.to_dict()) == config


def test_a_config_dict_with_an_unknown_setting_is_rejected(tmp_path: Path) -> None:
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    payload = {**TTMConfig(**SAVED_SETTINGS).to_dict(), "resolution_min": 5}
    write_checkpoint_json(str(tmp_path / "config.json"), payload)

    with pytest.raises(ValueError, match="resolution_min"):
        TTMForecaster.load(str(tmp_path))


# --- With the real weights ---------------------------------------------------


def _panel(n_patients: int = 3, n_rows: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.concat(
        pd.DataFrame(
            {
                "patient_id": str(patient_id),
                "datetime": pd.date_range("2024-01-01", periods=n_rows, freq="5min"),
                "bg_mM": np.clip(
                    7.5
                    + np.sin(np.arange(n_rows) * 0.05) * 2
                    + rng.normal(0, 0.5, n_rows),
                    3.0,
                    20.0,
                ),
                "iob": np.clip(rng.exponential(2.0, n_rows), 0, 10),
            }
        )
        for patient_id in range(1, n_patients + 1)
    )


def _assert_same_weights(loaded, saved) -> None:
    loaded_state, saved_state = loaded.model.state_dict(), saved.model.state_dict()
    assert loaded_state.keys() == saved_state.keys()
    for name, tensor in saved_state.items():
        assert torch.equal(loaded_state[name], tensor), name


@pytest.mark.slow
def test_a_real_zero_shot_model_saves_and_loads(tmp_path: Path) -> None:
    """Forecast length 12: the weights are a revision other than ``main``."""
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    model = TTMForecaster(
        TTMConfig(
            forecast_length=12,
            training_mode="zero_shot",
            num_epochs=0,
            covariate_cols=["iob"],
            use_cpu=True,
            fp16=False,
        )
    )
    model_dir = str(tmp_path / "model.pt")
    model.save(model_dir)

    loaded = TTMForecaster.load(model_dir)

    assert loaded.config == model.config
    wrapper_config = json.loads((Path(model_dir) / "config.json").read_text())
    assert wrapper_config == model.config.to_dict()
    _assert_same_weights(loaded, model)
    window = _panel(n_patients=1).tail(512)
    # Equal weights; two instances differ in the last float32 digit on the CPU.
    np.testing.assert_allclose(loaded.predict(window), model.predict(window), rtol=1e-6)


@pytest.mark.slow
def test_a_real_fine_tuned_model_saves_and_loads(tmp_path: Path) -> None:
    """Both the directory ``fit()`` wrote and the one ``save()`` wrote load."""
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    model = TTMForecaster(
        TTMConfig(
            num_epochs=1,
            batch_size=32,
            learning_rate=1e-3,
            warmup_steps=0,
            covariate_cols=["iob"],
            use_cpu=True,
            fp16=False,
            dataloader_num_workers=0,
        )
    )
    panel = _panel()
    fit_dir = tmp_path / "run"
    model.fit(panel, output_dir=str(fit_dir))
    saved_dir = fit_dir / "model.pt"
    model.save(str(saved_dir))
    window = panel[panel["patient_id"] == "1"].tail(512)
    expected = model.predict(window)

    for directory in (fit_dir, saved_dir):
        loaded = TTMForecaster.load(str(directory))

        assert loaded.config == model.config
        assert loaded.is_fitted
        _assert_same_weights(loaded, model)
        np.testing.assert_allclose(loaded.predict(window), expected, rtol=1e-6)
