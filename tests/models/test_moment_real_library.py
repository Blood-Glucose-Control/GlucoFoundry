"""MOMENT with the real ``momentfm`` library (#302).

The other MOMENT tests replace ``MOMENTPipeline`` with a stand-in. These run the
real one, because what they check depends on what the library does: what
``save_pretrained`` writes, which parameters it freezes, and that
``state_dict()`` returns the live weights.

They use ``AutonLab/MOMENT-1-small`` from the Hugging Face hub (about 145 MB,
downloaded once), on CPU, with a few short made-up series. They skip only when
``momentfm`` is not installed. Run them with ``make test-moment``.
"""

import shutil
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("momentfm")

from src.models.moment.config import MomentConfig  # noqa: E402
from src.models.moment.model import MomentForecaster  # noqa: E402

MODEL_PATH = "AutonLab/MOMENT-1-small"
CONTEXT_LENGTH = 64
#: Context plus forecast is a whole number of MOMENT's 8-step patches.
FORECAST_LENGTH = 16
#: The parameters of MOMENT's output layer, the only part momentfm leaves
#: trainable unless it is told otherwise.
HEAD = {"head.linear.weight", "head.linear.bias"}


@pytest.fixture(autouse=True)
def _remove_what_the_test_wrote(tmp_path: Path) -> Iterator[None]:
    """A saved MOMENT-1-small is about 150 MB, and a test writes up to three.

    pytest keeps the directories of its last three runs, which is too much to
    leave in ``/tmp``.
    """
    yield
    shutil.rmtree(tmp_path, ignore_errors=True)


def _series(seed: int, steps: int = 200) -> pd.DataFrame:
    """Made-up 5-minute glucose without gaps."""
    rng = np.random.default_rng(seed)
    t = np.arange(steps)
    glucose = 7.0 + 2.0 * np.sin(t / 12.0 + seed) + 0.2 * rng.standard_normal(steps)
    index = pd.date_range("2024-01-01 06:00", periods=steps, freq="5min")
    return pd.DataFrame({"bg_mM": glucose}, index=index)


def _training_data() -> pd.DataFrame:
    """Three participants: ``fit()`` holds out one and learns from two."""
    return pd.concat(
        [_series(seed).assign(patient_id=f"p{seed}") for seed in range(3)]
    ).rename_axis("datetime")


def _context(seed: int = 7) -> pd.DataFrame:
    return _series(seed, steps=CONTEXT_LENGTH)


def _model(**settings) -> MomentForecaster:
    torch.manual_seed(0)
    return MomentForecaster(
        MomentConfig(
            model_path=MODEL_PATH,
            context_length=CONTEXT_LENGTH,
            forecast_length=FORECAST_LENGTH,
            batch_size=8,
            use_cpu=True,
            **settings,
        )
    )


def _weights(model: MomentForecaster) -> dict[str, torch.Tensor]:
    """A copy of every tensor in the model's state."""
    assert model.model is not None
    return {
        name: tensor.detach().clone()
        for name, tensor in model.model.state_dict().items()
    }


def _differing(
    before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]
) -> set[str]:
    """The names of the tensors that are not the same in the two states."""
    assert before.keys() == after.keys()
    return {name for name in before if not torch.equal(before[name], after[name])}


def _change_the_head(model: MomentForecaster) -> None:
    """Give the model weights that are not the pretrained ones."""
    assert model.model is not None
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.model.named_parameters():
            if name in HEAD:
                parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))


def test_the_real_library_is_the_one_under_test() -> None:
    from momentfm import MOMENTPipeline

    assert isinstance(_model().model, MOMENTPipeline)


def test_a_zero_shot_forecast_has_the_forecast_length_and_is_finite() -> None:
    model = _model(training_mode="zero_shot")

    forecast = model.predict(_context())

    assert forecast.shape == (FORECAST_LENGTH,)
    assert np.isfinite(forecast).all()


def test_a_zero_shot_batch_forecast_has_one_forecast_per_episode() -> None:
    model = _model(training_mode="zero_shot")
    episodes = pd.concat(
        [_context(seed).assign(episode_id=f"ep_{seed}") for seed in range(3)]
    )

    forecasts = model.predict_batch(episodes, episode_col="episode_id")

    assert sorted(forecasts) == ["ep_0", "ep_1", "ep_2"]
    for forecast in forecasts.values():
        assert forecast.shape == (FORECAST_LENGTH,)
        assert np.isfinite(forecast).all()


def test_a_saved_model_loads_with_its_settings_weights_and_forecast(
    tmp_path: Path,
) -> None:
    model = _model(training_mode="zero_shot", window_stride=8)
    pretrained = _weights(model)
    _change_the_head(model)
    saved = _weights(model)
    assert _differing(pretrained, saved) == HEAD
    model_dir = str(tmp_path / "model.pt")

    model.save(model_dir)
    loaded = MomentForecaster.load(model_dir)

    assert loaded.config.to_dict() == model.config.to_dict()
    assert _differing(saved, _weights(loaded)) == set()
    np.testing.assert_allclose(
        loaded.predict(_context()), model.predict(_context()), rtol=1e-6
    )


def test_a_fine_tune_with_the_backbone_frozen_changes_only_the_head(
    tmp_path: Path,
) -> None:
    model = _model(freeze_backbone=True, num_epochs=2)
    before = _weights(model)

    model.fit(_training_data(), output_dir=str(tmp_path / "run"))

    assert _differing(before, _weights(model)) == HEAD


def test_the_directory_fit_wrote_loads_with_the_trained_weights(
    tmp_path: Path,
) -> None:
    model = _model(num_epochs=2)
    pretrained = _weights(model)
    run_dir = str(tmp_path / "run")

    model.fit(_training_data(), output_dir=run_dir)
    loaded = MomentForecaster.load(run_dir)

    trained = _weights(model)
    assert _differing(pretrained, trained) != set()
    assert loaded.config.to_dict() == model.config.to_dict()
    assert _differing(trained, _weights(loaded)) == set()
    np.testing.assert_allclose(
        loaded.predict(_context()), model.predict(_context()), rtol=1e-6
    )
