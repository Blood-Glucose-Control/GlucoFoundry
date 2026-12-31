"""MOMENT with the real ``momentfm`` library (#302).

The other MOMENT tests replace ``MOMENTPipeline`` with a stand-in. These run the
real one, because what they check depends on what the library does: what
``save_pretrained`` writes, which parameters it freezes, and that
``state_dict()`` returns the live weights.

They use ``AutonLab/MOMENT-1-small`` from the Hugging Face hub (about 145 MB,
downloaded once), on CPU, with a few short made-up series. They skip only when
``momentfm`` is not installed, but for the test of mixed precision, which needs
a GPU. Run them with ``make test-moment``.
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
#: The T5 encoder's token table. MOMENT gives the encoder patch embeddings, so
#: the table is never used, gets no gradient and never changes.
NEVER_USED = {"encoder.embed_tokens.weight"}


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


def _model(*, use_cpu: bool = True, **settings) -> MomentForecaster:
    torch.manual_seed(0)
    return MomentForecaster(
        MomentConfig(
            model_path=MODEL_PATH,
            context_length=CONTEXT_LENGTH,
            forecast_length=FORECAST_LENGTH,
            batch_size=8,
            use_cpu=use_cpu,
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


def _parameters(model: MomentForecaster) -> set[str]:
    assert model.model is not None
    return {name for name, _ in model.model.named_parameters()}


def _trainable(model: MomentForecaster) -> set[str]:
    """The names of the parameters that training may change."""
    assert model.model is not None
    return {
        name
        for name, parameter in model.model.named_parameters()
        if parameter.requires_grad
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


def test_a_fine_tune_with_the_backbone_unfrozen_changes_the_backbone_too(
    tmp_path: Path,
) -> None:
    model = _model(freeze_backbone=False, num_epochs=1)
    before = _weights(model)

    model.fit(_training_data(), output_dir=str(tmp_path / "run"))

    changed = _differing(before, _weights(model))
    assert changed == _parameters(model) - NEVER_USED
    assert any(name.startswith("encoder.") for name in changed)
    assert any(name.startswith("patch_embedding.") for name in changed)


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


# --- Which epoch a fine-tuned model holds (#301) -----------------------------

#: Validation losses for three epochs: the second is the best, the last is not.
EPOCH_LOSSES = [1.0, 0.5, 2.0]
BEST_EPOCH = 2


class _FineTune:
    """A three-epoch fine-tune whose second epoch is the best."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.model = _model(num_epochs=len(EPOCH_LOSSES))
        #: The model's weights at the end of each epoch.
        self.weights_after_epoch: list[dict[str, torch.Tensor]] = []
        losses = iter(EPOCH_LOSSES)

        def _scripted_validation_loss(val_loader, loss_fn) -> float:
            # Called once at the end of each epoch.
            self.weights_after_epoch.append(_weights(self.model))
            return next(losses)

        self.model._compute_validation_loss = _scripted_validation_loss  # type: ignore[method-assign]
        self.metrics = self.model.fit(_training_data(), output_dir=str(run_dir))

    @property
    def best_weights(self) -> dict[str, torch.Tensor]:
        return self.weights_after_epoch[BEST_EPOCH - 1]

    @property
    def last_weights(self) -> dict[str, torch.Tensor]:
        return self.weights_after_epoch[-1]

    def checkpoint(self, filename: str) -> dict:
        return torch.load(self.run_dir / filename, weights_only=False)


@pytest.fixture(scope="module")
def fine_tune(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_FineTune]:
    run_dir = tmp_path_factory.mktemp("moment_fine_tune")
    yield _FineTune(run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)


def test_training_goes_on_changing_the_weights_after_the_best_epoch(
    fine_tune: _FineTune,
) -> None:
    """Otherwise the tests below could not tell the best epoch from the last."""
    assert len(fine_tune.weights_after_epoch) == len(EPOCH_LOSSES)
    assert _differing(fine_tune.best_weights, fine_tune.last_weights) == HEAD


def test_best_model_pt_holds_the_best_epochs_weights(fine_tune: _FineTune) -> None:
    best = fine_tune.checkpoint("best_model.pt")

    assert best["epoch"] == BEST_EPOCH
    assert best["loss"] == EPOCH_LOSSES[BEST_EPOCH - 1]
    assert _differing(fine_tune.best_weights, best["model_state_dict"]) == set()


def test_best_model_pt_holds_the_best_epochs_optimizer_state(
    fine_tune: _FineTune,
) -> None:
    """Sixteen training windows in batches of eight: two steps an epoch."""
    optimizer_state = fine_tune.checkpoint("best_model.pt")["optimizer_state_dict"]

    steps = {int(state["step"]) for state in optimizer_state["state"].values()}
    assert steps == {2 * BEST_EPOCH}


def test_final_model_pt_holds_the_last_epochs_weights(fine_tune: _FineTune) -> None:
    final = fine_tune.checkpoint("final_model.pt")

    assert final["epoch"] == len(EPOCH_LOSSES)
    assert _differing(fine_tune.last_weights, final["model_state_dict"]) == set()


def test_after_fit_the_model_holds_the_best_epochs_weights(
    fine_tune: _FineTune,
) -> None:
    assert _differing(fine_tune.best_weights, _weights(fine_tune.model)) == set()


def test_fit_reports_the_epoch_the_model_holds(fine_tune: _FineTune) -> None:
    assert fine_tune.metrics["train_metrics"]["best_epoch"] == BEST_EPOCH


def test_a_model_saved_after_fit_holds_the_best_epochs_weights(
    fine_tune: _FineTune, tmp_path: Path
) -> None:
    model_dir = str(tmp_path / "model.pt")

    fine_tune.model.save(model_dir)
    loaded = MomentForecaster.load(model_dir)

    assert _differing(fine_tune.best_weights, _weights(loaded)) == set()


def test_the_directory_fit_wrote_loads_with_the_best_epochs_weights(
    fine_tune: _FineTune,
) -> None:
    loaded = MomentForecaster.load(str(fine_tune.run_dir))

    assert _differing(fine_tune.best_weights, _weights(loaded)) == set()
    np.testing.assert_allclose(
        loaded.predict(_context()), fine_tune.model.predict(_context()), rtol=1e-6
    )


# --- freeze_backbone decides which parameters train (#297) -------------------


def _expected_trainable(model: MomentForecaster, freeze_backbone: bool) -> set[str]:
    return HEAD if freeze_backbone else _parameters(model)


def test_the_backbone_is_frozen_by_default() -> None:
    model = _model()

    assert model.config.freeze_backbone is True
    assert _trainable(model) == HEAD


def test_freeze_backbone_true_leaves_only_the_head_trainable() -> None:
    assert _trainable(_model(freeze_backbone=True)) == HEAD


def test_freeze_backbone_false_makes_every_parameter_trainable() -> None:
    model = _model(freeze_backbone=False)

    trainable = _trainable(model)
    assert trainable == _parameters(model)
    assert len(trainable) > len(HEAD)


@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_a_model_loaded_from_save_trains_what_its_setting_says(
    freeze_backbone: bool, tmp_path: Path
) -> None:
    model_dir = str(tmp_path / "model.pt")
    _model(freeze_backbone=freeze_backbone).save(model_dir)

    loaded = MomentForecaster.load(model_dir)

    assert loaded.config.freeze_backbone is freeze_backbone
    assert _trainable(loaded) == _expected_trainable(loaded, freeze_backbone)


@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_a_model_loaded_from_the_directory_fit_wrote_trains_what_its_setting_says(
    freeze_backbone: bool, tmp_path: Path
) -> None:
    run_dir = str(tmp_path / "run")
    model = _model(freeze_backbone=freeze_backbone, num_epochs=1)
    model.fit(_training_data(), output_dir=run_dir)

    loaded = MomentForecaster.load(run_dir)

    assert loaded.config.freeze_backbone is freeze_backbone
    assert _trainable(loaded) == _expected_trainable(loaded, freeze_backbone)


# --- Mixed precision (#297) --------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed precision needs a GPU")
@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_the_real_network_learns_in_mixed_precision(
    freeze_backbone: bool, tmp_path: Path
) -> None:
    """Its encoder is a T5, and some T5 weights overflow in half precision."""
    model = _model(
        use_cpu=False,
        fp16=True,
        freeze_backbone=freeze_backbone,
        num_epochs=15,
        learning_rate=1e-3,
    )
    assert model.model is not None
    trained_in = set()
    model.model.head.register_forward_hook(
        lambda head, _, output: trained_in.add(output.dtype) if head.training else None
    )
    before = _weights(model)

    metrics = model.fit(_training_data(), output_dir=str(tmp_path / "run"))

    assert trained_in == {torch.float16}
    trained = HEAD if freeze_backbone else _parameters(model) - NEVER_USED
    assert _differing(before, _weights(model)) == trained
    val_loss = [epoch["val_loss"] for epoch in metrics["training_history"]]
    assert np.isfinite(val_loss).all()
    assert min(val_loss) < 0.75 * val_loss[0]
