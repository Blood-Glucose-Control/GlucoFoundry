"""MOMENT trains with the ``loss_function`` and ``fp16`` its config gives (#297).

``MOMENTPipeline`` is replaced by a stand-in that can be trained, so these tests
run in any venv. Mixed precision needs a GPU: the tests of it skip without one.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from src.models.moment import model as moment_model
from src.models.moment.config import MomentConfig
from src.models.moment.model import MomentForecaster

#: The glucose of every participant, and what the untrained stand-in forecasts.
GLUCOSE = 10.0
UNTRAINED_FORECAST = 7.0
#: Each loss of a forecast that is 3 mmol/L too low at every step.
LOSS_OF_THE_UNTRAINED_FORECAST = {"mse": 9.0, "mae": 3.0, "huber": 2.5}

needs_a_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="mixed precision needs a GPU"
)


class _TrainableMoment(torch.nn.Module):
    """Stand-in for MOMENTPipeline: it learns one level and forecasts that."""

    def __init__(self) -> None:
        super().__init__()
        self.level = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.constant_(self.level.weight, UNTRAINED_FORECAST)
        #: The precision the layer computed in, for training and for forecasts.
        self.computed_in: dict[bool, set[torch.dtype]] = {True: set(), False: set()}

    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> "_TrainableMoment":
        return cls()

    def init(self) -> None:
        pass

    def forecast(self, *, x_enc: torch.Tensor, input_mask: torch.Tensor):
        level = self.level(torch.ones_like(x_enc).unsqueeze(-1)).squeeze(-1)
        self.computed_in[self.training].add(level.dtype)
        # MOMENT's last step, undoing its normalization, is in full precision.
        return SimpleNamespace(forecast=level.float())


@pytest.fixture(autouse=True)
def _stand_in_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        moment_model, "_optional_moment_import", lambda: _TrainableMoment
    )


def _model(**settings) -> MomentForecaster:
    """One batch an epoch, and steps too small to change the loss."""
    defaults = {
        "context_length": 16,
        "forecast_length": 4,
        "batch_size": 4096,
        "num_epochs": 1,
        "learning_rate": 1e-9,
        "use_cpu": True,
    }
    return MomentForecaster(MomentConfig(**{**defaults, **settings}))


def _training_data() -> pd.DataFrame:
    """Three participants: ``fit()`` holds out one and learns from two."""
    times = pd.date_range("2024-01-01 06:00", periods=100, freq="5min")
    return pd.concat(
        pd.DataFrame({"patient_id": f"p{i}", "datetime": times, "bg_mM": GLUCOSE})
        for i in range(3)
    )


def _fit(model: MomentForecaster, run_dir: Path) -> list[dict[str, float]]:
    """The losses of each epoch."""
    model.fit(_training_data(), output_dir=str(run_dir))
    return json.loads((run_dir / "training_history.json").read_text())


# --- loss_function -----------------------------------------------------------


@pytest.mark.parametrize("loss_function", sorted(LOSS_OF_THE_UNTRAINED_FORECAST))
def test_it_trains_and_picks_the_best_epoch_with_the_configured_loss(
    loss_function: str, tmp_path: Path
) -> None:
    (epoch,) = _fit(_model(loss_function=loss_function), tmp_path)

    expected = LOSS_OF_THE_UNTRAINED_FORECAST[loss_function]
    assert epoch["train_loss"] == pytest.approx(expected, rel=1e-4)
    assert epoch["val_loss"] == pytest.approx(expected, rel=1e-4)


def test_the_default_loss_is_mse(tmp_path: Path) -> None:
    (epoch,) = _fit(_model(), tmp_path)

    assert epoch["train_loss"] == pytest.approx(9.0, rel=1e-4)


def test_a_loss_moment_does_not_have_is_an_error() -> None:
    with pytest.raises(ValueError, match="loss_function.*huber.*mae.*mse.*pinball"):
        MomentConfig(loss_function="pinball")


# --- fp16 --------------------------------------------------------------------


@pytest.mark.parametrize("fp16", [True, False])
def test_on_the_cpu_it_trains_in_full_precision(fp16: bool, tmp_path: Path) -> None:
    """fp16 is on by default, also in a config for the CPU."""
    model = _model(fp16=fp16, use_cpu=True)

    _fit(model, tmp_path)

    assert model.model.computed_in[True] == {torch.float32}


@needs_a_gpu
@pytest.mark.parametrize(
    ("settings", "precision"),
    [
        ({}, torch.float16),
        ({"fp16": True}, torch.float16),
        ({"fp16": False}, torch.float32),
    ],
    ids=["default", "on", "off"],
)
def test_on_a_gpu_fp16_sets_the_precision_it_trains_in(
    settings: dict[str, bool], precision: torch.dtype, tmp_path: Path
) -> None:
    model = _model(use_cpu=False, **settings)

    _fit(model, tmp_path)

    assert model.model.computed_in[True] == {precision}


@needs_a_gpu
def test_the_best_epoch_is_picked_in_the_precision_it_forecasts_in(
    tmp_path: Path,
) -> None:
    model = _model(use_cpu=False, fp16=True)

    _fit(model, tmp_path)
    model.predict(_training_data().head(16))

    assert model.model.computed_in[False] == {torch.float32}


@needs_a_gpu
def test_fp16_trains_to_the_same_level_as_full_precision(tmp_path: Path) -> None:
    settings = {"use_cpu": False, "learning_rate": 0.05, "num_epochs": 20}
    levels = {}
    for fp16 in (True, False):
        model = _model(fp16=fp16, **settings)
        _fit(model, tmp_path / str(fp16))
        levels[fp16] = model.model.level.weight.item()

    assert levels[False] > UNTRAINED_FORECAST + 0.3
    assert levels[True] == pytest.approx(levels[False], abs=0.02)


@needs_a_gpu
def test_fp16_clips_the_gradients_at_their_own_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mixed precision scales the loss up, and with it the gradients."""
    norms = []
    clip = torch.nn.utils.clip_grad_norm_

    def _record(parameters, max_norm, **kwargs):
        norms.append(clip(parameters, max_norm, **kwargs).item())
        return norms[-1]

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _record)

    _fit(_model(use_cpu=False, fp16=True, num_epochs=8), tmp_path)

    # The slope of (level - glucose)^2 at 7 is 2 * -3. The first norms are
    # infinite: the scale starts too high for a gradient of this size.
    finite = [norm for norm in norms if math.isfinite(norm)]
    assert finite == [pytest.approx(6.0, rel=1e-2)] * len(finite)
    assert finite


@needs_a_gpu
def test_a_step_whose_gradients_overflow_changes_nothing(tmp_path: Path) -> None:
    """The step is skipped, and the learning rate schedule waits for it too.

    The first gradients here overflow: the scale starts too high for them.
    """
    epochs = 8
    model = _model(use_cpu=False, fp16=True, num_epochs=epochs, learning_rate=0.05)
    weight = model.model.level.weight
    weight_before_step = []
    overflowed = []

    def _record(gradient: torch.Tensor) -> None:
        weight_before_step.append(weight.item())
        overflowed.append(not gradient.isfinite().all().item())

    weight.register_hook(_record)

    _fit(model, tmp_path)

    assert any(overflowed) and not all(overflowed)
    changed = [b != a for a, b in itertools.pairwise(weight_before_step)]
    assert changed == [not skipped for skipped in overflowed[:-1]]
    optimizer = torch.load(tmp_path / "final_model.pt", weights_only=False)[
        "optimizer_state_dict"
    ]
    taken = overflowed.count(False)
    assert {int(s["step"]) for s in optimizer["state"].values()} == {taken}
    # The schedule is a cosine from the learning rate to 0 over all the steps.
    assert optimizer["param_groups"][0]["lr"] == pytest.approx(
        0.05 * (1 + math.cos(math.pi * taken / epochs)) / 2
    )
