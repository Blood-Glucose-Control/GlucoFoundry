"""``freeze_backbone`` decides which TTM weights a fine-tune trains (#297)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

ALL_PARTS = {"backbone", "decoder", "head"}
WITHOUT_BACKBONE = {"decoder", "head"}


class _Weights(torch.nn.Module):
    """Stands in for TinyTimeMixer: the same three parts, one layer each."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(context_length=512)
        for part in sorted(ALL_PARTS):
            self.add_module(part, torch.nn.Linear(1, 1))


def _part(name: str) -> str:
    return name.split(".")[0]


def _trainable_parts(model) -> set[str]:
    """The parts with a trainable parameter. No part may be trainable in part."""
    parameters = list(model.model.named_parameters())
    trainable = {_part(name) for name, p in parameters if p.requires_grad}
    frozen = {_part(name) for name, p in parameters if not p.requires_grad}
    assert not trainable & frozen
    return trainable


@pytest.mark.parametrize(
    ("settings", "trainable"),
    [
        ({}, ALL_PARTS),
        ({"freeze_backbone": True}, WITHOUT_BACKBONE),
        ({"training_mode": "zero_shot", "num_epochs": 0}, set()),
    ],
    ids=["default", "freeze_backbone", "zero_shot"],
)
def test_the_config_decides_which_parts_are_trainable(
    monkeypatch: pytest.MonkeyPatch, settings: dict, trainable: set[str]
) -> None:
    from src.models.ttm import TTMConfig
    from src.models.ttm import model as ttm_model
    from src.models.ttm.model import TTMForecaster

    monkeypatch.setattr(ttm_model, "get_model", lambda **kwargs: _Weights())

    assert _trainable_parts(TTMForecaster(TTMConfig(**settings))) == trainable


# --- With the real weights ---------------------------------------------------


def _forecaster(freeze_backbone: bool):
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    return TTMForecaster(
        TTMConfig(
            freeze_backbone=freeze_backbone,
            num_epochs=1,
            batch_size=32,
            learning_rate=1e-3,
            warmup_steps=0,
            use_cpu=True,
            fp16=False,
            dataloader_num_workers=0,
        )
    )


def _panel() -> pd.DataFrame:
    """Two made-up patients, 800 five-minute steps each."""
    steps = np.arange(800)
    return pd.concat(
        pd.DataFrame(
            {
                "patient_id": patient_id,
                "datetime": pd.date_range("2024-01-01", periods=800, freq="5min"),
                "bg_mM": 7.5 + 2 * np.sin(steps * 0.05 + phase),
            }
        )
        for phase, patient_id in enumerate(["a", "b"])
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("freeze_backbone", "trained"), [(False, ALL_PARTS), (True, WITHOUT_BACKBONE)]
)
def test_a_fine_tune_changes_only_the_parts_that_are_not_frozen(
    tmp_path: Path, freeze_backbone: bool, trained: set[str]
) -> None:
    model = _forecaster(freeze_backbone)
    # The state holds the buffers too: a frozen part must keep those as well.
    before = {name: t.clone() for name, t in model.model.state_dict().items()}

    model.fit(_panel(), output_dir=str(tmp_path))

    after = model.model.state_dict()
    changed = {_part(n) for n, t in before.items() if not torch.equal(after[n], t)}
    assert changed == trained


@pytest.mark.slow
@pytest.mark.parametrize(
    ("freeze_backbone", "trainable"), [(False, ALL_PARTS), (True, WITHOUT_BACKBONE)]
)
def test_a_loaded_model_can_train_what_its_setting_says(
    tmp_path: Path, freeze_backbone: bool, trainable: set[str]
) -> None:
    """``load()`` replaces the weights, so it has to freeze them again."""
    from src.models.ttm.model import TTMForecaster

    _forecaster(freeze_backbone).save(str(tmp_path / "model.pt"))

    loaded = TTMForecaster.load(str(tmp_path / "model.pt"))

    assert _trainable_parts(loaded) == trainable
