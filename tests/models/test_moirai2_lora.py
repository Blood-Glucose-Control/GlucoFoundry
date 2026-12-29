"""Moirai 2 / Moirai-MoE LoRA adapters need ``peft`` in the Moirai venv (#296).

No weights are loaded: the adapters are added to a small stand-in module.
``peft`` is not guarded with ``importorskip``, so a Moirai environment built
without it fails here instead of skipping.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

pytest.importorskip("gluonts")
pytest.importorskip("uni2ts")


class ResidualBlock(nn.Module):
    """Named like uni2ts's block, which ``_lora_wrap`` must leave alone."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(4, 4)


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.k_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)
        self.out_proj = nn.Linear(4, 4)


class _StandInModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj = ResidualBlock()
        self.self_attn = _Attention()
        self.out_proj = ResidualBlock()


def _forecaster(monkeypatch: pytest.MonkeyPatch, variant: str) -> Any:
    from src.models.moirai2.config import (  # pyright: ignore[reportMissingImports]
        Moirai2Config,
    )
    from src.models.moirai2.model import (  # pyright: ignore[reportMissingImports]
        Moirai2LoraForecaster,
    )

    def _no_weights(self: Any) -> Any:
        self.model = SimpleNamespace(module=_StandInModule())
        return self.model

    monkeypatch.setattr(Moirai2LoraForecaster, "_initialize_model", _no_weights)
    return Moirai2LoraForecaster(
        Moirai2Config(variant=variant, context_length=4, forecast_length=2, lora_r=2)
    )


@pytest.mark.parametrize("variant", ["moirai2", "moirai_moe"])
def test_lora_wrap_adds_adapters_to_the_attention_projections(
    monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    model = _forecaster(monkeypatch, variant)

    wrapped = model._lora_wrap(_StandInModule())

    trainable = {n for n, p in wrapped.named_parameters() if p.requires_grad}
    assert trainable, "LoRA added no trainable parameters"
    assert all("lora_" in name for name in trainable)
    adapted = {name.split(".lora_")[0].rsplit(".", 1)[-1] for name in trainable}
    # ``out_proj`` is left out of this check: the real Moirai 2 module gets no
    # adapter on its attention ``out_proj`` and the Moirai-MoE module does.
    assert {"q_proj", "k_proj", "v_proj"} <= adapted
    # The top-level ResidualBlocks are never wrapped.
    assert all(".self_attn." in name for name in trainable)


def test_merged_lora_module_keeps_the_original_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, "moirai2")

    merged = model._lora_wrap(_StandInModule()).merge_and_unload()

    assert isinstance(merged, _StandInModule)
    assert isinstance(merged.self_attn.q_proj, nn.Linear)
    assert not any("lora_" in name for name, _ in merged.named_parameters())
    assert torch.isfinite(merged.self_attn.q_proj.weight).all()
