# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0
"""Moirai-2.0 / Moirai-MoE PEFT-LoRA fine-tune forecaster (private sweep use)."""

from typing import TYPE_CHECKING, Any

from .config import Moirai2Config

if TYPE_CHECKING:
    from .model import Moirai2LoraForecaster

__all__ = ["Moirai2Config", "Moirai2LoraForecaster"]


def __getattr__(name: str) -> Any:
    """Import the model on first use: it needs uni2ts and gluonts, the config does not."""
    if name == "Moirai2LoraForecaster":
        from .model import Moirai2LoraForecaster

        return Moirai2LoraForecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
