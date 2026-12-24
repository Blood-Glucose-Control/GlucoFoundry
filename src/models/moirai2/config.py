# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0
"""Config for the Moirai-2.0 / Moirai-MoE LoRA forecaster."""

from __future__ import annotations

from typing import Any

from src.models.moirai.config import MoiraiConfig

DEFAULT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj")


class Moirai2Config(MoiraiConfig):
    """``MoiraiConfig`` that also retains the Moirai-2/MoE LoRA sweep knobs.

    ``MoiraiConfig.__init__`` silently drops unknown kwargs, so the LoRA/variant
    keys are re-attached here after the base init.
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("model_path", "Salesforce/moirai-2.0-R-small")
        super().__init__(**kwargs)
        self.model_type = "moirai2"
        self.variant: str = kwargs.get("variant", "moirai2")
        self.lora_r: int = int(kwargs.get("lora_r", 16))
        self.lora_alpha: int = int(kwargs.get("lora_alpha", 32))
        self.lora_dropout: float = float(kwargs.get("lora_dropout", 0.05))
        self.lora_target_modules: list[str] = list(
            kwargs.get("lora_target_modules", DEFAULT_LORA_TARGETS)
        )
