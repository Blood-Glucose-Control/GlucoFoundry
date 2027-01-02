# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Search space for the Chronos-2 nocturnal sweep."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import optuna


@dataclass
class Chronos2SearchSpaceBounds:
    """Tunable bounds for the Chronos-2 search space."""

    model_path: str = "autogluon/chronos-2"
    context_min: int = 128
    context_max: int = 512
    context_step: int = 128
    lr_min: float = 1e-6
    lr_max: float = 1e-4
    max_steps_choices: Tuple[int, ...] = (1000, 5000, 10000)
    batch_size_choices: Tuple[int, ...] = (128, 256)

    def suggest(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Suggest one Chronos-2 configuration for a trial."""
        point = {
            "model_path": self.model_path,
            "training_mode": "fine_tune",
            "context_length": trial.suggest_int(
                "context_length",
                self.context_min,
                self.context_max,
                step=self.context_step,
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", self.lr_min, self.lr_max, log=True
            ),
            "max_steps": trial.suggest_categorical(
                "max_steps", list(self.max_steps_choices)
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", list(self.batch_size_choices)
            ),
        }
        return point
