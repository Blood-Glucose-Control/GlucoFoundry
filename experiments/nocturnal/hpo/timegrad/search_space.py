# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Search space for the TimeGrad nocturnal sweep."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import optuna


@dataclass
class TimeGradSearchSpaceBounds:
    """Tunable bounds for the TimeGrad search space."""

    context_choices: Tuple[int, ...] = (288, 512)
    num_cells_choices: Tuple[int, ...] = (100, 150, 200)
    num_layers_min: int = 2
    num_layers_max: int = 3
    residual_layers_choices: Tuple[int, ...] = (8, 12)
    residual_channels_choices: Tuple[int, ...] = (8, 16)
    diff_steps_choices: Tuple[int, ...] = (20, 100)
    lr_min: float = 1e-4
    lr_max: float = 1e-3
    num_epochs_choices: Tuple[int, ...] = (10, 20)
    # Not tuned: the batches that make one epoch, and the sample paths drawn
    # per forecast. Here so a smoke run can lower them.
    num_batches_per_epoch: int = 1000
    num_samples: int = 50

    def suggest(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Suggest one TimeGrad configuration for a trial."""
        return {
            "context_length": trial.suggest_categorical(
                "context_length", list(self.context_choices)
            ),
            "num_cells": trial.suggest_categorical(
                "num_cells", list(self.num_cells_choices)
            ),
            "num_layers": trial.suggest_int(
                "num_layers", self.num_layers_min, self.num_layers_max
            ),
            "residual_layers": trial.suggest_categorical(
                "residual_layers", list(self.residual_layers_choices)
            ),
            "residual_channels": trial.suggest_categorical(
                "residual_channels", list(self.residual_channels_choices)
            ),
            "diff_steps": trial.suggest_categorical(
                "diff_steps", list(self.diff_steps_choices)
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", self.lr_min, self.lr_max, log=True
            ),
            "num_epochs": trial.suggest_categorical(
                "num_epochs", list(self.num_epochs_choices)
            ),
            "num_batches_per_epoch": self.num_batches_per_epoch,
            "num_samples": self.num_samples,
        }
