# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Search space for the ``example`` Ridge sweep.

Sweeps the single regularization hyperparameter (``alpha``) of the trained
linear forecaster, on a log scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import optuna


@dataclass
class RidgeSearchSpaceBounds:
    """Tunable bounds for the Ridge regularization strength."""

    alpha_min: float = 1e-3
    alpha_max: float = 1e3

    def suggest(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Suggest one configuration for a trial."""
        return {
            "alpha": trial.suggest_float(
                "alpha", self.alpha_min, self.alpha_max, log=True
            ),
        }
