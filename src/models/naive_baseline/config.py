# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Naive baseline forecasting model configuration.

Wraps AutoGluon's NaiveModel (last-value carry-forward) and AverageModel
(historical mean) as simple performance floors for comparing against TSFMs.

Both models are purely statistical — no learning occurs, training is
instantaneous, and no GPU is required. The predictor still needs to be "fit"
on training data so AutoGluon can compute residuals for quantile synthesis.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..base import ModelConfig, TrainingBackend

_VALID_MODEL_NAMES = frozenset({"Naive", "Average"})


@dataclass
class NaiveBaselineConfig(ModelConfig):
    """Configuration for NaiveModel / AverageModel via AutoGluon.

    Attributes:
        model_name: "Naive" (last-value carry-forward) or "Average"
            (historical mean). Controls the AutoGluon hyperparameters key.
        covariate_cols: Kept for pipeline compatibility; neither Naive nor
            Average uses covariates (AutoGluon ignores them for these models).
    """

    model_type: str = "naive_baseline"
    training_mode: str = "from_scratch"
    training_backend: TrainingBackend = TrainingBackend.CUSTOM

    # Which AutoGluon naive model to use
    model_name: str = "Naive"  # or "Average"

    # Covariate config (ignored by Naive/Average but needed for pipeline compat)
    covariate_cols: List[str] = field(default_factory=list)

    # AutoGluon settings
    eval_metric: str = "WQL"
    enable_ensemble: bool = False
    time_limit: Optional[int] = None

    # Quantile levels for probabilistic output
    quantile_levels: Optional[List[float]] = None

    def __post_init__(self):
        if self.model_name not in _VALID_MODEL_NAMES:
            raise ValueError(
                f"model_name must be one of {sorted(_VALID_MODEL_NAMES)}, "
                f"got '{self.model_name}'."
            )

    @property
    def required_series_length(self) -> int:
        """Naive and Average carry a value forward: one reading and a forecast."""
        return 1 + self.forecast_length

    def get_autogluon_hyperparameters(self) -> Dict:
        """Build hyperparameters dict for TimeSeriesPredictor.fit().

        AutoGluon selects the model via the top-level key name. Both Naive and
        Average accept an empty dict (no tunable hyperparameters).
        """
        return {self.model_name: {}}
