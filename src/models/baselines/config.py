# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Lightweight base-dependency baseline model configuration.

A single config class whose ``model_name`` selects one of five dependency-light
forecasting variants. Only numpy and scikit-learn are required — there is no
AutoGluon, torch model, GPU, or weight download involved.

Variants:
    naive_last     — repeat the last context value across the horizon.
    mean           — repeat the context mean across the horizon.
    drift          — linear extrapolation from the context endpoints.
    seasonal_naive — repeat the last season's values aligned to each forecast
                     step (canonical seasonal naive); falls back to
                     ``naive_last`` when the context is shorter than a season.
    linear         — scikit-learn Ridge mapping the context window to the full
                     horizon (the only variant that trains).

All variants produce point forecasts only (no probabilistic / quantile output).
"""

from dataclasses import dataclass, field
from typing import List

from ..base import ModelConfig, TrainingBackend

_VALID_MODEL_NAMES = frozenset(
    {"naive_last", "mean", "drift", "seasonal_naive", "linear"}
)


@dataclass
class BaselinesConfig(ModelConfig):
    """Configuration for the dependency-light ``baselines`` family.

    The ``model_name`` field selects the variant; a single forecaster class
    dispatches on it. ``ridge_alpha`` only affects the ``linear`` variant.

    Attributes:
        model_name: One of ``naive_last``, ``mean``, ``drift``,
            ``seasonal_naive``, or ``linear``.
        ridge_alpha: L2 regularization strength for the ``linear`` Ridge model.
        covariate_cols: Kept for pipeline compatibility; baselines are
            univariate and ignore covariates.
    """

    # Override parent defaults
    model_type: str = "baselines"
    training_mode: str = "from_scratch"
    training_backend: TrainingBackend = TrainingBackend.CUSTOM
    context_length: int = 288  # ~24 h of history at 5-min cadence
    forecast_length: int = 24  # +120 min horizon at 5-min cadence

    # Variant selection
    model_name: str = "naive_last"

    # Ridge regularization strength (linear variant only)
    ridge_alpha: float = 1.0

    # Covariates kept for pipeline compatibility (ignored by all variants)
    covariate_cols: List[str] = field(default_factory=list)
    target_col: str = "bg_mM"
    patient_col: str = "patient_id"
    time_col: str = "datetime"
    interval_mins: int = 5

    def __post_init__(self) -> None:
        if self.model_name not in _VALID_MODEL_NAMES:
            raise ValueError(
                f"model_name must be one of {sorted(_VALID_MODEL_NAMES)}, "
                f"got {self.model_name!r}."
            )
        if self.ridge_alpha <= 0.0:
            raise ValueError(f"ridge_alpha must be > 0, got {self.ridge_alpha}.")

    @property
    def steps_per_day(self) -> int:
        """Time steps spanning one day (season) at the configured cadence."""
        return max(1, (24 * 60) // self.interval_mins)


def create_default_baselines_config(**overrides: object) -> BaselinesConfig:
    """Create a :class:`BaselinesConfig` with validated defaults.

    Args:
        **overrides: Configuration parameters to override.

    Returns:
        BaselinesConfig instance.
    """
    return BaselinesConfig(**overrides)  # type: ignore[arg-type]
