# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Objective factory for the ``example`` Ridge sweep.

Each trial samples an ``alpha``, fits a :class:`LinearForecaster` on the
training windows, scores it on the held-out test series, and returns the primary
metric for Optuna to minimize.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Sequence

import optuna

from experiments.example.eval import evaluate
from experiments.example.models import LinearForecaster


def build_objective(
    config: Dict[str, Any],
    data: Dict[str, Any],
    bounds: Any,
    gpu_label: str,
    metric_names: Sequence[str],
    is_multi: bool,
) -> Callable[[optuna.Trial], float]:
    """Return an Optuna objective closing over the prepared sweep data."""
    del gpu_label, is_multi
    primary_metric = metric_names[0]
    context_length = int(data["context_length"])
    forecast_length = int(data["forecast_length"])

    def objective(trial: optuna.Trial) -> float:
        params = bounds.suggest(trial)
        model = LinearForecaster(
            context_length=context_length,
            forecast_length=forecast_length,
            alpha=float(params["alpha"]),
        ).fit(data["train_units"])
        metrics = evaluate(
            model,
            data["test_df"],
            context_length=context_length,
            forecast_length=forecast_length,
        )
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        return float(metrics[primary_metric])

    return objective
