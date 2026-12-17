# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Objective factory for the ``example`` Ridge sweep.

Each trial samples an ``alpha``, builds a ``src/models/baselines`` ``linear``
Ridge forecaster with that regularization strength, fits it on the training
frame, scores it on the held-out test series, and returns the primary metric
for Optuna to minimize.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Sequence

import optuna

from experiments.example.data import TARGET_COL
from experiments.example.eval import evaluate
from src.models.base.registry import ModelRegistry
from src.models.baselines import BaselinesConfig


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
    train_df = data["train_df"]
    test_df = data["test_df"]
    train_output_dir = str(data["train_output_dir"])

    def objective(trial: optuna.Trial) -> float:
        params = bounds.suggest(trial)
        model = ModelRegistry.get("baselines")(
            BaselinesConfig(
                model_name="linear",
                context_length=context_length,
                forecast_length=forecast_length,
                ridge_alpha=float(params["alpha"]),
                target_col=TARGET_COL,
                use_cpu=True,
            )
        )
        # Per-trial output dir: fit() writes training_metadata.json + the Ridge
        # checkpoint, so parallel/sequential trials must not share one directory.
        trial_output_dir = os.path.join(train_output_dir, f"trial_{trial.number}")
        model.fit(train_df, output_dir=trial_output_dir)
        metrics = evaluate(
            model,
            test_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=TARGET_COL,
        )
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        return float(metrics[primary_metric])

    return objective
