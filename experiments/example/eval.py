# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Evaluation entry point for the ``example`` experiment.

Reuses the core toolkit utilities rather than re-implementing them:

* :func:`src.data.preprocessing.data_splitting.split_multipatient_dataframe` to
  iterate per subject, and
* :func:`src.evaluation.metrics.regression.compute_regression_metrics` for the
  scored metrics.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from experiments.example.data import TARGET_COL
from experiments.example.episodes import build_episodes
from src.data.preprocessing.data_splitting import split_multipatient_dataframe
from src.evaluation.metrics.regression import compute_regression_metrics

#: Type of a forecasting baseline: ``(context, horizon) -> predictions``.
Predictor = Callable[[np.ndarray, int], np.ndarray]


def evaluate(
    model: Predictor,
    holdout_data: pd.DataFrame,
    *,
    context_length: int = 64,
    forecast_length: int = 12,
    target_col: str = TARGET_COL,
    stride: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Score ``model`` over every subject's windows and return flat metrics.

    Builds evaluation units with :func:`build_episodes`, runs ``model`` over
    them, and returns a flat metrics dict (``rmse``, ``mae``, ``mse``, ``mape``,
    ``num_units``) computed by the shared regression-metrics helper.

    Args:
        model: A ``(context, horizon) -> predictions`` callable.
        holdout_data: Tidy multi-subject frame (``patient_id`` + ``target_col``).
        context_length: Past steps per unit.
        forecast_length: Future steps per unit.
        target_col: Value column to forecast.
        stride: Window stride forwarded to :func:`build_episodes`.
        **kwargs: Ignored; accepted for signature compatibility.

    Returns:
        A flat metrics dict including ``num_units``.
    """
    del kwargs
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    num_units = 0

    for patient_df in split_multipatient_dataframe(holdout_data).values():
        units, _ = build_episodes(
            patient_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=target_col,
            stride=stride,
        )
        for unit in units:
            predictions.append(
                np.asarray(model(unit["context"], forecast_length), dtype=float)
            )
            targets.append(np.asarray(unit["target"], dtype=float))
            num_units += 1

    if num_units == 0:
        raise ValueError(
            "No evaluation units were produced; check context/forecast lengths "
            "against the series length."
        )

    metrics = compute_regression_metrics(
        np.concatenate(predictions), np.concatenate(targets)
    )
    return {
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "mse": metrics["mse"],
        "mape": metrics["mape"],
        "num_units": num_units,
    }
