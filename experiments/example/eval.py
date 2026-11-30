# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Evaluation entry point for the ``example`` experiment."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from experiments.example.data import TARGET_COL
from experiments.example.episodes import build_episodes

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
    them, and returns a flat metrics dict (``rmse``, ``mae``, ``num_units``).

    Args:
        model: A ``(context, horizon) -> predictions`` callable.
        holdout_data: Tidy multi-subject frame (``patient_id`` + ``target_col``).
        context_length: Past steps per unit.
        forecast_length: Future steps per unit.
        target_col: Value column to forecast.
        stride: Window stride forwarded to :func:`build_episodes`.
        **kwargs: Ignored; accepted for signature compatibility.

    Returns:
        ``{"rmse": float, "mae": float, "num_units": int}``.
    """
    del kwargs
    abs_errors: list[np.ndarray] = []
    sq_errors: list[np.ndarray] = []
    num_units = 0

    for _, patient_df in holdout_data.groupby("patient_id", sort=True):
        units, _ = build_episodes(
            patient_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=target_col,
            stride=stride,
        )
        for unit in units:
            prediction = np.asarray(
                model(unit["context"], forecast_length), dtype=float
            )
            error = prediction - unit["target"]
            abs_errors.append(np.abs(error))
            sq_errors.append(np.square(error))
            num_units += 1

    if num_units == 0:
        raise ValueError(
            "No evaluation units were produced; check context/forecast lengths "
            "against the series length."
        )

    flat_abs = np.concatenate(abs_errors)
    flat_sq = np.concatenate(sq_errors)
    return {
        "mae": float(flat_abs.mean()),
        "rmse": float(np.sqrt(flat_sq.mean())),
        "num_units": num_units,
    }
