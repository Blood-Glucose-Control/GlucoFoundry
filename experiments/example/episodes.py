# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Evaluation-unit construction for the ``example`` experiment.

Builds the (context, target) windows consumed by :func:`experiments.example.eval.evaluate`,
using a non-overlapping fixed-window anchoring strategy over one subject's
regularly-sampled series.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from experiments.example.data import SAMPLING_INTERVAL_MINUTES, TARGET_COL

__all__ = ["SAMPLING_INTERVAL_MINUTES", "build_episodes"]


def build_episodes(
    patient_df: pd.DataFrame,
    *,
    context_length: int = 64,
    forecast_length: int = 12,
    target_col: str = TARGET_COL,
    stride: int | None = None,
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build context/forecast windows for one subject.

    Anchoring strategy: fixed windows advanced by ``stride`` (defaults to
    non-overlapping when ``stride`` is ``None``).

    Args:
        patient_df: One subject's regularly-sampled series.
        context_length: Number of past steps per unit.
        forecast_length: Number of future steps per unit.
        target_col: Name of the value column to forecast.
        stride: Step between successive window starts. Defaults to the full
            window (non-overlapping); pass a smaller value for denser, partly
            overlapping training windows.
        **kwargs: Ignored; accepted for signature compatibility.

    Returns:
        A ``(units, metadata)`` tuple; each unit is a dict with ``context`` and
        ``target`` NumPy arrays.
    """
    del kwargs
    if context_length < 1 or forecast_length < 1:
        raise ValueError("context_length and forecast_length must both be >= 1")

    series = patient_df[target_col].to_numpy(dtype=float)
    window = context_length + forecast_length
    step = window if stride is None else stride
    if step < 1:
        raise ValueError("stride must be >= 1")

    units: list[dict[str, Any]] = []
    for start in range(0, len(series) - window + 1, step):
        context = series[start : start + context_length]
        target = series[start + context_length : start + window]
        units.append({"context": context, "target": target})

    patient_id = (
        str(patient_df["patient_id"].iloc[0])
        if "patient_id" in patient_df and len(patient_df)
        else "unknown"
    )
    metadata = {"patient_id": patient_id, "num_units": len(units)}
    return units, metadata
