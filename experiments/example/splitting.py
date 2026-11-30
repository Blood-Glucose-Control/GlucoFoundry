# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Train/test splitting and window helpers shared by the run driver and sweep."""

from __future__ import annotations

from typing import Any

import pandas as pd

from experiments.example.data import TARGET_COL
from experiments.example.episodes import build_episodes


def temporal_split(
    data: pd.DataFrame, train_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each subject's series temporally into train/test portions."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, patient_df in data.groupby("patient_id", sort=True):
        cut = int(len(patient_df) * train_frac)
        train_parts.append(patient_df.iloc[:cut])
        test_parts.append(patient_df.iloc[cut:])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def training_units(
    train_data: pd.DataFrame, *, context_length: int, forecast_length: int
) -> list[dict[str, Any]]:
    """Dense (partly overlapping) training windows across all subjects."""
    units: list[dict[str, Any]] = []
    for _, patient_df in train_data.groupby("patient_id", sort=True):
        patient_units, _ = build_episodes(
            patient_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=TARGET_COL,
            stride=forecast_length,
        )
        units.extend(patient_units)
    return units
