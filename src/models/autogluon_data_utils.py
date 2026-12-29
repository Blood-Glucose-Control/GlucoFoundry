# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Shared data-format utilities for AutoGluon-backed model families."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..data.preprocessing.gap_handling import TrainingData, TrainingSeries

logger = logging.getLogger(__name__)


def convert_to_patient_dict(
    flat_df: pd.DataFrame,
    patient_col: str = "patient_id",
    time_col: str = "datetime",
) -> Dict[str, pd.DataFrame]:
    """Convert flat patient rows into per-patient DataFrames with DatetimeIndex."""
    patient_dict: Dict[str, pd.DataFrame] = {}

    for pid, group in flat_df.groupby(patient_col):
        pdf = group.copy()

        if time_col in pdf.columns:
            pdf[time_col] = pd.to_datetime(pdf[time_col])
            pdf = pdf.set_index(time_col).sort_index()
        elif isinstance(pdf.index, pd.DatetimeIndex):
            pdf = pdf.sort_index()
        else:
            raise ValueError(
                f"Patient {pid!r}: expected '{time_col}' column or "
                f"DatetimeIndex, got {type(pdf.index).__name__}"
            )

        if patient_col in pdf.columns:
            pdf = pdf.drop(columns=[patient_col])

        if isinstance(pid, (int, np.integer, float, np.floating)) and pid == int(pid):
            key = str(int(pid))
        else:
            key = str(pid)
        patient_dict[key] = pdf

    logger.debug("Converted flat DataFrame to %d patient dicts", len(patient_dict))
    return patient_dict


def build_autogluon_context_frame(
    data: pd.DataFrame,
    *,
    target_col: str,
    time_col: str = "datetime",
    item_id_column: str | None = None,
    default_item_id: str = "ep_0",
    covariate_cols: Optional[List[str]] = None,
    known_covariate_cols: Optional[List[str]] = None,
    fill_missing_covariates: bool = False,
    covariate_fill_value: float = 0.0,
) -> pd.DataFrame:
    """Build a canonical AutoGluon context frame with item/timestamp index."""
    context = data.copy()
    if item_id_column is None:
        context["item_id"] = default_item_id
    else:
        context["item_id"] = context[item_id_column].astype(str)

    if time_col in context.columns:
        context["timestamp"] = pd.to_datetime(context[time_col])
    else:
        context["timestamp"] = context.index

    if target_col not in context.columns:
        raise ValueError(
            f"Expected target column '{target_col}' not found in input DataFrame. "
            f"Available columns: {list(context.columns)}"
        )
    context = context.rename(columns={target_col: "target"})

    covariate_cols = covariate_cols or []
    known_covariate_cols = known_covariate_cols or []
    for cov_col in covariate_cols:
        if cov_col not in context.columns and fill_missing_covariates:
            logger.warning(
                "Covariate '%s' missing from input data; filling with %s",
                cov_col,
                covariate_fill_value,
            )
            context[cov_col] = covariate_fill_value

    ag_cols = ["item_id", "timestamp", "target"] + covariate_cols
    ag_cols += [col for col in known_covariate_cols if col not in covariate_cols]
    ag_cols = [col for col in ag_cols if col in context.columns]
    return context[ag_cols].set_index(["item_id", "timestamp"])


def training_frames_for_autogluon(
    data: TrainingData,
    target_col: str = "bg_mM",
    covariate_cols: Optional[List[str]] = None,
    target_cols: Optional[List[str]] = None,
) -> Tuple[Any, Optional[Any]]:
    """The predictor's ``train_data``, and its ``tuning_data`` if anyone is held out.

    Without tuning data AutoGluon validates on the last forecast window of each
    training series.
    """
    train, tuning = (
        format_series_for_autogluon(series, target_col, covariate_cols, target_cols)
        if series
        else None
        for series in (data.train, data.early_stopping)
    )
    return train, tuning


def format_series_for_autogluon(
    series: Sequence[TrainingSeries],
    target_col: str = "bg_mM",
    covariate_cols: Optional[List[str]] = None,
    target_cols: Optional[List[str]] = None,
) -> Any:
    """Convert training series into AutoGluon TimeSeriesDataFrame format."""
    from autogluon.timeseries import (  # pyright: ignore[reportMissingImports]
        TimeSeriesDataFrame,
    )

    if target_cols and len(target_cols) > 1:
        return _format_series_multitarget(series, target_cols)

    covariate_cols = list(covariate_cols or [])

    data_list = []
    for one in series:
        frame = one.frame
        df = frame[[target_col]].copy()
        df = df.rename(columns={target_col: "target"})

        for cov_col in covariate_cols:
            has_cov = cov_col in frame.columns and frame[cov_col].notna().any()
            if has_cov:
                df[cov_col] = frame[cov_col].ffill().fillna(0)
            else:
                df[cov_col] = 0.0

        df["item_id"] = one.series_id
        df["timestamp"] = df.index
        out_cols = ["item_id", "timestamp", "target"] + covariate_cols
        data_list.append(df[out_cols])

    combined = pd.concat(data_list, ignore_index=True)
    combined = combined.set_index(["item_id", "timestamp"])

    logger.debug("Formatted %d series for AutoGluon: %s", len(series), combined.shape)
    return TimeSeriesDataFrame(combined)


def _format_series_multitarget(
    series: Sequence[TrainingSeries],
    target_cols: List[str],
) -> Any:
    """Stack multiple target columns as independent AutoGluon item IDs."""
    from autogluon.timeseries import (  # pyright: ignore[reportMissingImports]
        TimeSeriesDataFrame,
    )

    data_list = []
    for one in series:
        for col in target_cols:
            if col not in one.frame.columns:
                logger.warning(
                    "Target column '%s' not in series %s, skipping",
                    col,
                    one.series_id,
                )
                continue

            vals = one.frame[col].ffill().fillna(0)
            df = pd.DataFrame(
                {
                    "item_id": f"{one.series_id}__{col}",
                    "timestamp": one.frame.index,
                    "target": vals.values,
                }
            )
            data_list.append(df)

    if not data_list:
        raise ValueError(
            "No valid multi-target series found. "
            "Check that target_cols columns exist in the data."
        )

    combined = pd.concat(data_list, ignore_index=True)
    combined = combined.set_index(["item_id", "timestamp"])

    logger.debug(
        "Formatted %d multi-target items (%d series x %d targets): %s",
        len(data_list),
        len(series),
        len(target_cols),
        combined.shape,
    )
    return TimeSeriesDataFrame(combined)
