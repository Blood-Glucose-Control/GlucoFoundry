# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Train/test splitting helper shared by the run driver and sweep."""

from __future__ import annotations

import pandas as pd

from src.data.preprocessing.data_splitting import split_multipatient_dataframe

#: Time column used to order each subject's rows before windowing/splitting.
_TIME_COL = "datetime"


def _ordered(patient_df: pd.DataFrame) -> pd.DataFrame:
    """Return a subject's rows in chronological order when a time column exists.

    Keeps the temporal split and windowing correct even if a fork feeds rows in
    a non-chronological order.
    """
    if _TIME_COL in patient_df.columns:
        return patient_df.sort_values(_TIME_COL)
    return patient_df


def temporal_split(
    data: pd.DataFrame, train_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each subject's series temporally into train/test portions."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for patient_df in split_multipatient_dataframe(data).values():
        patient_df = _ordered(patient_df)
        cut = int(len(patient_df) * train_frac)
        train_parts.append(patient_df.iloc[:cut])
        test_parts.append(patient_df.iloc[cut:])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )
