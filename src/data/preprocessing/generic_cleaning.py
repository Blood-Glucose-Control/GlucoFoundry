# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Rounding of derived features, shared by the dataset loaders."""

import pandas as pd

from ..models import ColumnNames


def reduce_fp_precision(df: pd.DataFrame) -> pd.DataFrame:
    """
    Round selected non-glucose features, preserving glucose for evaluation.
    """
    columns_to_reduce_precision = [
        ColumnNames.CARBOHYDRATE_G.value,
        ColumnNames.DOSE_UNITS.value,
        ColumnNames.IOB.value,
        ColumnNames.COB.value,
        ColumnNames.CARB_AVAILABILITY.value,
        ColumnNames.INSULIN_AVAILABILITY.value,
    ]
    df = df.copy()
    for col in columns_to_reduce_precision:
        if col in df.columns:
            df[col] = df[col].round(2)
    return df
