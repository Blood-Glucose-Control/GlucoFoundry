# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames


def data_translation(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Translates the data to a standardized format for data_cleaning_pipeline

    1. blood glucose values from mg/dL to mmol/L.
    2. Convert date to datetime
    3. patient_id is already included from the database query (integer value)
    4. Sets datetime as index (required by preprocessing pipeline)

    Args:
        df_raw (pd.DataFrame): Input DataFrame with raw Gluroo data (must contain patient_id column from database)

    Returns:
        pd.DataFrame: DataFrame with standardized column names and formats, with datetime index

    TODO:
    - Gluroo's data might have HR, steps and activity data in the future.
    """

    df = df_raw.copy()
    # patient_id is already included from the database query (integer value)
    df.rename(
        columns={
            "patient_id": ColumnNames.P_NUM.value,
            "bgl": ColumnNames.BG.value,
            "date": ColumnNames.DATETIME.value,
        },
        inplace=True,
    )

    # Convert columns to numeric (handles object dtype from database)
    numeric_columns = ["bg_mM", "carbohydrate_g", "dose_units", "exercise_mins"]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convert blood glucose from mg/dL to mmol/L
    df[ColumnNames.BG.value] = mg_dl_to_mmol_l(df, bgl_col="bg_mM")

    # Single "datetime" column (renamed from "date"); convert for DatetimeIndex
    df[ColumnNames.DATETIME.value] = pd.to_datetime(df[ColumnNames.DATETIME.value])
    # Set datetime as index (required by preprocessing pipeline)
    df = df.set_index(ColumnNames.DATETIME.value)
    df.index.name = ColumnNames.DATETIME.value

    return df
