"""Imputation functions for handling missing data in time series datasets.

TODO: Add per-column imputation configuration to the data config layer
(e.g. in HoldoutConfig or a dedicated preprocessing config YAML) so that
imputation strategies can be specified per dataset/column rather than
relying on column names. See configs/data/ for data configs.
"""

import pandas as pd
from sktime.transformations.series.impute import Imputer

from ..models import ColumnNames


def _imputer_for(
    series: pd.Series,
    *,
    bg_method: str,
    hr_method: str,
    step_method: str,
    cal_method: str,
) -> Imputer | None:
    """Return the imputer for a canonical column, or None if it has no rule."""
    name = series.name
    if name == ColumnNames.BG.value:
        return Imputer(method=bg_method)
    if name == ColumnNames.HR_BPM.value:
        # Use linear or nearest neighbor interpolation for heart rate
        # TODO: Need more research on this
        return Imputer(method=hr_method)
    if name == ColumnNames.STEPS.value:
        # Use constant imputation with 0 for steps
        return Imputer(method=step_method, value=0)
    if name == ColumnNames.CALS.value:
        # Use constant imputation with minimum value for calories
        return Imputer(method=cal_method, value=series.min())
    return None


def impute_missing_values(
    df: pd.DataFrame,
    columns: list[str],
    bg_method="linear",
    hr_method="linear",
    step_method="constant",
    cal_method="constant",
) -> pd.DataFrame:
    """Imputes missing values in specified columns of a dataframe using different methods based on the data type.

    Only the canonical glucose, heart rate, step count and calorie columns
    (``bg_mM``, ``hr_bpm``, ``step_count``, ``calories``) have a rule, and the
    name must match exactly. Any other column is left as it is, whatever the
    other columns in ``columns`` are and whatever their order.

    Args:
        df (pd.DataFrame): Input dataframe containing missing values
        columns (list): List of column names to impute missing values for
        bg_method (str, optional): Imputation method for blood glucose data.
            Valid values: 'linear', 'nearest'. Defaults to "linear".
        hr_method (str, optional): Imputation method for heart rate data.
            Valid values: 'linear', 'nearest'. Defaults to "linear".
        step_method (str, optional): Imputation method for step count data.
            Valid values: 'constant'.
        cal_method (str, optional): Imputation method for calorie data.
            Valid values: 'constant'.

    Returns:
        pd.DataFrame: Copy of input dataframe with missing values imputed using appropriate methods for each data type
    """
    df_imputed = df.copy()

    for col in columns:
        if col not in df.columns:
            continue
        transform = _imputer_for(
            df[col],
            bg_method=bg_method,
            hr_method=hr_method,
            step_method=step_method,
            cal_method=cal_method,
        )
        if transform is not None:
            df_imputed[col] = transform.fit_transform(df[col].to_frame())

    return df_imputed
