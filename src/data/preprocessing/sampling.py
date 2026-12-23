# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Time series sampling and resampling utilities for continuous glucose monitoring data.

This module provides functions for handling irregular sampling in time series data,
particularly focused on glucose monitoring applications. It includes functionality for:

1. Detecting and fixing irregular time intervals
2. Resampling data to standard frequencies
3. Handling missing values during resampling operations
4. Ensuring consistent sampling across patient datasets

These utilities help prepare time-series data for analysis by standardizing sampling
frequencies, which is essential for many time series algorithms and cross-patient
comparisons.

Functions:
    ensure_regular_time_intervals: Normalize data to have consistent time intervals
    resample_to_frequency: Resample time series data to a specified frequency
"""

import logging
from typing import Literal, Tuple

import numpy as np
import pandas as pd
from typing_extensions import deprecated

from ..models import ColumnNames
from .time_processing import get_most_common_time_interval

logger = logging.getLogger(__name__)

# How ensure_regular_time_intervals_with_aggregation combines rows that share a
# bin. Glucose and heart rate are averaged. Event quantities are summed, so that
# no carbohydrates or insulin are lost. A basal record stays in effect until the
# next one, so the basal columns keep the bin's last record. Every other column
# keeps its first value.
MEAN_COLUMNS = frozenset({ColumnNames.BG.value, ColumnNames.HR_BPM.value})
LAST_COLUMNS = frozenset(
    {
        ColumnNames.RATE.value,
        ColumnNames.BASAL_DURATION_MINS.value,
        ColumnNames.SUPR_RATE.value,
        ColumnNames.SUPR_BASAL_TYPE.value,
    }
)
SUM_COLUMNS = frozenset(
    {
        ColumnNames.CARBOHYDRATE_G.value,
        ColumnNames.DOSE_UNITS.value,
        ColumnNames.BOLUS.value,
        ColumnNames.EXTENDED_BOLUS.value,
        ColumnNames.CALS.value,
        ColumnNames.STEPS.value,
    }
)


@deprecated("Use ensure_regular_time_intervals_with_aggregation instead")
def ensure_regular_time_intervals(
    df: pd.DataFrame, direction: Literal["backward", "forward", "nearest"] = "forward"
) -> Tuple[pd.DataFrame, int]:
    """Ensures regular time intervals exist in the dataframe by adding rows with NaN values
    where timestamps are missing, and maps shifted timestamps to the nearest regular interval.

    Args:
        df (pd.DataFrame): Input dataframe with datetime index

    Returns:
        pd.DataFrame: DataFrame with regular time intervals, missing times filled with NaN,
                     and shifted data mapped to nearest regular intervals
    """
    logger.info("ensure_regular_time_intervals(): Ensuring regular time intervals...")
    # Validate inputs
    if df.empty:
        return df.copy(), 0  # Return empty DataFrame with same structure

    if df.shape[0] <= 1:
        raise ValueError("DataFrame must contain more than 1 row")

    if "patient_id" not in df.columns:
        raise ValueError("DataFrame must contain 'patient_id' column")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have datetime index")

    original_data = df.copy()
    freq = get_most_common_time_interval(df)
    logger.info(f"\tMost common time interval: {freq} minutes")

    # This is possible when there are only a few rows (new users who start and quit. They would only have system messages that are very close to each other)
    if freq == 0:
        gid = df[ColumnNames.P_NUM.value].iloc[0]
        raise ValueError(
            f"Time interval is 0 minutes. This may indicate duplicate timestamps or insufficient data. gid: {gid}"
        )

    # Create complete time range for this patient
    full_time_range = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=f"{freq}min",
    )

    # Create a DataFrame with the complete time range
    full_df = pd.DataFrame(index=full_time_range)
    full_df.index.name = "datetime"

    # For each data point, find the nearest regular timestamp
    tolerance = pd.Timedelta(
        minutes=freq * (2 / 3)
    )  # Allow up to two-thirds of the interval as tolerance

    # Use merge_asof to match each original timestamp to the nearest regular timestamp
    # First, prepare the data
    # original_data = result_df.reset_index()
    regular_times = pd.DataFrame({"datetime": full_time_range})

    # Use merge_asof with tolerance to map shifted timestamps to regular intervals
    mapped_data = pd.merge_asof(
        regular_times,  # left
        original_data,  # right
        on="datetime",
        tolerance=tolerance,
        direction=direction,
    )

    # Set datetime back as index
    mapped_data = mapped_data.set_index("datetime")
    mapped_data.index.name = "datetime"

    # For any regular timestamps that didn't get matched, we'll have NaN values
    # This preserves the regular time grid while capturing shifted data

    logger.info(
        f"Post-ensure_regular_time_intervals(): \n\t\t\tPatient {df['patient_id'].iloc[0]} \n\t\t\t - old index length: {len(df.index)}, \n\t\t\t - new index length: {len(mapped_data.index)}"
    )

    return mapped_data, freq


def ensure_regular_time_intervals_with_aggregation(
    df: pd.DataFrame,
    freq_mins: int | None = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Ensures regular time intervals by aggregating all data points within each interval.
    We first round each row's timestamp to the nearest interval as "_bin" (round to the nearest multiple of the detected interval).
    This function also resamples the DataFrame to multiples of the detected frequency.

    Unlike ensure_regular_time_intervals which only takes one row, this function
    aggregates multiple rows that fall within the same "_bin" (regular interval window).

    - Blood glucose and heart rate (``MEAN_COLUMNS``) are averaged
    - Event quantities (``SUM_COLUMNS``), such as carbohydrates and insulin doses,
      are summed
    - Basal columns (``LAST_COLUMNS``) take the last non-missing value: the basal
      record that is in effect when the bin ends
    - Rows are put in time order first, so "first" and "last" follow time

    The input must hold one patient: bins are keyed on time alone.
    - Every other column takes the first non-missing value. This includes
      numeric per-row constants and demographics, which summing would multiply.

    Args:
        df: Input dataframe with datetime index
        freq_mins: Known sampling interval in minutes. If omitted, infer it from
            consecutive timestamps.

    Returns:
        Tuple[pd.DataFrame, int]: (DataFrame with regular intervals, frequency in minutes)
    """
    logger.info(
        "ensure_regular_time_intervals_with_aggregation(): Ensuring regular time intervals with aggregation..."
    )

    # Validate inputs
    if df.empty:
        return df.copy(), 0

    if df.shape[0] <= 1:
        raise ValueError("DataFrame must contain more than 1 row")

    if "patient_id" not in df.columns:
        raise ValueError("DataFrame must contain 'patient_id' column")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have datetime index")

    # Bins are keyed on time alone, so rows of two patients would be combined.
    patient_ids = df[ColumnNames.P_NUM.value].dropna().unique()
    if len(patient_ids) > 1:
        raise ValueError(
            f"DataFrame must hold one patient, got {len(patient_ids)}: "
            f"{list(patient_ids[:5])}"
        )

    # "first" and "last" follow row order, so put the rows in time order. A
    # stable sort keeps rows with the same timestamp in the order received.
    df = df.sort_index(kind="stable")

    datetime_index = pd.DatetimeIndex(df.index)
    freq = freq_mins if freq_mins is not None else get_most_common_time_interval(df)
    if freq_mins is not None and freq_mins <= 0:
        raise ValueError("freq_mins must be a positive number of minutes")
    # This is possible when there are only a few rows (new users who start and quit. They would only have system messages that are very close to each other)
    if freq == 0:
        gid = df[ColumnNames.P_NUM.value].iloc[0]
        raise ValueError(
            f"Time interval is 0 minutes. This may indicate duplicate timestamps or insufficient data. Skipping gid: {gid}"
        )
    logger.info(f"\tMost common time interval: {freq} minutes")

    datetime_col = ColumnNames.DATETIME.value

    tmp = df.copy()
    agg_dict = {}
    for col in tmp.columns:
        if col in MEAN_COLUMNS:
            # A zero glucose or heart rate is a missing reading: keep it out of
            # the mean.
            tmp[col] = tmp[col].replace(0, np.nan)
            agg_dict[col] = "mean"
        elif col in SUM_COLUMNS:
            agg_dict[col] = "sum"
        elif col in LAST_COLUMNS:
            agg_dict[col] = "last"
        else:
            agg_dict[col] = "first"

    logger.info(f"\tAggregation strategy: {agg_dict}")

    # Vectorized binning: round timestamps to nearest interval (≈ ± freq/2 window)
    # See: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DatetimeIndex.round.html
    # Honestly in real life we rarely have equal distance between bins
    tmp["_bin"] = datetime_index.round(f"{freq}min")

    # Aggregate in one pass
    grouped = tmp.groupby("_bin", sort=True).agg(agg_dict)
    grouped.index.name = datetime_col

    # Round start and end to match the same grid as the rounded bins
    start_rounded = datetime_index.min().round(f"{freq}min")
    end_rounded = datetime_index.max().round(f"{freq}min")
    full_time_range = pd.date_range(
        start=start_rounded,
        end=end_rounded,
        freq=f"{freq}min",
    )

    # Reindex to full grid; ensure patient_id retained for empty bins
    result_df = grouped.reindex(full_time_range)
    result_df.index.name = datetime_col
    if ColumnNames.P_NUM.value in result_df.columns:
        result_df[ColumnNames.P_NUM.value] = result_df[ColumnNames.P_NUM.value].fillna(
            df[ColumnNames.P_NUM.value].iloc[0]
        )

    logger.info(
        f"Post-ensure_regular_time_intervals_with_aggregation(): \n\t\t\t"
        f"Patient {df['patient_id'].iloc[0]} \n\t\t\t "
        f"- old index length: {len(df.index)}, \n\t\t\t "
        f"- new index length: {len(result_df.index)}"
    )

    return result_df, freq
