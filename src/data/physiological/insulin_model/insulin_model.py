# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..kinetics import (
    action_window_min,
    activity_from_iob,
    compartment_kernel,
    convolve_dose_series,
    kernel_length,
    require_regular_grid,
)
from .constants import (
    INSULIN_AVAIL_COL,
    IOB_COL,
    KE,
    TMAX,
)

logger = logging.getLogger(__name__)


# Hovorka 2004 insulin absorption: two subcutaneous compartments in series (rate
# 1 / TMAX each) feed plasma insulin, which is eliminated at rate KE.
# https://ieeexplore.ieee.org/ielx7/4664312/10398544/10313965/supp1-3331297.pdf?arnumber=10313965&tag=1
#: Rate matrix (per minute) of the compartments that hold insulin on board:
#: subcutaneous S1, subcutaneous S2 and plasma insulin I, in that order.
HOVORKA_INSULIN_RATES = np.array(
    [
        [-1 / TMAX, 0.0, 0.0],
        [1 / TMAX, -1 / TMAX, 0.0],
        [0.0, 1 / TMAX, -KE],
    ]
)
HOVORKA_INSULIN_RATES.flags.writeable = False
#: Minutes until less than 1% of a dose is on board (``ON_BOARD_TOLERANCE``).
INSULIN_ACTION_WINDOW_MIN = action_window_min(HOVORKA_INSULIN_RATES)


class HovorkaInsulinKernels(NamedTuple):
    """Response to one unit of insulin given at ``t = 0``, one value per grid time.

    The kernels cover the grid times before INSULIN_ACTION_WINDOW_MIN.

    Attributes:
        iob: Insulin on board (units remaining).
        activity: Insulin that left IOB in each step (see ``activity_from_iob``).
            It sums to ``1 - iob[-1]``, the insulin that left IOB within the
            window, so it is on the same scale as the other models' activity;
            ``availability`` is not.
        availability: Plasma insulin, in units (the model's ``I`` compartment).
    """

    iob: np.ndarray
    activity: np.ndarray
    availability: np.ndarray


@functools.lru_cache(maxsize=64)
def hovorka_insulin_kernels(ts_min: float) -> HovorkaInsulinKernels:
    """Exact unit-dose Hovorka 2004 kernels on a ``ts_min``-minute grid, cached.

    The arrays are read-only because the cache shares them between callers.

    Raises:
        ValueError: If ``ts_min`` is not positive.
    """
    states = compartment_kernel(
        HOVORKA_INSULIN_RATES,
        ts_min,
        kernel_length(INSULIN_ACTION_WINDOW_MIN, ts_min),
    )
    iob = states.sum(axis=1)
    kernels = HovorkaInsulinKernels(
        iob=iob, activity=activity_from_iob(iob), availability=states[:, 2]
    )
    for kernel in kernels:
        kernel.flags.writeable = False
    return kernels


def create_iob_and_ins_availability_cols(df: pd.DataFrame, ts_min: int) -> pd.DataFrame:
    """
    Add insulin availability (INSULIN_AVAIL_COL) and insulin on board (IOB_COL).

    Each positive ``dose_units`` value starts a Hovorka 2004 response lasting
    INSULIN_ACTION_WINDOW_MIN; overlapping responses add up. The model is linear
    in dose, so the columns are the dose series convolved with the exact
    unit-dose kernels. Missing, zero and negative doses contribute nothing.

    Parameters:
        df (pd.DataFrame): One patient's data with a ``dose_units`` column, on a
            regular ``ts_min``-minute DatetimeIndex.
        ts_min (int): Grid step in minutes.

    Returns:
        pd.DataFrame: A copy of ``df`` with the two columns added.

    Raises:
        ValueError: If the index is not a regular ``ts_min``-minute grid.
    """
    result_df = df.copy()
    result_df[INSULIN_AVAIL_COL] = 0.0
    result_df[IOB_COL] = 0.0

    if not isinstance(result_df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index")
    if result_df.empty:
        return result_df
    require_regular_grid(result_df.index, ts_min)
    kernels = hovorka_insulin_kernels(ts_min)

    doses = result_df["dose_units"].to_numpy(dtype=float, na_value=np.nan)
    doses = np.where(doses > 0, doses, 0.0)
    num_positive_doses = int(np.count_nonzero(doses))
    logger.info(
        f"\tProcessing insulin dynamics: {num_positive_doses} rows with dose_units > 0"
    )
    if num_positive_doses == 0:
        logger.warning(
            f"\t\tNo positive dose_units found! dose_units stats: "
            f"min={result_df['dose_units'].min()}, max={result_df['dose_units'].max()}, "
            f"non-zero count={(result_df['dose_units'] != 0).sum()}"
        )
        return result_df

    result_df[INSULIN_AVAIL_COL] = convolve_dose_series(doses, kernels.availability)
    result_df[IOB_COL] = convolve_dose_series(doses, kernels.iob)
    return result_df
