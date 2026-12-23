# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..kinetics import (
    action_window_min,
    compartment_kernel,
    convolve_dose_series,
    kernel_length,
    require_regular_grid,
)
from .constants import (
    CARB_ABSORPTION,
    CARB_AVAIL_COL,
    CARB_TMAX,
    COB_COL,
)

logger = logging.getLogger(__name__)


# Hovorka 2004 carbohydrate absorption: two gut compartments in series, each
# emptying at rate 1 / CARB_TMAX. Only CARB_ABSORPTION of a meal enters them.
# https://ieeexplore.ieee.org/ielx7/4664312/10398544/10313965/supp1-3331297.pdf?arnumber=10313965
#: Rate matrix (per minute) of the gut compartments q1 and q2, in that order.
HOVORKA_CARB_RATES = np.array(
    [
        [-1 / CARB_TMAX, 0.0],
        [1 / CARB_TMAX, -1 / CARB_TMAX],
    ]
)
HOVORKA_CARB_RATES.flags.writeable = False
#: Minutes until less than 1% of a meal's absorbed carbohydrate is still on
#: board (``ON_BOARD_TOLERANCE``).
CARB_ACTION_WINDOW_MIN = action_window_min(HOVORKA_CARB_RATES)


class HovorkaCarbKernels(NamedTuple):
    """Response to one gram of carbohydrate eaten at ``t = 0``, one value per grid time.

    The kernels cover the grid times before CARB_ACTION_WINDOW_MIN.

    Attributes:
        cob: Carbohydrate on board (grams still to be absorbed, after the
            CARB_ABSORPTION fraction).
        availability: Carbohydrate in the second gut compartment, in grams
            (the model's ``q2``).
    """

    cob: np.ndarray
    availability: np.ndarray


@functools.lru_cache(maxsize=64)
def hovorka_carb_kernels(ts_min: float) -> HovorkaCarbKernels:
    """Exact unit-meal Hovorka kernels on a ``ts_min``-minute grid, cached.

    The arrays are read-only because the cache shares them between callers.

    Raises:
        ValueError: If ``ts_min`` is not positive.
    """
    states = CARB_ABSORPTION * compartment_kernel(
        HOVORKA_CARB_RATES, ts_min, kernel_length(CARB_ACTION_WINDOW_MIN, ts_min)
    )
    kernels = HovorkaCarbKernels(cob=states.sum(axis=1), availability=states[:, 1])
    for kernel in kernels:
        kernel.flags.writeable = False
    return kernels


def create_cob_and_carb_availability_cols(
    df: pd.DataFrame, ts_min: int
) -> pd.DataFrame:
    """
    Add carbohydrate on board (COB_COL) and carbohydrate availability (CARB_AVAIL_COL).

    Each non-missing ``carbohydrate_g`` value starts a Hovorka response lasting
    CARB_ACTION_WINDOW_MIN; overlapping responses add up. The model is linear in
    the meal size, so the columns are the carbohydrate series convolved with the
    exact unit-meal kernels. Missing values contribute nothing.

    Parameters:
        df (pd.DataFrame): One patient's data with a ``carbohydrate_g`` column, on
            a regular ``ts_min``-minute DatetimeIndex.
        ts_min (int): Grid step in minutes.

    Returns:
        pd.DataFrame: A copy of ``df`` with the two columns added.

    Raises:
        ValueError: If the index is not a regular ``ts_min``-minute grid.
    """
    result_df = df.copy()
    result_df[COB_COL] = 0.0
    result_df[CARB_AVAIL_COL] = 0.0

    if not isinstance(result_df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index")
    if result_df.empty:
        return result_df
    require_regular_grid(result_df.index, ts_min)

    logger.info("\tProcessing glucose dynamics")
    carbs = result_df["carbohydrate_g"].to_numpy(dtype=float, na_value=np.nan)
    kernels = hovorka_carb_kernels(ts_min)
    result_df[COB_COL] = convolve_dose_series(carbs, kernels.cob)
    result_df[CARB_AVAIL_COL] = convolve_dose_series(carbs, kernels.availability)
    return result_df
