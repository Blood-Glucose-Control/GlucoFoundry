# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..carb_model.constants import (
    T_ACTION_MAX_MIN,
)
from ..kinetics import (
    activity_from_iob,
    convolve_dose_series,
    require_regular_grid,
    require_step_within_window,
)
from .constants import (
    INSULIN_AVAIL_COL,
    IOB_COL,
    KE,
    TMAX,
)

logger = logging.getLogger(__name__)


# This function was ported to Python from a Matlab function provided by PJacobs on (08/10/2023)
# CMosquera verified/modified the code and verified correctness of outputs
# Uses a 2-compartment model to represent insulin on board
# From Hovorka 2004
# https://ieeexplore.ieee.org/ielx7/4664312/10398544/10313965/supp1-3331297.pdf?arnumber=10313965&tag=1
def calculate_insulin_availability_and_iob_single_delivery(
    insulin, ts_min, t_action_max_min
):
    """
    Simulates insulin absorption and availability using Hovorka's 3-compartment model (2004).

    Parameters:
        insulin (float): Amount of insulin injected (units).
        ts_min (int): Time step in minutes.
        t_action_max_min (int): Maximum duration of insulin action (minutes).

    Returns:
        ins_availability (numpy array): Insulin available in plasma over time.
        iob (numpy array): Insulin on board over time.
        s1 (numpy array): Subcutaneous insulin compartment 1 (q1).
        s2 (numpy array): Subcutaneous insulin compartment 2 (q2).
        I (numpy array): Plasma insulin concentration.
    """

    # Number of discrete time steps for the simulation
    result_array_size = t_action_max_min // ts_min

    # Initialize compartments
    q1 = np.zeros(result_array_size)  # Subcutaneous insulin (slow absorption)
    q2 = np.zeros(result_array_size)  # Insulin transitioning to plasma
    I_p = np.zeros(result_array_size)  # Plasma insulin concentration
    q4 = np.zeros(result_array_size)  # Insulin that has been eliminated

    # Initialize rate of change variables
    dq1 = np.zeros(result_array_size)
    dq2 = np.zeros(result_array_size)
    dI = np.zeros(result_array_size)
    dq4 = np.zeros(result_array_size)

    # Euler integration loop (iterating over time steps)
    for tt in range(result_array_size - 1):
        if tt == 0:
            # First time step: insulin is injected into q1
            dq1[tt] = -(q1[tt] / TMAX) + (insulin / ts_min)
        else:
            # Subsequent time steps: insulin decays from q1
            dq1[tt] = -(q1[tt] / TMAX)

        # Transfer insulin from q1 → q2
        dq2[tt] = (q1[tt] / TMAX) - (q2[tt] / TMAX)

        # Transfer insulin from q2 → plasma (I)
        dI[tt] = (q2[tt] / TMAX) - (KE * I_p[tt])

        # Track insulin that has been metabolized
        dq4[tt] = KE * I_p[tt]

        # Update compartments using Euler integration
        q1[tt + 1] = q1[tt] + dq1[tt] * ts_min
        q2[tt + 1] = q2[tt] + dq2[tt] * ts_min
        I_p[tt + 1] = I_p[tt] + dI[tt] * ts_min
        q4[tt + 1] = q4[tt] + dq4[tt] * ts_min

    # Compute insulin availability (plasma insulin)
    ins_availability = I_p

    # Compute Insulin on Board (IOB)
    iob = insulin - q4
    iob[iob < 0] = 0  # Ensure IOB never goes negative

    return ins_availability, iob, q1, q2, I_p


class HovorkaInsulinKernels(NamedTuple):
    """Response to one unit of insulin, one value per time step.

    Attributes:
        iob: Insulin on board (units remaining).
        activity: Insulin that left IOB in each step (see ``activity_from_iob``).
            It sums to ``1 - iob[-1]``, the insulin that left IOB within the
            window, so it is on the same scale as the other models' activity;
            ``availability`` is not.
        availability: Plasma insulin (the model's ``I`` compartment).
    """

    iob: np.ndarray
    activity: np.ndarray
    availability: np.ndarray


@functools.lru_cache(maxsize=64)
def hovorka_insulin_kernels(
    ts_min: int, t_action_max_min: int
) -> HovorkaInsulinKernels:
    """Unit-dose Hovorka 2004 kernels, cached by step and duration.

    The arrays are read-only because the cache shares them between callers.

    Raises:
        ValueError: If ``ts_min`` is longer than ``t_action_max_min``.
    """
    require_step_within_window(ts_min, t_action_max_min)
    availability, iob, _, _, _ = calculate_insulin_availability_and_iob_single_delivery(
        1.0, ts_min, t_action_max_min
    )
    kernels = HovorkaInsulinKernels(
        iob=iob, activity=activity_from_iob(iob), availability=availability
    )
    for kernel in kernels:
        kernel.flags.writeable = False
    return kernels


def create_iob_and_ins_availability_cols(df: pd.DataFrame, ts_min: int) -> pd.DataFrame:
    """
    Add insulin availability (INSULIN_AVAIL_COL) and insulin on board (IOB_COL).

    Each positive ``dose_units`` value starts a Hovorka 2004 response lasting
    T_ACTION_MAX_MIN; overlapping responses add up. The model is linear in dose,
    so the columns are the dose series convolved with the unit-dose kernels.
    Missing, zero and negative doses contribute nothing.

    Parameters:
        df (pd.DataFrame): One patient's data with a ``dose_units`` column, on a
            regular ``ts_min``-minute DatetimeIndex.
        ts_min (int): Grid step in minutes.

    Returns:
        pd.DataFrame: A copy of ``df`` with the two columns added.

    Raises:
        ValueError: If the index is not a regular ``ts_min``-minute grid, or
            ``ts_min`` is longer than T_ACTION_MAX_MIN.
    """
    result_df = df.copy()
    result_df[INSULIN_AVAIL_COL] = 0.0
    result_df[IOB_COL] = 0.0

    if not isinstance(result_df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index")
    if result_df.empty:
        return result_df
    require_regular_grid(result_df.index, ts_min)
    kernels = hovorka_insulin_kernels(ts_min, T_ACTION_MAX_MIN)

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
