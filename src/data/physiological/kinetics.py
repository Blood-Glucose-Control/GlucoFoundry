# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Unit-dose kernel convolution for insulin and carbohydrate kinetics.

The kinetics models are linear in dose. On a regular time grid, simulating each
dose separately and summing the curves gives the same result as convolving the
dose series once with the curve for a single unit dose (the *kernel*). This
module holds the pieces every model shares: the grid check, the convolution, and
the activity kernel derived from an on-board kernel. Each model builds its own
kernels next to its simulation (see ``insulin_model.hovorka_insulin_kernels`` and
``carb_model.hovorka_carb_kernels``).
"""

import numpy as np
import pandas as pd


def require_regular_grid(index: pd.Index, ts_min: int) -> None:
    """Raise unless ``index`` is a sorted DatetimeIndex with steps of exactly ``ts_min`` minutes.

    Convolution places the kernel by row position, so a gap, a duplicate, an
    unsorted row or a step other than ``ts_min`` would silently shift the curve
    in time. Steps are compared as absolute time, so a tz-aware grid that spans
    a DST change is still regular. An index with fewer than two rows and no NaT
    is regular.

    Raises:
        ValueError: If the index is not a DatetimeIndex, ``ts_min`` is not
            positive, the index contains NaT, or any step differs from
            ``ts_min`` minutes.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index")
    if ts_min <= 0:
        raise ValueError(f"ts_min must be a positive number of minutes, got {ts_min}")
    if index.hasnans:
        raise ValueError(
            f"Index is not a regular {ts_min}-minute grid: it contains NaT. "
            "Regularize the series before computing kinetics features."
        )
    if len(index) < 2:
        return
    steps = np.diff(index.values)
    off_grid = np.flatnonzero(steps != np.timedelta64(ts_min, "m"))
    if off_grid.size:
        i = off_grid[0]
        raise ValueError(
            f"Index is not a regular {ts_min}-minute grid: {off_grid.size} step(s) "
            f"differ, the first from {index[i]} to {index[i + 1]}. "
            "Regularize the series before computing kinetics features."
        )


def require_step_within_window(ts_min: int, t_action_max_min: int) -> None:
    """Raise if one grid step is longer than the model's action window.

    A kernel has ``t_action_max_min // ts_min`` entries. A longer step leaves it
    empty, so every row, even the one where the dose was given, would read 0.

    Raises:
        ValueError: If ``ts_min`` is greater than ``t_action_max_min``.
    """
    if ts_min > t_action_max_min:
        raise ValueError(
            f"Grid step of {ts_min} minutes is longer than the "
            f"{t_action_max_min}-minute action window, so the kinetics kernel "
            "would be empty."
        )


def convolve_dose_series(dose_series, kernel: np.ndarray) -> np.ndarray:
    """Convolve a dose series with a unit-dose kernel, keeping the series length.

    Missing doses count as zero. The output at row ``t`` is the sum over earlier
    doses ``d`` at row ``s <= t`` of ``d * kernel[t - s]``; curves that run past
    the last row are cut off.
    """
    dose = np.nan_to_num(np.asarray(dose_series, dtype=float))
    return np.convolve(dose, kernel)[: dose.shape[0]]


def activity_from_iob(iob: np.ndarray) -> np.ndarray:
    """Per-interval activity: the amount that left the on-board kernel in each step.

    ``activity[k]`` is ``iob[k-1] - iob[k]``, clipped at zero, and ``activity[0]``
    is 0 because nothing has been absorbed at the dose instant. The series sums
    to about ``iob[0] - iob[-1]``. Keeping activity on this scale gives every
    model the mass balance ``iob[t] = iob[t-1] - activity[t] + dose[t]``.
    """
    activity = -np.diff(iob, prepend=iob[0])
    return np.clip(activity, 0.0, None)
