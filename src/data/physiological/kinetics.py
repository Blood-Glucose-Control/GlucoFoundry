# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Unit-dose kernels and their convolution for insulin and carbohydrate kinetics.

Every activation model here is linear in dose: on a regular time grid, the
response to a dose series is the series convolved with the response to a single
unit dose (the *kernel*). This module holds what the models share: the exact
kernel of a linear compartment model and the window it covers, the kernel of a
model given as an on-board curve, the grid check, the convolution, and the
activity kernel derived from an on-board kernel. Each model defines its rate
matrix or curve and builds its kernels next to it (see
``insulin_model.insulin_kernels`` and ``carb_model.carb_kernels``).
"""

import math
from numbers import Real
from typing import Callable

import numpy as np
import pandas as pd
from scipy.linalg import expm

#: A kernel runs until less than this fraction of the dose is still on board.
ON_BOARD_TOLERANCE = 0.01
#: The longest action window ``action_window_min`` searches, in minutes.
MAX_ACTION_WINDOW_MIN = 7 * 24 * 60


def as_minutes(name: str, value: object, *, zero_ok: bool = False) -> float:
    """Return a model parameter given in minutes as a float, checked.

    Raises:
        ValueError: If ``value`` is not a finite number above zero (or, with
            ``zero_ok``, zero or more). ``name`` is the parameter's name in the
            message.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number of minutes, got {value!r}")
    minutes = float(value)
    in_range = minutes >= 0 if zero_ok else minutes > 0
    if not math.isfinite(minutes) or not in_range:
        what = "zero or more" if zero_ok else "positive"
        raise ValueError(f"{name} must be a {what} number of minutes, got {value!r}")
    return minutes


def compartment_kernel(rates: np.ndarray, ts_min: float, n_steps: int) -> np.ndarray:
    """Exact amount in each compartment after a unit dose, every ``ts_min`` minutes.

    ``rates`` is the matrix ``A`` of the linear model ``dx/dt = A x``. The unit
    dose enters the first compartment at ``t = 0``. The solution is advanced by
    the matrix exponential ``expm(A * ts_min)``, which is exact for any step, so
    the values do not depend on the grid beyond where the curve is sampled.

    Returns:
        Array of shape ``(n_steps, n_compartments)``; row ``k`` is the state at
        ``t = k * ts_min``.

    Raises:
        ValueError: If ``ts_min`` is not positive or ``n_steps`` is less than 1.
    """
    if ts_min <= 0:
        raise ValueError(f"ts_min must be a positive number of minutes, got {ts_min}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    # A copy: scipy 1.11 (the Moirai environment) rejects a read-only matrix in
    # expm from 3x3 up, and the model constants are read-only (#296).
    rates = np.array(rates, dtype=float)
    step = expm(rates * ts_min)
    states = np.zeros((n_steps, rates.shape[0]))
    states[0, 0] = 1.0
    for k in range(1, n_steps):
        states[k] = step @ states[k - 1]
    return states


def action_window_min(rates: np.ndarray) -> int:
    """Whole minutes until less than ``ON_BOARD_TOLERANCE`` of a unit dose is on board.

    ``rates`` must hold only the compartments a dose passes through before it
    leaves the model, so the amount on board is the sum over all compartments.

    Raises:
        ValueError: If the dose is still on board after ``MAX_ACTION_WINDOW_MIN``.
    """
    # A copy: scipy 1.11 (the Moirai environment) rejects a read-only matrix in
    # expm from 3x3 up, and the model constants are read-only (#296).
    rates = np.array(rates, dtype=float)
    step = expm(rates)
    state = np.zeros(rates.shape[0])
    state[0] = 1.0
    for minute in range(1, MAX_ACTION_WINDOW_MIN + 1):
        state = step @ state
        if state.sum() < ON_BOARD_TOLERANCE:
            return minute
    raise ValueError(
        f"More than {ON_BOARD_TOLERANCE:.0%} of a unit dose is still on board after "
        f"{MAX_ACTION_WINDOW_MIN} minutes; check the model's rate constants."
    )


def kernel_length(window_min: float, ts_min: float) -> int:
    """Number of grid times ``0, ts_min, 2 * ts_min, ...`` before ``window_min``.

    Rounds up, so a kernel always has at least the dose row and the first grid
    time it leaves out is at or past the window.

    Raises:
        ValueError: If ``ts_min`` is not positive.
    """
    if ts_min <= 0:
        raise ValueError(f"ts_min must be a positive number of minutes, got {ts_min}")
    return math.ceil(window_min / ts_min)


def curve_kernel(
    on_board: Callable[[np.ndarray], np.ndarray],
    duration_min: float,
    ts_min: float,
    delay_min: float = 0.0,
) -> np.ndarray:
    """Sample an on-board curve after a unit dose, every ``ts_min`` minutes.

    For models given as a formula for the fraction still on board rather than
    as compartments. The dose is fully on board until ``delay_min``, follows
    ``on_board(t - delay_min)`` for the next ``duration_min`` minutes, and is
    gone from ``delay_min + duration_min``. Values of the curve outside [0, 1]
    are clipped.

    The kernel runs through the first grid time at or after
    ``delay_min + duration_min``, so it starts at 1 and ends at 0 and its
    activity (``activity_from_iob``) accounts for the whole dose.

    Args:
        on_board: Fraction on board ``t`` minutes after the dose starts to act;
            called only with ``0 < t < duration_min``.
        duration_min: Minutes the dose acts for, not counting the delay.
        ts_min: Grid step in minutes.
        delay_min: Minutes before the dose starts to act.

    Raises:
        ValueError: If ``ts_min`` or ``duration_min`` is not positive, or
            ``delay_min`` is negative.
    """
    if duration_min <= 0:
        raise ValueError(
            f"duration_min must be a positive number of minutes, got {duration_min}"
        )
    if delay_min < 0:
        raise ValueError(f"delay_min must not be negative, got {delay_min}")
    n_steps = kernel_length(delay_min + duration_min, ts_min) + 1
    t = np.arange(n_steps, dtype=float) * ts_min - delay_min
    kernel = np.ones(n_steps)
    acting = (t > 0) & (t < duration_min)
    kernel[acting] = np.clip(on_board(t[acting]), 0.0, 1.0)
    kernel[t >= duration_min] = 0.0
    return kernel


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
