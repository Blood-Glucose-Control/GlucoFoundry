# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..kinetics import (
    action_window_min,
    as_minutes,
    compartment_kernel,
    convolve_dose_series,
    curve_kernel,
    kernel_length,
    require_regular_grid,
)
from .constants import (
    CARB_ABSORPTION,
    CARB_AVAIL_COL,
    CARB_TMAX,
    COB_COL,
)
from .curves import linear_cob, parabolic_cob, piecewise_linear_cob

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

#: The model used when none is named. Every dataset loader takes it.
DEFAULT_CARB_MODEL = "hovorka"
#: The curve models: name -> fraction of a meal on board (see ``curves.py``).
_CURVES = {
    "linear": linear_cob,
    "piecewise_linear": piecewise_linear_cob,
    "parabolic": parabolic_cob,
}
#: Names accepted for a carbohydrate activation model.
CARB_MODELS = ("hovorka", *_CURVES)


@dataclass(frozen=True)
class CarbActivationModel:
    """Which carbohydrate activation model to use, with its parameters checked.

    ``hovorka`` takes no parameters. The other models are curves of the
    fraction of a meal on board (see ``curves.py`` for formulas and sources):

    * ``linear``: absorbed at a constant rate (Loop).
    * ``piecewise_linear``: the rate rises, holds, then falls (Loop).
    * ``parabolic``: the rate rises to a peak at half the absorption time and
      falls (GlucoDyn, and LoopKit 3.0).

    Each curve needs ``absorption_min``, the time a meal takes to be absorbed.
    ``delay_min`` holds the meal fully on board before the curve starts, as Loop
    does (10 minutes); it defaults to 0.

    Attributes:
        name: One of ``CARB_MODELS``.
        absorption_min: Minutes a meal takes to be absorbed, not counting the delay.
        delay_min: Minutes after the meal before absorption starts.

    Raises:
        ValueError: If the name is unknown, a parameter does not belong to the
            model, ``absorption_min`` is missing, or a value is out of range.
    """

    name: str = DEFAULT_CARB_MODEL
    absorption_min: float | None = None
    delay_min: float | None = None

    def __post_init__(self) -> None:
        if self.name not in CARB_MODELS:
            raise ValueError(
                f"Unknown carbohydrate activation model {self.name!r}. "
                f"Choose one of: {', '.join(CARB_MODELS)}."
            )
        given = {
            key: getattr(self, key)
            for key in ("absorption_min", "delay_min")
            if getattr(self, key) is not None
        }
        if self.name == "hovorka":
            if given:
                raise ValueError(
                    "Carbohydrate activation model 'hovorka' does not take "
                    f"{', '.join(sorted(given))}; it takes no parameters."
                )
            return
        if "absorption_min" not in given:
            raise ValueError(
                f"The {self.name} carbohydrate curve needs absorption_min, the "
                "minutes a meal takes to be absorbed."
            )
        absorption_min = as_minutes("absorption_min", self.absorption_min)
        delay_min = as_minutes("delay_min", given.get("delay_min", 0.0), zero_ok=True)
        object.__setattr__(self, "absorption_min", absorption_min)
        object.__setattr__(self, "delay_min", delay_min)

    def identity(self) -> dict[str, str | float]:
        """The name and parameters that fix the curve, as plain values.

        For records that must tell two models apart, such as a processed
        snapshot's manifest.
        """
        identity: dict[str, str | float] = {"model": self.name}
        for key in ("absorption_min", "delay_min"):
            value = getattr(self, key)
            if value is not None:
                identity[key] = value
        return identity


def as_carb_model(model: str | CarbActivationModel) -> CarbActivationModel:
    """Return ``model`` as a checked CarbActivationModel; a string is a model name.

    Raises:
        ValueError: If the name is unknown, the model needs parameters that a
            bare name cannot give, or ``model`` is neither.
    """
    if isinstance(model, CarbActivationModel):
        return model
    if isinstance(model, str):
        return CarbActivationModel(model)
    raise ValueError(
        "A carbohydrate activation model is a name or a CarbActivationModel, "
        f"got {model!r}"
    )


class CarbKernels(NamedTuple):
    """Response to one gram of carbohydrate eaten at ``t = 0``, one value per grid time.

    Hovorka kernels cover the grid times before CARB_ACTION_WINDOW_MIN. Curve
    kernels run through the first grid time at or after the end of absorption.

    Attributes:
        cob: Carbohydrate on board (grams still to be absorbed). Hovorka counts
            only the CARB_ABSORPTION fraction of a meal; the curves count all
            of it.
        availability: Carbohydrate in the second gut compartment, in grams
            (the Hovorka model's ``q2``). None for the curve models, which
            have no gut compartments.
    """

    cob: np.ndarray
    availability: np.ndarray | None


def _read_only(kernels: CarbKernels) -> CarbKernels:
    for kernel in kernels:
        if kernel is not None:
            kernel.flags.writeable = False
    return kernels


@functools.lru_cache(maxsize=64)
def hovorka_carb_kernels(ts_min: float) -> CarbKernels:
    """Exact unit-meal Hovorka kernels on a ``ts_min``-minute grid, cached.

    The arrays are read-only because the cache shares them between callers.

    Raises:
        ValueError: If ``ts_min`` is not positive.
    """
    states = CARB_ABSORPTION * compartment_kernel(
        HOVORKA_CARB_RATES, ts_min, kernel_length(CARB_ACTION_WINDOW_MIN, ts_min)
    )
    return _read_only(CarbKernels(cob=states.sum(axis=1), availability=states[:, 1]))


@functools.lru_cache(maxsize=512)
def _curve_carb_kernels(model: CarbActivationModel, ts_min: float) -> CarbKernels:
    """Unit-meal kernels of a curve model on a ``ts_min``-minute grid, cached."""
    absorption_min = model.absorption_min
    assert absorption_min is not None  # every curve model requires it
    on_board = functools.partial(_CURVES[model.name], absorption_min=absorption_min)
    cob = curve_kernel(on_board, absorption_min, ts_min, model.delay_min or 0.0)
    return _read_only(CarbKernels(cob=cob, availability=None))


def carb_kernels(model: str | CarbActivationModel, ts_min: float) -> CarbKernels:
    """Unit-meal kernels of ``model`` on a ``ts_min``-minute grid, cached.

    The arrays are read-only because the cache shares them between callers.

    Args:
        model: A model name or a CarbActivationModel.
        ts_min: Grid step in minutes.

    Raises:
        ValueError: If the model is not valid or ``ts_min`` is not positive.
    """
    model = as_carb_model(model)
    if model.name == "hovorka":
        return hovorka_carb_kernels(ts_min)
    return _curve_carb_kernels(model, ts_min)


def create_cob_and_carb_availability_cols(
    df: pd.DataFrame,
    ts_min: int,
    model: str | CarbActivationModel = DEFAULT_CARB_MODEL,
) -> pd.DataFrame:
    """
    Add carbohydrate on board (COB_COL) and carbohydrate availability (CARB_AVAIL_COL).

    Each non-missing ``carbohydrate_g`` value starts one response of the
    activation model; overlapping responses add up. Every model is linear in the
    meal size, so the columns are the carbohydrate series convolved with the
    model's unit-meal kernels. Missing values contribute nothing.

    With the default, ``hovorka``, a response lasts CARB_ACTION_WINDOW_MIN, COB
    counts the CARB_ABSORPTION fraction of each meal and CARB_AVAIL_COL is the
    second gut compartment. The curve models (``linear``, ``piecewise_linear``,
    ``parabolic``) count the whole meal and have no gut compartments, so with
    them CARB_AVAIL_COL is NaN.

    Parameters:
        df (pd.DataFrame): One patient's data with a ``carbohydrate_g`` column, on
            a regular ``ts_min``-minute DatetimeIndex.
        ts_min (int): Grid step in minutes.
        model: The carbohydrate activation model: a name from ``CARB_MODELS``
            or a CarbActivationModel carrying parameters.

    Returns:
        pd.DataFrame: A copy of ``df`` with the two columns added.

    Raises:
        ValueError: If the model is not valid, or the index is not a regular
            ``ts_min``-minute grid.
    """
    model = as_carb_model(model)
    result_df = df.copy()
    result_df[COB_COL] = 0.0
    result_df[CARB_AVAIL_COL] = 0.0 if model.name == "hovorka" else np.nan

    if not isinstance(result_df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index")
    if result_df.empty:
        return result_df
    require_regular_grid(result_df.index, ts_min)

    logger.info("\tProcessing glucose dynamics")
    carbs = result_df["carbohydrate_g"].to_numpy(dtype=float, na_value=np.nan)
    kernels = carb_kernels(model, ts_min)
    result_df[COB_COL] = convolve_dose_series(carbs, kernels.cob)
    if kernels.availability is not None:
        result_df[CARB_AVAIL_COL] = convolve_dose_series(carbs, kernels.availability)
    return result_df
