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

#: The model used when none is named. Every dataset loader takes it.
DEFAULT_CARB_MODEL = "hovorka"
#: Names accepted for a carbohydrate activation model.
CARB_MODELS = ("hovorka",)


@dataclass(frozen=True)
class CarbActivationModel:
    """Which carbohydrate activation model to use, checked.

    ``hovorka`` is the only model and takes no parameters.

    Attributes:
        name: One of ``CARB_MODELS``.

    Raises:
        ValueError: If the name is unknown.
    """

    name: str = DEFAULT_CARB_MODEL

    def __post_init__(self) -> None:
        if self.name not in CARB_MODELS:
            raise ValueError(
                f"Unknown carbohydrate activation model {self.name!r}. "
                f"Choose one of: {', '.join(CARB_MODELS)}."
            )

    def identity(self) -> dict[str, str | float]:
        """The name and parameters that fix the curve, as plain values.

        For records that must tell two models apart, such as a processed
        snapshot's manifest.
        """
        return {"model": self.name}


def as_carb_model(model: str | CarbActivationModel) -> CarbActivationModel:
    """Return ``model`` as a checked CarbActivationModel; a string is a model name.

    Raises:
        ValueError: If the name is unknown, or ``model`` is neither.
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

    Hovorka kernels cover the grid times before CARB_ACTION_WINDOW_MIN.

    Attributes:
        cob: Carbohydrate on board (grams still to be absorbed; for Hovorka,
            after the CARB_ABSORPTION fraction).
        availability: Carbohydrate in the second gut compartment, in grams
            (the Hovorka model's ``q2``).
    """

    cob: np.ndarray
    availability: np.ndarray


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
    kernels = CarbKernels(cob=states.sum(axis=1), availability=states[:, 1])
    for kernel in kernels:
        kernel.flags.writeable = False
    return kernels


def carb_kernels(model: str | CarbActivationModel, ts_min: float) -> CarbKernels:
    """Unit-meal kernels of ``model`` on a ``ts_min``-minute grid, cached.

    The arrays are read-only because the cache shares them between callers.

    Args:
        model: A model name or a CarbActivationModel.
        ts_min: Grid step in minutes.

    Raises:
        ValueError: If the model is not valid or ``ts_min`` is not positive.
    """
    as_carb_model(model)  # hovorka is the only model
    return hovorka_carb_kernels(ts_min)


def create_cob_and_carb_availability_cols(
    df: pd.DataFrame,
    ts_min: int,
    model: str | CarbActivationModel = DEFAULT_CARB_MODEL,
) -> pd.DataFrame:
    """
    Add carbohydrate on board (COB_COL) and carbohydrate availability (CARB_AVAIL_COL).

    Each non-missing ``carbohydrate_g`` value starts one response of the
    activation model; overlapping responses add up. The model is linear in the
    meal size, so the columns are the carbohydrate series convolved with its
    unit-meal kernels. Missing values contribute nothing. With ``hovorka`` a
    response lasts CARB_ACTION_WINDOW_MIN.

    Parameters:
        df (pd.DataFrame): One patient's data with a ``carbohydrate_g`` column, on
            a regular ``ts_min``-minute DatetimeIndex.
        ts_min (int): Grid step in minutes.
        model: The carbohydrate activation model: a name from ``CARB_MODELS``
            or a CarbActivationModel.

    Returns:
        pd.DataFrame: A copy of ``df`` with the two columns added.

    Raises:
        ValueError: If the model is not valid, or the index is not a regular
            ``ts_min``-minute grid.
    """
    model = as_carb_model(model)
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
    kernels = carb_kernels(model, ts_min)
    result_df[COB_COL] = convolve_dose_series(carbs, kernels.cob)
    result_df[CARB_AVAIL_COL] = convolve_dose_series(carbs, kernels.availability)
    return result_df
