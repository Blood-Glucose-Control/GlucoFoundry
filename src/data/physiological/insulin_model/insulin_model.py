# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..kinetics import (
    action_window_min,
    activity_from_iob,
    compartment_kernel,
    convolve_dose_series,
    curve_kernel,
    kernel_length,
    require_regular_grid,
)
from .constants import (
    INSULIN_AVAIL_COL,
    IOB_COL,
    KE,
    TMAX,
)
from .curves import (
    BILINEAR_DIA_MIN,
    BILINEAR_MIN_DIA_MIN,
    EXPONENTIAL_PRESETS,
    WALSH_POLYNOMIALS,
    bilinear_iob,
    exponential_iob,
    walsh_iob,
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

#: The model used when none is named. Every dataset loader takes it.
DEFAULT_INSULIN_MODEL = "hovorka"
#: Names accepted for an insulin activation model.
INSULIN_MODELS = ("hovorka", "bilinear", "exponential", "walsh")
#: The parameters each model takes, besides its name.
_MODEL_PARAMETERS: dict[str, tuple[str, ...]] = {
    "hovorka": (),
    "bilinear": ("dia_min",),
    "exponential": ("preset", "peak_min", "dia_min", "delay_min"),
    "walsh": ("dia_min", "delay_min"),
}


@dataclass(frozen=True)
class InsulinActivationModel:
    """Which insulin activation model to use, with its parameters checked.

    ``hovorka`` takes no parameters. The other models are curves of the
    fraction of a dose on board (see ``curves.py`` for formulas and sources):

    * ``bilinear``: the OpenAPS bilinear curve. ``dia_min`` defaults to 180, the
      DIA the curve is defined at, and must be at least 180.
    * ``exponential``: the Loop and OpenAPS exponential curve. Give a ``preset``
      (a key of ``EXPONENTIAL_PRESETS``), or ``peak_min`` and ``dia_min`` with
      ``dia_min > 2 * peak_min``. ``delay_min`` defaults to 0.
    * ``walsh``: the Walsh curve. ``dia_min`` must be 180, 240, 300 or 360.
      ``delay_min`` defaults to 0.

    ``delay_min`` holds the dose fully on board before the curve starts, as Loop
    does (10 minutes in its presets). After construction the fields hold the
    values in use: a preset is expanded and defaults are filled in.

    Attributes:
        name: One of ``INSULIN_MODELS``.
        preset: Name of the exponential preset the parameters came from, if any.
            Two models with the same parameters are equal whatever the preset.
        dia_min: Duration of insulin action in minutes, not counting the delay.
        peak_min: Minutes from the start of action to peak activity.
        delay_min: Minutes after the dose before it starts to act.

    Raises:
        ValueError: If the name is unknown, a parameter does not belong to the
            model, a required one is missing, or a value is out of range.
    """

    name: str = DEFAULT_INSULIN_MODEL
    preset: str | None = field(default=None, compare=False)
    dia_min: float | None = None
    peak_min: float | None = None
    delay_min: float | None = None

    def __post_init__(self) -> None:
        if self.name not in INSULIN_MODELS:
            raise ValueError(
                f"Unknown insulin activation model {self.name!r}. "
                f"Choose one of: {', '.join(INSULIN_MODELS)}."
            )
        allowed = _MODEL_PARAMETERS[self.name]
        given = {
            key: getattr(self, key)
            for key in ("preset", "dia_min", "peak_min", "delay_min")
            if getattr(self, key) is not None
        }
        unexpected = sorted(set(given) - set(allowed))
        if unexpected:
            takes = ", ".join(allowed) if allowed else "no parameters"
            raise ValueError(
                f"Insulin activation model {self.name!r} does not take "
                f"{', '.join(unexpected)}; it takes {takes}."
            )
        values = {
            key: _minutes(key, value) for key, value in given.items() if key != "preset"
        }
        resolve = getattr(self, f"_resolve_{self.name}")
        for key, value in resolve(values).items():
            object.__setattr__(self, key, value)

    def _resolve_hovorka(self, values: dict[str, float]) -> dict[str, float]:
        return {}

    def _resolve_bilinear(self, values: dict[str, float]) -> dict[str, float]:
        dia_min = values.get("dia_min", BILINEAR_DIA_MIN)
        if dia_min < BILINEAR_MIN_DIA_MIN:
            raise ValueError(
                f"The bilinear curve needs dia_min of at least "
                f"{BILINEAR_MIN_DIA_MIN:g} minutes, got {dia_min:g}"
            )
        return {"dia_min": dia_min}

    def _resolve_exponential(self, values: dict[str, float]) -> dict[str, float]:
        if self.preset is not None:
            if values:
                raise ValueError(
                    "Give the exponential curve a preset, or peak_min and dia_min, "
                    f"not both (preset {self.preset!r} with {', '.join(sorted(values))})."
                )
            if self.preset not in EXPONENTIAL_PRESETS:
                raise ValueError(
                    f"Unknown exponential preset {self.preset!r}. "
                    f"Choose one of: {', '.join(EXPONENTIAL_PRESETS)}."
                )
            return {
                key: float(value)
                for key, value in EXPONENTIAL_PRESETS[self.preset]._asdict().items()
            }
        missing = [key for key in ("peak_min", "dia_min") if key not in values]
        if missing:
            raise ValueError(
                "The exponential curve needs a preset, or peak_min and dia_min "
                f"(missing {', '.join(missing)}). "
                f"Presets: {', '.join(EXPONENTIAL_PRESETS)}."
            )
        if values["dia_min"] <= 2 * values["peak_min"]:
            raise ValueError(
                "The exponential curve needs dia_min greater than 2 * peak_min, "
                f"got dia_min={values['dia_min']:g} and peak_min={values['peak_min']:g}"
            )
        return {"delay_min": 0.0, **values}

    def _resolve_walsh(self, values: dict[str, float]) -> dict[str, float]:
        if values.get("dia_min") not in WALSH_POLYNOMIALS:
            raise ValueError(
                f"The Walsh curve needs dia_min of {sorted(WALSH_POLYNOMIALS)} "
                f"minutes, got {values.get('dia_min')}"
            )
        return {"delay_min": 0.0, **values}

    def identity(self) -> dict[str, str | float]:
        """The name and parameters that fix the curve, as plain values.

        For records that must tell two models apart, such as a processed
        snapshot's manifest. The preset name is left out: the same parameters
        give the same curve.
        """
        identity: dict[str, str | float] = {"model": self.name}
        for key in ("dia_min", "peak_min", "delay_min"):
            value = getattr(self, key)
            if value is not None:
                identity[key] = value
        return identity


def _minutes(key: str, value: object) -> float:
    """``value`` as a finite number of minutes: positive, or zero for a delay."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number of minutes, got {value!r}")
    minutes = float(value)
    in_range = minutes >= 0 if key == "delay_min" else minutes > 0
    if not math.isfinite(minutes) or not in_range:
        what = "zero or more" if key == "delay_min" else "positive"
        raise ValueError(f"{key} must be a {what} number of minutes, got {value!r}")
    return minutes


def as_insulin_model(model: str | InsulinActivationModel) -> InsulinActivationModel:
    """Return ``model`` as a checked InsulinActivationModel; a string is a model name.

    Raises:
        ValueError: If the name is unknown, the model needs parameters that a
            bare name cannot give, or ``model`` is neither.
    """
    if isinstance(model, InsulinActivationModel):
        return model
    if isinstance(model, str):
        return InsulinActivationModel(model)
    raise ValueError(
        "An insulin activation model is a name or an InsulinActivationModel, "
        f"got {model!r}"
    )


class InsulinKernels(NamedTuple):
    """Response to one unit of insulin given at ``t = 0``, one value per grid time.

    Hovorka kernels cover the grid times before INSULIN_ACTION_WINDOW_MIN. Curve
    kernels run through the first grid time at or after the end of action.

    Attributes:
        iob: Insulin on board (units remaining).
        activity: Insulin that left IOB in each step (see ``activity_from_iob``).
            It is on the same scale for every model; ``availability`` is not.
        availability: Plasma insulin, in units (the Hovorka model's ``I``
            compartment). None for the curve models, which have no plasma
            compartment.
    """

    iob: np.ndarray
    activity: np.ndarray
    availability: np.ndarray | None


def _read_only(kernels: InsulinKernels) -> InsulinKernels:
    for kernel in kernels:
        if kernel is not None:
            kernel.flags.writeable = False
    return kernels


@functools.lru_cache(maxsize=64)
def hovorka_insulin_kernels(ts_min: float) -> InsulinKernels:
    """Exact unit-dose Hovorka 2004 kernels on a ``ts_min``-minute grid, cached.

    The activity kernel sums to ``1 - iob[-1]``, the insulin that left IOB
    within the window. The arrays are read-only because the cache shares them
    between callers.

    Raises:
        ValueError: If ``ts_min`` is not positive.
    """
    states = compartment_kernel(
        HOVORKA_INSULIN_RATES,
        ts_min,
        kernel_length(INSULIN_ACTION_WINDOW_MIN, ts_min),
    )
    iob = states.sum(axis=1)
    return _read_only(
        InsulinKernels(
            iob=iob, activity=activity_from_iob(iob), availability=states[:, 2]
        )
    )


@functools.lru_cache(maxsize=512)
def _curve_insulin_kernels(
    model: InsulinActivationModel, ts_min: float
) -> InsulinKernels:
    """Unit-dose kernels of a curve model on a ``ts_min``-minute grid, cached."""
    dia_min = model.dia_min
    assert dia_min is not None  # every curve model resolves a DIA
    if model.name == "exponential":
        assert model.peak_min is not None
        on_board = functools.partial(
            exponential_iob, peak_min=model.peak_min, dia_min=dia_min
        )
    elif model.name == "bilinear":
        on_board = functools.partial(bilinear_iob, dia_min=dia_min)
    else:
        on_board = functools.partial(walsh_iob, dia_min=dia_min)
    iob = curve_kernel(on_board, dia_min, ts_min, model.delay_min or 0.0)
    return _read_only(
        InsulinKernels(iob=iob, activity=activity_from_iob(iob), availability=None)
    )


def insulin_kernels(
    model: str | InsulinActivationModel, ts_min: float
) -> InsulinKernels:
    """Unit-dose kernels of ``model`` on a ``ts_min``-minute grid, cached.

    The arrays are read-only because the cache shares them between callers.

    Args:
        model: A model name or an InsulinActivationModel.
        ts_min: Grid step in minutes.

    Raises:
        ValueError: If the model is not valid or ``ts_min`` is not positive.
    """
    model = as_insulin_model(model)
    if model.name == "hovorka":
        return hovorka_insulin_kernels(ts_min)
    return _curve_insulin_kernels(model, ts_min)


def create_iob_and_ins_availability_cols(
    df: pd.DataFrame,
    ts_min: int,
    model: str | InsulinActivationModel = DEFAULT_INSULIN_MODEL,
) -> pd.DataFrame:
    """
    Add insulin availability (INSULIN_AVAIL_COL) and insulin on board (IOB_COL).

    Each positive ``dose_units`` value starts one response of the activation
    model; overlapping responses add up. Every model is linear in dose, so the
    columns are the dose series convolved with the model's unit-dose kernels.
    Missing, zero and negative doses contribute nothing.

    With the default, ``hovorka``, a response lasts INSULIN_ACTION_WINDOW_MIN and
    INSULIN_AVAIL_COL is plasma insulin. The curve models (``bilinear``,
    ``exponential``, ``walsh``) have no plasma compartment, so with them
    INSULIN_AVAIL_COL is NaN.

    Parameters:
        df (pd.DataFrame): One patient's data with a ``dose_units`` column, on a
            regular ``ts_min``-minute DatetimeIndex.
        ts_min (int): Grid step in minutes.
        model: The insulin activation model: a name from ``INSULIN_MODELS`` or
            an InsulinActivationModel carrying parameters.

    Returns:
        pd.DataFrame: A copy of ``df`` with the two columns added.

    Raises:
        ValueError: If the model is not valid, or the index is not a regular
            ``ts_min``-minute grid.
    """
    model = as_insulin_model(model)
    has_availability = model.name == "hovorka"
    result_df = df.copy()
    result_df[INSULIN_AVAIL_COL] = 0.0 if has_availability else np.nan
    result_df[IOB_COL] = 0.0

    if not isinstance(result_df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index")
    if result_df.empty:
        return result_df
    require_regular_grid(result_df.index, ts_min)
    kernels = insulin_kernels(model, ts_min)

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

    if kernels.availability is not None:
        result_df[INSULIN_AVAIL_COL] = convolve_dose_series(doses, kernels.availability)
    result_df[IOB_COL] = convolve_dose_series(doses, kernels.iob)
    return result_df
