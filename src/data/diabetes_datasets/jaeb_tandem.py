# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Rules shared by loaders of the Jaeb Center's Tandem t:slim X2 trials.

The Jaeb public releases of PEDAP (``wadwa_2023``), DCLP5 (``breton_2020``) and
DCLP3 (``brown_2019``) hold the same kinds of table: pump logs of CGM readings
and insulin delivery, and case report forms with weight, height and laboratory
results by visit. The functions here take columns, not file names, because the
releases name their files and columns differently.

``wadwa_2023`` and ``breton_2020`` use them. The basal logs differ: PEDAP has a
record every 5 minutes (``rate_on_grid``), DCLP5 and DCLP3 have one when the rate
changes (``mean_rate_on_grid``). ``brown_2019`` is older than this module and
does not use it; ``pump_cgm_mg_dl`` accepts its pump CGM table (checked on the
raw files on 2026-12-27).
"""

from collections.abc import Collection
from datetime import timedelta
from typing import Literal

import numpy as np
import pandas as pd

from ..models import ColumnNames
from ..physiological.carb_model.carb_model import CARB_ACTION_WINDOW_MIN
from ..physiological.insulin_model.insulin_model import INSULIN_ACTION_WINDOW_MIN
from ..physiological.kinetics import kernel_length

#: Timestamps in the PEDAP tables and the DCLP5 pump tables, for example "11/7/2020 12:03:55 AM"
JAEB_DATETIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"
#: Midnight is written as the date alone, for example "11/7/2020"
JAEB_DATE_FORMAT = "%m/%d/%Y"

# ``HighLowIndicator`` in the pump's CGM table (``...TandemCGMDATAGXB``)
PUMP_CGM_IN_RANGE = 0
PUMP_CGM_ABOVE_RANGE = 1
PUMP_CGM_BELOW_RANGE = 2

#: A value that applies to all of the record before its first visit starts here
_BEFORE_ANY_RECORD = pd.Timestamp("1900-01-01")

_KG_PER_UNIT = {"kg": 1.0, "lbs": 0.45359237}
_CM_PER_UNIT = {"cm": 1.0, "in": 2.54}


def parse_jaeb_datetime(values: pd.Series) -> pd.Series:
    """Parse Jaeb timestamps written as ``M/D/YYYY h:mm:ss AM`` or as a date alone.

    An explicit format avoids pandas parsing millions of rows one at a time.
    Missing values stay ``NaT``.

    Raises:
        ValueError: If a value matches neither format.
    """
    parsed = pd.Series(
        pd.to_datetime(values, format=JAEB_DATETIME_FORMAT, errors="coerce")
    )
    date_only = parsed.isna() & values.notna()
    parsed[date_only] = pd.to_datetime(
        values[date_only], format=JAEB_DATE_FORMAT, errors="coerce"
    )
    unparsed = parsed.isna() & values.notna()
    if unparsed.any():
        examples = list(pd.Series(values[unparsed]).unique()[:5])
        raise ValueError(
            f"{int(unparsed.sum())} timestamp(s) match neither "
            f"{JAEB_DATETIME_FORMAT!r} nor {JAEB_DATE_FORMAT!r}: {examples}"
        )
    return parsed


def pump_cgm_mg_dl(cgm_value: pd.Series, high_low_indicator: pd.Series) -> pd.Series:
    """Glucose in mg/dL from the pump's CGM table; out-of-range readings are missing.

    The pump logs a reading outside the sensor's 40-400 mg/dL range as 0, with
    ``HighLowIndicator`` 1 (above) or 2 (below). The true value is unknown, so
    it becomes ``NaN``.

    Raises:
        ValueError: If an indicator is not 0, 1 or 2, or if a reading of 0 and
            an out-of-range indicator do not go together.
    """
    value = pd.Series(pd.to_numeric(cgm_value))
    flag = pd.Series(pd.to_numeric(high_low_indicator))
    known = flag.isin([PUMP_CGM_IN_RANGE, PUMP_CGM_ABOVE_RANGE, PUMP_CGM_BELOW_RANGE])
    if not known.all():
        raise ValueError(
            f"Unknown HighLowIndicator value(s): {sorted(set(flag[~known]))}"
        )
    out_of_range = flag.ne(PUMP_CGM_IN_RANGE)
    mismatched = value.eq(0).ne(out_of_range)
    if mismatched.any():
        raise ValueError(
            f"{int(mismatched.sum())} pump CGM row(s) where a reading of 0 mg/dL "
            "and an out-of-range HighLowIndicator do not go together"
        )
    return value.where(~out_of_range).astype(float)


def nearest_step(
    times: "pd.Series | pd.DatetimeIndex",
    freq_mins: int,
    *,
    ties: Literal["even", "up"] = "even",
) -> pd.DatetimeIndex:
    """The grid step each time belongs to.

    Args:
        times: The times to place.
        freq_mins: Grid step in minutes.
        ties: Where a time exactly half-way between two steps goes. ``"even"``
            is what preprocessing/sampling.py does, and pairs up the readings of
            a sensor that reports half-way every time: every second step gets
            two and the others none. ``"up"`` gives each its own step.
    """
    series = pd.Series(times)
    if ties == "up":
        half_step = pd.Timedelta(minutes=freq_mins) / 2
        return pd.DatetimeIndex((series + half_step).dt.floor(f"{freq_mins}min"))
    return pd.DatetimeIndex(series.dt.round(f"{freq_mins}min"))


def spread_over_steps(
    starts: pd.DatetimeIndex,
    amounts: "np.ndarray | list[float] | pd.Series",
    duration_mins: "np.ndarray | list[float] | pd.Series",
    freq_mins: int,
) -> pd.Series:
    """Split each amount into equal shares over the grid steps its delivery covers.

    This is how the extended part of a bolus is put on the grid, by the rule the
    Aleppo loader uses: ``floor(duration / freq_mins)`` whole steps and at least
    one, with the first share in the step the start is rounded to and each later
    share one step after the last. Counting from the rounded start keeps a start
    exactly half-way between two steps from pairing its shares up.

    Args:
        starts: When each delivery started.
        amounts: The amount delivered, one per start.
        duration_mins: How long each delivery took, in minutes.
        freq_mins: Grid step in minutes.

    Returns:
        The amount per grid step, summed over deliveries, in time order.

    Raises:
        ValueError: If ``freq_mins`` is not positive, or a duration is missing
            or negative.
    """
    if freq_mins <= 0:
        raise ValueError(f"freq_mins must be a positive number of minutes: {freq_mins}")
    starts = pd.DatetimeIndex(starts)
    amounts = np.asarray(amounts, dtype=float)
    durations = np.asarray(duration_mins, dtype=float)
    if np.isnan(durations).any() or (durations < 0).any():
        raise ValueError("Every delivery needs a duration of zero minutes or more")
    if len(starts) == 0:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))

    steps = np.maximum(1, np.floor(durations / freq_mins)).astype(int)
    first_step = nearest_step(starts, freq_mins)
    step_number = np.concatenate([np.arange(n) for n in steps])
    times = np.repeat(first_step, steps) + pd.to_timedelta(
        step_number * freq_mins, unit="min"
    )
    shares = pd.Series(np.repeat(amounts / steps, steps), index=times)
    return pd.Series(shares.groupby(level=0).sum())


def bmi_from_weight_and_height(
    weight: pd.Series,
    weight_units: pd.Series,
    height: pd.Series,
    height_units: pd.Series,
) -> pd.Series:
    """Body-mass index (kg/m²) from a Jaeb physical-exam row.

    Weight is in ``lbs`` or ``kg`` and height in ``in`` or ``cm``. A row that
    lacks a value or its unit gives ``NaN``.

    Raises:
        ValueError: If a unit is none of those.
    """
    for units, known in ((weight_units, _KG_PER_UNIT), (height_units, _CM_PER_UNIT)):
        unknown = set(units.dropna()) - set(known)
        if unknown:
            raise ValueError(
                f"Unknown unit(s) {sorted(unknown)}; expected {list(known)}"
            )
    kg = pd.to_numeric(weight) * weight_units.map(_KG_PER_UNIT)
    metres = pd.to_numeric(height) * height_units.map(_CM_PER_UNIT) / 100
    return pd.Series(kg / metres**2, dtype=float)


def values_in_effect(
    times: pd.DatetimeIndex,
    measured_at: pd.DatetimeIndex,
    values: "np.ndarray | list[float] | pd.Series",
) -> np.ndarray:
    """The most recent measurement at each time, for a value measured at visits.

    Args:
        times: The times to fill.
        measured_at: When each measurement was taken, in any order.
        values: The measurements.

    Returns:
        One value per time; ``NaN`` before the first measurement.
    """
    held = np.full(len(times), np.nan)
    if len(measured_at) == 0:
        return held
    order = np.argsort(pd.DatetimeIndex(measured_at))
    measured = pd.DatetimeIndex(measured_at)[order]
    latest = measured.searchsorted(pd.DatetimeIndex(times), side="right") - 1
    known = latest >= 0
    held[known] = np.asarray(values, dtype=float)[order][latest[known]]
    return held


def hold_from_visits(
    measurements: pd.DataFrame,
    visits: pd.DataFrame,
    grid: pd.DatetimeIndex,
    baseline: Collection[str],
) -> np.ndarray:
    """Hold each measurement from the day of its visit until the next one.

    Several measurements of one visit are averaged. A baseline measurement also
    applies to the days before its visit. A later one is never carried back.

    Args:
        measurements: ``Visit`` and ``value``; rows without a value are ignored.
        visits: ``Visit`` and ``VisitDt``, one row per visit with a measurement.
        grid: The times to fill.
        baseline: Names of the visits that describe the baseline.

    Raises:
        ValueError: If a visit with a measurement does not have exactly one date.
    """
    measured = measurements.dropna(subset=["value"])
    per_visit = pd.Series(measured.groupby("Visit")["value"].mean())
    dated = pd.DataFrame(visits[visits["Visit"].isin(measured["Visit"])])
    dates = pd.Series(dated.set_index("Visit")["VisitDt"])
    if set(per_visit.index) != set(dates.index) or dates.index.has_duplicates:
        raise ValueError(
            f"Visits with a measurement {sorted(per_visit.index)} do not each have "
            f"one date: {sorted(dates.index)}"
        )
    dates[dates.index.isin(baseline)] = _BEFORE_ANY_RECORD
    return values_in_effect(
        grid, pd.DatetimeIndex(dates.reindex(per_visit.index)), per_visit.to_numpy()
    )


def rate_on_grid(
    grid: pd.DatetimeIndex,
    times: pd.DatetimeIndex,
    rates: "np.ndarray | list[float] | pd.Series",
    *,
    freq_mins: int,
    hold_steps: int,
) -> pd.Series:
    """The basal rate in effect in each grid step, from the pump's basal records.

    Each record goes to the nearest step, and a step keeps its last record. A
    step without one keeps the previous rate, for at most ``hold_steps`` steps in
    a row; after that the rate is unknown.

    Args:
        grid: The grid to fill, with a step of ``freq_mins``.
        times: When each rate was logged, in any order. Of records with the same
            time, the one given last counts.
        rates: The rates.
        freq_mins: Grid step in minutes.
        hold_steps: How many steps without a record a rate is held for.

    Returns:
        One rate per grid step; ``NaN`` where it is unknown.
    """
    logged = pd.Series(np.asarray(rates, dtype=float), index=pd.DatetimeIndex(times))
    logged = logged.sort_index(kind="stable")
    steps = nearest_step(pd.DatetimeIndex(logged.index), freq_mins)
    last_in_step = pd.Series(logged.groupby(steps).last())
    return last_in_step.reindex(grid).ffill(limit=hold_steps)


def mean_rate_on_grid(
    grid: pd.DatetimeIndex,
    times: pd.DatetimeIndex,
    rates: "np.ndarray | list[float] | pd.Series",
    *,
    freq_mins: int,
) -> pd.Series:
    """Average basal rate in each grid step, from a log of rate changes.

    A rate holds until the next record, however long that takes. A step covers
    half a step on either side of its mark, as ``nearest_step`` with ``ties="up"``
    places times, so the average times the length of the step is what the pump
    delivered in it, and the steps add up to the log.

    Args:
        grid: The grid to fill, with a step of ``freq_mins``.
        times: When each rate was logged, in any order. Of records with the same
            time, the one given last counts.
        rates: The rates. A missing rate means that it is unknown from then on.
        freq_mins: Grid step in minutes.

    Returns:
        One rate per grid step, averaged over the part of the step where it is
        known; ``NaN`` where it is unknown throughout.
    """
    logged = pd.Series(np.asarray(rates, dtype=float), index=pd.DatetimeIndex(times))
    logged = logged.sort_index(kind="stable")
    if len(logged) == 0 or len(grid) == 0:
        return pd.Series(np.nan, index=grid)
    changes = pd.DatetimeIndex(logged.index)
    half_step = pd.Timedelta(minutes=freq_mins) / 2
    edges = (grid - half_step).append(grid[-1:] + half_step)

    # Cut time at every edge and every change: one rate and one step per piece
    inside = changes[(changes > edges[0]) & (changes < edges[-1])]
    cuts = edges.union(inside).unique()
    starts = cuts[:-1]
    minutes = np.asarray((cuts[1:] - starts) / pd.Timedelta(minutes=1), dtype=float)
    record = changes.searchsorted(starts, side="right") - 1
    rate = np.where(record >= 0, logged.to_numpy()[np.maximum(record, 0)], np.nan)
    step = edges.searchsorted(starts, side="right") - 1

    is_known = ~np.isnan(rate)
    known_mins = np.bincount(
        step[is_known], weights=minutes[is_known], minlength=len(grid)
    )
    total = np.bincount(
        step[is_known], weights=(rate * minutes)[is_known], minlength=len(grid)
    )
    mean = np.full(len(grid), np.nan)
    np.divide(total, known_mins, out=mean, where=known_mins > 0)
    return pd.Series(mean, index=grid)


def pump_is_worn(
    times: pd.DatetimeIndex, signs_of_wear: pd.DatetimeIndex, max_gap: timedelta
) -> np.ndarray:
    """Whether the pump is worn at each time, judged by the records around it.

    A pump logs a basal rate from the moment it is switched on, worn or not. A
    CGM reading or a bolus shows that somebody is wearing it. A time counts as
    worn if it lies between two such signs that are at most ``max_gap`` apart.

    Args:
        times: The times to judge.
        signs_of_wear: When the pump logged a CGM reading or a bolus, in any order.
        max_gap: The longest stretch without a sign that still counts as worn.

    Returns:
        One boolean per time.
    """
    times = pd.DatetimeIndex(times)
    signs = pd.DatetimeIndex(signs_of_wear).sort_values()
    if len(signs) == 0:
        return np.zeros(len(times), dtype=bool)
    before = signs.searchsorted(times, side="right") - 1
    after = signs.searchsorted(times, side="left")
    between = (before >= 0) & (after < len(signs))
    worn = np.zeros(len(times), dtype=bool)
    worn[between] = signs[after[between]] - signs[before[between]] <= max_gap
    return worn


def wear_periods(
    signs_of_wear: pd.DatetimeIndex, max_gap: timedelta
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Start and end of each stretch in which ``pump_is_worn`` holds.

    Args:
        signs_of_wear: When the pump logged a CGM reading or a bolus, in any order.
        max_gap: The longest stretch without a sign that still counts as worn.

    Returns:
        The first and the last sign of each stretch, in time order.
    """
    signs = pd.DatetimeIndex(signs_of_wear).sort_values()
    if len(signs) == 0:
        return signs, signs
    is_break = np.asarray(signs[1:] - signs[:-1] > max_gap)
    return (
        pd.DatetimeIndex(signs[np.append(True, is_break)]),
        pd.DatetimeIndex(signs[np.append(is_break, True)]),
    )


def has_full_history(
    known: "np.ndarray | list[bool] | pd.Series", window_steps: int
) -> np.ndarray:
    """Whether each step and the ``window_steps - 1`` steps before it are all known.

    Insulin and carbohydrate on board add up the doses of a whole action window.
    The preprocessing pipeline counts a missing dose as zero, so where part of
    the window is unknown its result is too low and has to be left out. Nothing
    is known before the first step.
    """
    steps = pd.Series(np.asarray(known, dtype=float))
    return (steps.rolling(window_steps).sum() == window_steps).to_numpy()


def blank_unknown_on_board(
    processed: pd.DataFrame, known: np.ndarray, freq_mins: int
) -> pd.DataFrame:
    """Blank the on-board columns where part of their action window is unknown.

    Args:
        processed: Output of the preprocessing pipeline, on a regular grid.
        known: For each row, whether insulin and carbohydrates are recorded.
        freq_mins: Grid step in minutes.
    """
    blanked = processed.copy()
    for window_mins, on_board in (
        (
            INSULIN_ACTION_WINDOW_MIN,
            [ColumnNames.IOB.value, ColumnNames.INSULIN_AVAILABILITY.value],
        ),
        (
            CARB_ACTION_WINDOW_MIN,
            [ColumnNames.COB.value, ColumnNames.CARB_AVAILABILITY.value],
        ),
    ):
        is_known = has_full_history(known, kernel_length(window_mins, freq_mins))
        blanked.loc[~is_known, on_board] = np.nan
    return blanked
