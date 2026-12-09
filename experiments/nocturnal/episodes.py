# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Overnight-anchored episode builders for the nocturnal task.

Builds overnight episodes for nocturnal hypoglycemia forecasting: a context
window ending at an **anchor** with a fixed overnight forecast horizon after it.
The anchor is configurable (see :func:`build_overnight_episodes`):

- a **wall-clock time** (``datetime.time``), e.g. midnight or 22:00, repeated
  daily; or
- a :class:`MealRelativeAnchor`, which anchors each day's episode a fixed lead
  before the first meal of the day (an "announcement-based" overnight window).

Lives in the nocturnal recipe (not core) so the core stays experiment-agnostic;
resolved by name via the experiment registry.
"""

from dataclasses import dataclass
from datetime import time, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.data.preprocessing.data_splitting import split_multipatient_dataframe
from src.data.preprocessing.gap_handling import interpolate_small_gaps
from src.data.utils import get_patient_column
from src.evaluation.episode_builders import SAMPLING_INTERVAL_MINUTES


@dataclass(frozen=True)
class MealRelativeAnchor:
    """Anchor each day's episode relative to the first meal of that day.

    The forecast window ends ``lead`` before the first meal, so the anchor (the
    context/forecast boundary) is ``first_meal - forecast_horizon - lead``. With
    an 8 h forecast horizon and a 30 min lead, the episode is the 8 h window
    ending 30 min before breakfast (i.e. it starts 8.5 h before the meal).

    Attributes:
        lead: Gap between the end of the forecast window and the first meal.
        carb_col: Column holding per-step carbohydrate intake; a "meal" is any
            timestamp where this value is greater than zero.
    """

    lead: timedelta = timedelta(minutes=30)
    carb_col: str = "carbohydrate_g"


#: An episode anchor: a wall-clock time-of-day or a meal-relative spec.
Anchor = Union[time, MealRelativeAnchor]


def build_overnight_episodes(
    patient_df: pd.DataFrame,
    context_length: int,
    forecast_length: int,
    target_col: str = "bg_mM",
    covariate_cols: Optional[List[str]] = None,
    interval_mins: int = SAMPLING_INTERVAL_MINUTES,
    max_bg_gap_steps: int = 11,
    anchor: Anchor = time(0, 0),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build overnight-anchored episodes for nocturnal forecasting evaluation.

    Extracts context windows ending at the anchor with covariate values
    (e.g., IOB, COB) for both context and forecast horizon.

    Each episode contains:
        - anchor: the anchor timestamp (context/forecast boundary)
        - context_df: DataFrame with context_length rows (BG + covariates)
        - target_bg: numpy array of forecast_length ground truth BG values
        - future_covariates: Dict[covariate_name -> numpy array] for horizon

    Args:
        patient_df: DataFrame with DatetimeIndex for a single patient.
        context_length: Number of context steps (e.g., 512 for ~42.7 hours).
        forecast_length: Number of forecast steps (e.g., 72 for 6 hours).
        target_col: BG column name.
        covariate_cols: Covariate columns (e.g., ["iob"]). If None, covariates
            are not included but episodes are still built (BG-only).
        interval_mins: Sampling interval in minutes.
        anchor: Where to place each day's episode. A ``datetime.time`` anchors at
            that wall-clock time every day (default midnight); a
            :class:`MealRelativeAnchor` anchors a fixed lead before the first
            meal of each day.
        max_bg_gap_steps: Maximum consecutive missing BG steps to fill via
            linear interpolation before considering an episode invalid.
            Default is 11 (fills gaps up to 55 min at 5-min sampling).
            Set to 0 to disable interpolation entirely.

    Returns:
        Tuple of (episodes, skip_stats):
            - episodes: List of episode dicts. Empty if no valid windows exist.
            - skip_stats: Dict with keys:
                - total_anchors: Total midnight anchors considered
                - skipped_bg_nan: Count skipped due to missing BG values
                - interpolated_episodes: Count of episodes where gaps were filled
                - skipped_anchors: List of skipped anchor timestamps

    Note:
        Covariate availability is determined at the patient level — a covariate
        is "available" if it has ANY non-NaN values for this patient. Zero values
        (e.g., COB=0 when patient didn't eat) are valid data, not missing data.
        Episodes are only skipped when BG values are missing (required for eval).
    """
    skip_stats = {
        "total_anchors": 0,
        "skipped_bg_nan": 0,
        "interpolated_episodes": 0,
        "skipped_anchors": [],
    }
    df = patient_df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Validate target column exists
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in patient_df. "
            f"Available columns: {list(df.columns)}"
        )

    # Determine available covariates
    available_covs = []
    if covariate_cols:
        available_covs = [
            c for c in covariate_cols if c in df.columns and df[c].notna().any()
        ]

    # Reindex to regular grid. This may introduce NaN rows where data is missing.
    # BG NaN causes episode skip; covariate NaN is preserved (no forward-fill per
    # design rationale — we want to surface data quality issues, not mask them).
    freq = f"{interval_mins}min"
    grid = pd.date_range(
        df.index.min().floor(freq), df.index.max().floor(freq), freq=freq
    )
    df = df.reindex(grid)

    # Compute valid anchor range
    dt = pd.Timedelta(minutes=interval_mins)
    earliest = df.index.min() + context_length * dt
    latest = df.index.max() - (forecast_length - 1) * dt
    if latest < earliest:
        return [], skip_stats

    # Build episodes
    episodes = []
    cols_to_get = [target_col] + (covariate_cols or [])
    cols_to_get = [c for c in cols_to_get if c in df.columns]

    all_anchors = _anchor_timestamps(
        df,
        anchor,
        earliest=earliest,
        latest=latest,
        dt=dt,
        freq=freq,
        forecast_length=forecast_length,
    )
    skip_stats["total_anchors"] = len(all_anchors)

    for anchor_ts in all_anchors:
        window_start = anchor_ts - context_length * dt
        window_end = anchor_ts + forecast_length * dt
        window_index = pd.date_range(
            window_start, window_end, freq=freq, inclusive="left"
        )

        window_df = df.reindex(window_index)[cols_to_get]

        # Interpolate short BG gaps using the shared gap handling module.
        # Uses all-or-nothing semantics: a gap is only filled if its entire
        # length fits within max_bg_gap_steps. This avoids V-shaped artifacts
        # from partial filling at large gap boundaries.
        if max_bg_gap_steps > 0 and window_df[target_col].isna().any():
            window_df = interpolate_small_gaps(
                window_df, max_gap_rows=max_bg_gap_steps, bg_col=target_col
            )
            if not window_df[target_col].isna().any():
                skip_stats["interpolated_episodes"] += 1

        # Skip if BG gaps remain after interpolation (gap too long)
        if window_df[target_col].isna().any():
            skip_stats["skipped_bg_nan"] += 1
            skip_stats["skipped_anchors"].append(anchor_ts)
            continue

        context_df = window_df.iloc[:context_length].copy()
        forecast_df = window_df.iloc[context_length:].copy()

        target_bg = forecast_df[target_col].to_numpy()

        # Extract future covariate arrays (values already computed by Hovorka model)
        future_covariates = {}
        for cov_col in available_covs:
            if cov_col in forecast_df.columns:
                future_covariates[cov_col] = forecast_df[cov_col].to_numpy()
            else:
                future_covariates[cov_col] = np.zeros(len(forecast_df))

        episodes.append(
            {
                "anchor": anchor_ts,
                "context_df": context_df,
                "target_bg": target_bg,
                "future_covariates": future_covariates,
            }
        )

    return episodes, skip_stats


def _anchor_timestamps(
    df: pd.DataFrame,
    anchor: Anchor,
    *,
    earliest: pd.Timestamp,
    latest: pd.Timestamp,
    dt: pd.Timedelta,
    freq: str,
    forecast_length: int,
) -> pd.DatetimeIndex:
    """Resolve the anchor spec to the concrete anchor timestamps on the grid."""
    if isinstance(anchor, MealRelativeAnchor):
        return _meal_relative_anchors(
            df,
            anchor,
            earliest=earliest,
            latest=latest,
            dt=dt,
            freq=freq,
            forecast_length=forecast_length,
        )

    # Wall-clock time-of-day, repeated daily within the valid range.
    offset = pd.Timedelta(
        hours=anchor.hour, minutes=anchor.minute, seconds=anchor.second
    )
    first = earliest.normalize() + offset
    if first < earliest:
        first += pd.Timedelta(days=1)
    last = latest.normalize() + offset
    if last > latest:
        last -= pd.Timedelta(days=1)
    if last < first:
        return pd.DatetimeIndex([])
    return pd.date_range(first, last, freq="D")


def _meal_relative_anchors(
    df: pd.DataFrame,
    anchor: MealRelativeAnchor,
    *,
    earliest: pd.Timestamp,
    latest: pd.Timestamp,
    dt: pd.Timedelta,
    freq: str,
    forecast_length: int,
) -> pd.DatetimeIndex:
    """One anchor per day, placed a fixed lead before that day's first meal.

    ``anchor = first_meal - forecast_length * dt - lead``, snapped to the grid so
    the episode window aligns with the regular sampling index. Days with no meal
    or whose anchor falls outside the valid range are skipped.
    """
    if anchor.carb_col not in df.columns:
        return pd.DatetimeIndex([])
    carbs = df[anchor.carb_col].fillna(0.0)
    meal_times = df.index[carbs > 0.0]

    anchors: list[pd.Timestamp] = []
    seen_days: set[Any] = set()
    horizon = forecast_length * dt
    for meal_ts in meal_times:  # df.index is sorted, so the first per day wins
        day = meal_ts.normalize()
        if day in seen_days:
            continue
        seen_days.add(day)
        anchor_ts = (meal_ts - horizon - anchor.lead).floor(freq)
        if earliest <= anchor_ts <= latest:
            anchors.append(anchor_ts)
    return pd.DatetimeIndex(sorted(anchors))


def build_patient_episodes(
    holdout_data: pd.DataFrame,
    patients: List[str],
    context_length: int,
    forecast_length: int,
    covariate_cols: Optional[List[str]] = None,
    anchor: Anchor = time(0, 0),
) -> Dict[str, List[Dict[str, Any]]]:
    """Build overnight episodes grouped by patient.

    Args:
        holdout_data: Combined holdout DataFrame (all patients).
        patients: Patient IDs to include.
        context_length: Number of context steps per episode.
        forecast_length: Number of forecast steps per episode.
        covariate_cols: Optional covariate columns to include.
        anchor: Episode anchor (wall-clock time or :class:`MealRelativeAnchor`);
            see :func:`build_overnight_episodes`.

    Returns:
        Dict mapping patient_id -> list of episode dicts (each with 'patient_id' added).
    """
    patient_col = get_patient_column(holdout_data)
    patient_frames = split_multipatient_dataframe(holdout_data, patient_col)
    episodes_by_patient: Dict[str, List[Dict[str, Any]]] = {}

    for pid in patients:
        pdf = patient_frames.get(pid)
        if pdf is None or pdf.empty:
            continue
        if "datetime" in pdf.columns:
            pdf = pdf.set_index(pd.to_datetime(pdf["datetime"]))
        episodes, _ = build_overnight_episodes(
            pdf,
            context_length,
            forecast_length,
            covariate_cols=covariate_cols,
            anchor=anchor,
        )
        valid = [
            {**ep, "patient_id": pid}
            for ep in episodes
            if len(ep["target_bg"]) >= forecast_length
        ]
        if valid:
            episodes_by_patient[pid] = valid

    return episodes_by_patient
