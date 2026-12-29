# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Gap handling utilities for continuous glucose monitoring time series data.

This module provides functions for detecting and handling temporal gaps in CGM data.
Gaps occur due to sensor outages, sensor changes, or other interruptions. Without
proper handling, sliding window approaches (e.g., TSFM's ForecastDFDataset) will
create training windows that silently span these gaps, corrupting the data.

Strategy (based on GlucoBench literature):
1. Absent rows: Put back on the time grid, so that every gap is seen
2. Small gaps (≤ threshold): Fill via linear interpolation
3. Large gaps (> threshold): Split into separate continuous segments
4. Short segments (< min length): Discard as unusable
5. Early stopping: Hold out the segments of a few participants

Each resulting segment is a continuous time series with no temporal gaps,
suitable for sliding window approaches.

Functions:
    build_training_data: All five steps. What every model's ``fit()`` trains on.
    list_windows: Fixed-stride windows over such series.
    segment_all_patients: Steps 2 to 4 for data that is already on a regular
        time grid, one frame per patient. MetaboNet's data preparation uses it.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .time_processing import get_most_common_time_interval

logger = logging.getLogger(__name__)

DEFAULT_IMPUTATION_THRESHOLD_MINS = 45
DEFAULT_MIN_SEGMENT_LENGTH = 608
DEFAULT_BG_COL = "bg_mM"
DEFAULT_FALLBACK_INTERVAL_MINS = 5
IMPUTATION_METHODS = ("linear",)


@dataclass(frozen=True)
class TrainingSeries:
    """Consecutive steps of one participant, with glucose at every step.

    Attributes:
        series_id: ``"<patient_id>_seg_<n>"``, where n counts the participant's
            stretches of glucose in order of time.
        patient_id: Whose glucose it is. A participant can have several series.
        frame: One row per step, indexed by time. Glucose is never missing; the
            other columns are as the loader gave them.
    """

    series_id: str
    patient_id: str
    frame: pd.DataFrame


@dataclass(frozen=True)
class TrainingData:
    """What a model trains on.

    Attributes:
        train: The series to learn from.
        early_stopping: The series of the participants held out while training.
        early_stopping_participants: Who was held out, including anyone without
            a series long enough for the model.
        filled_steps: Steps that got their glucose from the gap rule, over all
            participants.
        dropped_steps: Steps with glucose, recorded or filled, in stretches too
            short for the model, over all participants.
    """

    train: list[TrainingSeries]
    early_stopping: list[TrainingSeries]
    early_stopping_participants: list[str]
    filled_steps: int
    dropped_steps: int


def build_training_data(
    table: pd.DataFrame,
    *,
    min_length: int,
    imputation_threshold_mins: int = DEFAULT_IMPUTATION_THRESHOLD_MINS,
    imputation_method: str = "linear",
    early_stopping_participants: float = 0.1,
    early_stopping_seed: int = 42,
    interval_mins: int = 5,
    target_col: str = DEFAULT_BG_COL,
    patient_col: str = "patient_id",
    time_col: str = "datetime",
) -> TrainingData:
    """Turn a participant table into series without gaps.

    For each participant: put the rows on the full time grid, fill the gaps in
    glucose that are within the limit, split at the longer ones, and drop what
    is shorter than *min_length*. A row that is absent and a row without
    glucose are the same thing.

    Args:
        table: One row per participant and time, in any order. Time is a column
            or the index. Not modified.
        min_length: Fewest steps a series must have.
        imputation_threshold_mins: Longest gap to fill. 0 fills nothing.
        imputation_method: How to fill it. Only ``"linear"``.
        early_stopping_participants: Share of the participants to hold out, in
            [0, 1). Above 0 it is at least one of them, and at least one is
            left to learn from.
        early_stopping_seed: Which participants those are. The choice does not
            depend on *min_length*, so it is the same for every model.
        interval_mins: Minutes between two steps.
        target_col: Glucose column.
        patient_col: Participant column.
        time_col: Time column, or the name given to the time index.

    Raises:
        TypeError: If *table* is not a DataFrame.
        ValueError: If a setting is out of range, a column or value is missing,
            glucose is infinite, a participant has two rows at one time or a
            time off the grid, or no series is long enough.
    """
    if imputation_method not in IMPUTATION_METHODS:
        raise ValueError(
            f"imputation_method must be one of {IMPUTATION_METHODS}, "
            f"got {imputation_method!r}"
        )
    if imputation_threshold_mins < 0:
        raise ValueError(
            f"imputation_threshold_mins must be 0 or more, "
            f"got {imputation_threshold_mins}"
        )
    if not 0 <= early_stopping_participants < 1:
        raise ValueError(
            f"early_stopping_participants must be at least 0 and below 1, "
            f"got {early_stopping_participants}"
        )
    if interval_mins <= 0:
        raise ValueError(f"interval_mins must be positive, got {interval_mins}")

    rows = _rows_by_time(table, target_col, patient_col, time_col)

    series: list[TrainingSeries] = []
    participants: list[str] = []
    longest = filled = dropped = 0
    for patient_id, patient_rows in rows.groupby(patient_col):
        patient_id = str(patient_id)
        participants.append(patient_id)
        frame = _on_the_full_grid(
            patient_rows.drop(columns=patient_col), patient_id, interval_mins
        )
        frame = interpolate_small_gaps(
            frame, imputation_threshold_mins // interval_mins, target_col
        )
        has_glucose = frame[target_col].notna().to_numpy()
        filled += int(has_glucose.sum() - patient_rows[target_col].notna().sum())
        stretches = _true_runs(has_glucose)
        for number, (start, end, length) in enumerate(stretches):
            longest = max(longest, length)
            if length >= min_length:
                series.append(
                    TrainingSeries(
                        series_id=f"{patient_id}_seg_{number}",
                        patient_id=patient_id,
                        frame=frame.iloc[start:end],
                    )
                )
            else:
                dropped += length
    if not series:
        raise ValueError(
            f"No series is long enough to train on: the longest has {longest} "
            f"steps of {interval_mins} minutes and the model needs {min_length}."
        )

    held_out = _choose_participants(
        participants, early_stopping_participants, early_stopping_seed
    )
    train = [s for s in series if s.patient_id not in held_out]
    early_stopping = [s for s in series if s.patient_id in held_out]
    if not train:
        raise ValueError(
            f"Every series of {min_length} steps or more belongs to a participant "
            f"held out for early stopping ({', '.join(held_out)}). Set "
            f"early_stopping_participants to 0, or change early_stopping_seed."
        )
    if held_out and not early_stopping:
        logger.warning(
            "None of the participants held out for early stopping (%s) has a "
            "series of %d steps. The model trains without early stopping.",
            ", ".join(held_out),
            min_length,
        )
    return TrainingData(train, early_stopping, held_out, filled, dropped)


def _rows_by_time(
    table: pd.DataFrame, target_col: str, patient_col: str, time_col: str
) -> pd.DataFrame:
    """A copy of *table*, indexed and sorted by time, with the needed columns checked.

    Participants are named by text, so that how a source stores an id changes
    neither the order of the series nor who is held out.
    """
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"Training data must be a pandas DataFrame with one row per participant "
            f"and time, got {type(table).__name__}"
        )
    if time_col in table.columns:
        rows = table.set_index(time_col)
    elif isinstance(table.index, pd.DatetimeIndex):
        rows = table.rename_axis(index=time_col)
    else:
        raise ValueError(
            f"Training data has no '{time_col}' column and no time index. "
            f"Available columns: {list(table.columns)}"
        )
    absent = [c for c in (patient_col, target_col) if c not in rows.columns]
    if absent:
        raise ValueError(
            f"Training data has no {absent} column. "
            f"Available columns: {list(table.columns)}"
        )
    if rows.empty:
        raise ValueError("Training data has no rows")
    for name, empty in (
        (patient_col, rows[patient_col].isna().sum()),
        (time_col, rows.index.isna().sum()),
    ):
        if empty:
            raise ValueError(
                f"Training data has {empty} row(s) without a value in '{name}'"
            )
    rows.index = pd.DatetimeIndex(rows.index, name=time_col)
    # Plain floats: a nullable column cannot be interpolated in every pandas.
    rows[target_col] = rows[target_col].astype("float64")
    infinite = np.isinf(rows[target_col].to_numpy()).sum()
    if infinite:
        raise ValueError(
            f"Training data has {infinite} row(s) with an infinite value in "
            f"'{target_col}'"
        )
    numbers, ids = pd.factorize(rows[patient_col])
    names = np.array([_participant_name(i) for i in ids], dtype=object)
    rows[patient_col] = names[numbers]
    return rows.sort_index(kind="stable")


def _participant_name(patient_id: object) -> str:
    """Some sources read participant 7 as 7.0."""
    if isinstance(patient_id, (float, np.floating)) and patient_id.is_integer():
        return str(int(patient_id))
    return str(patient_id)


def _on_the_full_grid(
    frame: pd.DataFrame, patient_id: str, interval_mins: int
) -> pd.DataFrame:
    """One row per step from the first to the last, with empty rows where none was."""
    times = frame.index
    if times.has_duplicates:
        again = times[times.duplicated()][0]
        raise ValueError(f"Participant '{patient_id}' has two rows at {again}")
    off_grid = (times - times[0]) % pd.Timedelta(minutes=interval_mins) != pd.Timedelta(
        0
    )
    if off_grid.any():
        raise ValueError(
            f"Participant '{patient_id}' has {int(off_grid.sum())} row(s) off the "
            f"{interval_mins}-minute grid that starts at {times[0]}, the first at "
            f"{times[off_grid][0]}"
        )
    grid = pd.date_range(
        times[0], times[-1], freq=f"{interval_mins}min", name=times.name
    )
    return frame if len(grid) == len(frame) else frame.reindex(grid)


def _choose_participants(participants: list[str], share: float, seed: int) -> list[str]:
    """The participants to hold out: at least one, and never all of them."""
    if share == 0 or len(participants) < 2:
        return []
    ordered = sorted(participants)
    count = min(max(1, round(len(ordered) * share)), len(ordered) - 1)
    chosen = np.random.default_rng(seed).choice(len(ordered), count, replace=False)
    return [ordered[i] for i in sorted(chosen)]


def list_windows(
    lengths: Sequence[int],
    window: int,
    stride: int,
    max_windows: int | None = None,
    seed: int = 0,
) -> list[tuple[int, int]]:
    """Where to cut windows of *window* steps, every *stride* steps.

    Args:
        lengths: Number of steps in each series.
        window: Steps in a window.
        stride: Steps between the starts of two windows of one series.
        max_windows: Use only this many, drawn at random from all series.
        seed: Seed for that draw.

    Returns:
        ``(series number, first step)`` of each window, in order.
    """
    windows = [
        (number, start)
        for number, length in enumerate(lengths)
        for start in range(0, length - window + 1, stride)
    ]
    if max_windows is None or max_windows >= len(windows):
        return windows
    chosen = np.random.default_rng(seed).choice(
        len(windows), max_windows, replace=False
    )
    return [windows[i] for i in sorted(chosen)]


@dataclass
class GapStats:
    """Statistics from gap handling for a single patient."""

    patient_id: str
    total_rows_original: int = 0
    total_nan_before: int = 0
    total_nan_after_interp: int = 0
    num_gaps_interpolated: int = 0
    num_gaps_segmented: int = 0
    num_segments_created: int = 0
    num_segments_discarded: int = 0
    rows_retained: int = 0
    rows_discarded: int = 0
    detected_interval_mins: int = 0


def segment_all_patients(
    patients_data: dict[str, pd.DataFrame],
    imputation_threshold_mins: int = DEFAULT_IMPUTATION_THRESHOLD_MINS,
    min_segment_length: int = DEFAULT_MIN_SEGMENT_LENGTH,
    bg_col: str = DEFAULT_BG_COL,
    expected_interval_mins: int | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Segment multi-patient data at large temporal gaps.

    Assumes data is already on a regular time grid (data loader's responsibility).

    Pipeline per patient:
    1. Detect the sampling interval (auto-detect or use expected_interval_mins)
    2. Interpolate small gaps (consecutive NaN runs ≤ imputation_threshold_mins)
    3. Segment at remaining large gaps (> imputation_threshold_mins)
    4. Discard segments shorter than min_segment_length

    Args:
        patients_data: Dict mapping patient_id -> DataFrame with DatetimeIndex.
            Data must be on a regular time grid.
        imputation_threshold_mins: Gaps up to this duration (in minutes) are
            linearly interpolated. Gaps exceeding this trigger segmentation.
            Default 45 (per GlucoBench / CGM imputation literature).
        min_segment_length: Minimum number of rows for a segment to be kept.
            Segments shorter than this are discarded. Default 608
            (context_length=512 + prediction_length=96).
        bg_col: Name of the blood glucose column used for gap detection.
            Default "bg_mM".
        expected_interval_mins: Expected sampling interval in minutes.
            If None, auto-detected per patient via mode of time diffs.

    Returns:
        Dict mapping segment_id -> DataFrame with DatetimeIndex.
        Segment IDs are formatted as "{patient_id}_seg_{n}" where n
        is a zero-based counter per patient.
    """
    if not patients_data:
        logger.warning("Empty input: no patients to process")
        return {}

    logger.info(
        "Starting gap handling for %d patients (threshold=%d min, min_length=%d)",
        len(patients_data),
        imputation_threshold_mins,
        min_segment_length,
    )

    all_segments: dict[str, pd.DataFrame] = {}
    all_stats: list[GapStats] = []

    for patient_id, patient_df in patients_data.items():
        segments, stats = _segment_single_patient(
            patient_id=patient_id,
            patient_df=patient_df,
            imputation_threshold_mins=imputation_threshold_mins,
            min_segment_length=min_segment_length,
            bg_col=bg_col,
            expected_interval_mins=expected_interval_mins,
        )
        all_segments.update(segments)
        all_stats.append(stats)

        logger.debug(
            "Patient %s: %d segments created, %d discarded "
            "(%d rows retained, %d discarded)",
            patient_id,
            stats.num_segments_created,
            stats.num_segments_discarded,
            stats.rows_retained,
            stats.rows_discarded,
        )

        if stats.num_segments_created == 0:
            logger.warning(
                "Patient %s: 0 segments created (all data discarded)", patient_id
            )

    # Summary stats
    total_original = sum(s.total_rows_original for s in all_stats)
    total_retained = sum(s.rows_retained for s in all_stats)
    total_discarded_segs = sum(s.num_segments_discarded for s in all_stats)
    patients_with_no_segs = sum(1 for s in all_stats if s.num_segments_created == 0)

    pct_retained = (total_retained / total_original * 100) if total_original > 0 else 0

    logger.info(
        "Gap handling complete: %d patients -> %d segments",
        len(patients_data),
        len(all_segments),
    )
    logger.info(
        "  Rows retained: %d / %d (%.1f%%)",
        total_retained,
        total_original,
        pct_retained,
    )
    logger.info("  Segments discarded (too short): %d", total_discarded_segs)
    if patients_with_no_segs > 0:
        logger.warning(
            "  Patients with 0 segments (fully discarded): %d", patients_with_no_segs
        )

    return all_segments


def _segment_single_patient(
    patient_id: str,
    patient_df: pd.DataFrame,
    imputation_threshold_mins: int,
    min_segment_length: int,
    bg_col: str,
    expected_interval_mins: int | None,
) -> tuple[dict[str, pd.DataFrame], GapStats]:
    """Full gap-handling pipeline for a single patient."""
    stats = GapStats(patient_id=patient_id)

    # Validate input
    if not isinstance(patient_df.index, pd.DatetimeIndex):
        raise ValueError(
            f"Patient {patient_id}: DataFrame must have DatetimeIndex, "
            f"got {type(patient_df.index).__name__}"
        )

    if bg_col not in patient_df.columns:
        raise ValueError(
            f"Patient {patient_id}: missing required column '{bg_col}'. "
            f"Available columns: {list(patient_df.columns)}"
        )

    df = patient_df.sort_index().copy()
    stats.total_rows_original = len(df)

    if len(df) == 0:
        return {}, stats

    # Detect sampling interval (to convert minutes threshold to row count)
    interval_mins = expected_interval_mins or _detect_interval(df)
    stats.detected_interval_mins = interval_mins

    # Count NaN before interpolation
    stats.total_nan_before = int(df[bg_col].isna().sum())

    # Step 1: Interpolate small gaps
    max_gap_rows = imputation_threshold_mins // interval_mins
    nan_runs_before = _find_nan_runs(df[bg_col])
    df = interpolate_small_gaps(df, max_gap_rows, bg_col)

    # Count NaN after interpolation and compute gap stats
    stats.total_nan_after_interp = int(df[bg_col].isna().sum())
    nan_runs_after = _find_nan_runs(df[bg_col])
    stats.num_gaps_interpolated = len(nan_runs_before) - len(nan_runs_after)
    stats.num_gaps_segmented = len(nan_runs_after)

    # Step 2: Segment at remaining gaps
    segments, num_discarded = _segment_at_remaining_gaps(
        df, patient_id, bg_col, min_segment_length
    )

    stats.num_segments_created = len(segments)
    stats.num_segments_discarded = num_discarded
    stats.rows_retained = sum(len(seg) for seg in segments.values())
    stats.rows_discarded = stats.total_rows_original - stats.rows_retained

    return segments, stats


def _detect_interval(df: pd.DataFrame) -> int:
    """
    Detect the most common sampling interval from a DatetimeIndex.

    Uses the existing get_most_common_time_interval utility. Falls back
    to 5 minutes if detection fails.
    """
    if len(df) < 2:
        return DEFAULT_FALLBACK_INTERVAL_MINS

    try:
        interval = get_most_common_time_interval(df)
        if interval > 0:
            return interval
    except (ValueError, IndexError) as exc:
        logger.warning(
            "Failed to detect sampling interval for DataFrame with %d rows; "
            "falling back to %d minutes. Error: %s",
            len(df),
            DEFAULT_FALLBACK_INTERVAL_MINS,
            exc,
        )

    return DEFAULT_FALLBACK_INTERVAL_MINS


def _find_nan_runs(series: pd.Series) -> list[tuple[int, int, int]]:
    """
    Find all runs of consecutive NaN values in a Series.

    Args:
        series: Pandas Series to scan for NaN runs.

    Returns:
        List of (start_idx, end_idx_exclusive, run_length) tuples.

    Example::

        >>> _find_nan_runs(pd.Series([1.0, np.nan, np.nan, np.nan, 5.0, np.nan, 7.0]))
        [(1, 4, 3), (5, 6, 1)]
    """
    return _true_runs(series.isna().to_numpy())


def _true_runs(mask: np.ndarray) -> list[tuple[int, int, int]]:
    """``(start, end_exclusive, length)`` of each run of True in a boolean array."""
    if not mask.any():
        return []

    # Compare each position with the one before it to find where
    # blocks of True begin and end, without looping in Python.
    #
    # Example: values = [1, NaN, NaN, NaN, 5]
    #          mask   = [F,  T,   T,   T,  F]
    #
    # Problem: if a block starts at index 0 or ends at the last
    # index, there's no neighbor to compare against.  Padding with
    # False on both sides guarantees every block has a boundary:
    #          padded = [F, F, T, T, T, F, F]
    #
    # Now slide two adjacent windows across padded:
    #   padded[:-1] = [F, F, T, T, T, F]   (left neighbor)
    #   padded[1:]  = [F, T, T, T, F, F]   (current position)
    #
    # A block STARTS where we go from F → T:
    #   current=T AND left=F  →  padded[1:] & ~padded[:-1]
    #   = [F, T, F, F, F, F]  →  start at index 1
    #
    # A block ENDS where we go from T → F:
    #   current=F AND left=T  →  ~padded[1:] & padded[:-1]
    #   = [F, F, F, F, T, F]  →  end at index 4 (exclusive)
    #
    # Length = end - start = 4 - 1 = 3 ✓
    padded = np.concatenate(([False], mask, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]
    lengths = ends - starts

    return [(int(s), int(e), int(n)) for s, e, n in zip(starts, ends, lengths)]


def interpolate_small_gaps(
    df: pd.DataFrame,
    max_gap_rows: int,
    bg_col: str = DEFAULT_BG_COL,
) -> pd.DataFrame:
    """
    Linearly interpolate NaN runs that are <= max_gap_rows long (all-or-nothing).

    Only the blood glucose column is interpolated. Other numeric columns
    (e.g., bolus, food, steps) are left untouched — linear interpolation
    would create fractional values that are physiologically meaningless.

    Why not pd.interpolate(limit=N)?

    pandas' limit parameter caps how many consecutive NaNs are filled
    per fill direction, not per gap. With limit_direction='both',
    a 20-NaN gap and limit=11 gets fully filled (11 from the left +
    11 from the right overlap in the middle). There is no native pandas
    option for "measure the total gap length first, then decide whether
    to fill." This function provides that all-or-nothing semantic:
    gaps longer than max_gap_rows are left completely untouched.

    Gap boundaries are detected via numpy edge-detection in
    _find_nan_runs (see its docstring for a step-by-step walkthrough);
    we only loop over detected runs to build the large-gap mask.

    Args:
        df: DataFrame (on regular grid) possibly containing NaN runs.
        max_gap_rows: Maximum consecutive NaN count to interpolate.
            Gaps with more NaN than this are left as-is.
        bg_col: Blood glucose column to interpolate. Only this column
            is modified; all other columns are preserved as-is.

    Returns:
        DataFrame with small BG gaps filled by linear interpolation.
    """
    if max_gap_rows <= 0 or bg_col not in df.columns:
        return df

    s = df[bg_col]

    if not s.isna().any():
        return df

    df = df.copy()
    s = df[bg_col]

    # Reuse _find_nan_runs for NaN block detection (single source of truth).
    nan_runs = _find_nan_runs(s)

    # Build mask of large gaps (length > threshold) that must stay NaN.
    large_gap_mask = np.zeros(len(df), dtype=bool)
    for start, end, length in nan_runs:
        if length > max_gap_rows:
            large_gap_mask[start:end] = True

    # Interpolate all internal NaN, then restore large gaps.
    # limit_area="inside" = only fill NaN between two valid values;
    # leading/trailing NaN with no anchor on one side stay untouched.
    interpolated = s.interpolate(method="linear", limit_area="inside")
    # Assign through the Series (not the underlying `.values` buffer, which
    # NumPy 2.x exposes as read-only) so large gaps are restored to NaN.
    interpolated[large_gap_mask] = np.nan

    df[bg_col] = interpolated

    return df


def _segment_at_remaining_gaps(
    df: pd.DataFrame,
    patient_id: str,
    bg_col: str,
    min_segment_length: int,
) -> tuple[dict[str, pd.DataFrame], int]:
    """
    Split a DataFrame into continuous segments at remaining NaN boundaries.

    After interpolation, remaining NaN values in bg_col indicate gaps that
    exceeded the interpolation threshold. This function splits the data at
    those boundaries.

    Args:
        df: DataFrame with potential NaN gaps in bg_col.
        patient_id: Patient ID for constructing segment keys.
        bg_col: Column to check for NaN gaps.
        min_segment_length: Minimum rows to keep a segment.

    Returns:
        Tuple of (segments dict, count of discarded segments).
    """
    is_nan = df[bg_col].isna()

    if not is_nan.any():
        # No gaps - single segment
        if len(df) >= min_segment_length:
            return {f"{patient_id}_seg_0": df}, 0
        return {}, 1

    # Assign segment IDs: increment at each NaN-to-data transition
    # Non-NaN rows get grouped together between NaN boundaries
    group_ids = is_nan.ne(is_nan.shift()).cumsum()

    segments: dict[str, pd.DataFrame] = {}
    num_discarded = 0
    seg_counter = 0

    for group_id, group_df in df.groupby(group_ids):
        # Skip NaN groups (gap markers)
        if group_df[bg_col].isna().all():
            continue

        # Drop any stray NaN rows at edges
        group_df = group_df.dropna(subset=[bg_col])

        if len(group_df) < min_segment_length:
            num_discarded += 1
            continue

        segment_key = f"{patient_id}_seg_{seg_counter}"
        segments[segment_key] = group_df
        seg_counter += 1

    return segments, num_discarded
