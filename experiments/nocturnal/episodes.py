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

import logging
from dataclasses import dataclass
from datetime import time, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.data.preprocessing.data_splitting import split_multipatient_dataframe
from src.data.preprocessing.gap_handling import (
    DEFAULT_IMPUTATION_THRESHOLD_MINS,
    interpolate_small_gaps,
)
from src.data.utils import get_patient_column
from src.evaluation.episode_builders import SAMPLING_INTERVAL_MINUTES

log = logging.getLogger(__name__)

#: Window for the least-squares glucose trend at forecast start.
CONTEXT_ROC_WINDOW_MINUTES = 30


def context_state(
    context_bg: Optional[np.ndarray],
    interval_mins: int,
    window_mins: int = CONTEXT_ROC_WINDOW_MINUTES,
) -> tuple[float, float]:
    """Glucose level and trend at forecast start, in the stored glucose unit.

    Returns ``(last_bg, roc)``: the last context reading and the least-squares
    slope (unit per minute) over the final ``window_mins`` of context. ``roc``
    is ``NaN`` unless that window lies on the sampling grid and all of its
    readings are present and finite; ``last_bg`` is ``NaN`` when the last
    reading is missing.
    """
    if context_bg is None or len(context_bg) == 0:
        return float("nan"), float("nan")
    values = np.asarray(context_bg, dtype=np.float64)
    last_bg = float(values[-1]) if np.isfinite(values[-1]) else float("nan")
    if interval_mins <= 0 or window_mins % interval_mins:
        return last_bg, float("nan")
    steps = window_mins // interval_mins
    if steps < 1 or values.size < steps + 1:
        return last_bg, float("nan")
    tail = values[-(steps + 1) :]
    if not np.isfinite(tail).all():
        return last_bg, float("nan")
    minutes = np.arange(steps + 1, dtype=np.float64) * interval_mins
    centred = minutes - minutes.mean()
    roc = float(np.dot(centred, tail - tail.mean()) / np.dot(centred, centred))
    return last_bg, roc


@dataclass(frozen=True)
class MealRelativeAnchor:
    """Anchor each day's episode a fixed lead before that day's first *meal*.

    The forecast window ends ``lead`` before the meal, so the anchor (the
    context/forecast boundary) is ``first_meal - forecast_horizon - lead``. With,
    for example, an 8 h forecast horizon and a 30 min lead, the episode is the 8 h
    window ending 30 min before breakfast (it starts 8.5 h before the meal); the
    actual horizon is whatever ``forecast_length`` the caller uses.

    "First meal" is detected robustly for T1D data: it is the first carb event
    that falls inside a breakfast ``window``, is at least ``min_meal_carbs`` grams
    (so small rescue/correction sugars are ignored), is **not** eaten at/just
    after a low BG (``exclude_hypo_bg`` — rescues treat the very event we forecast,
    so including them would be leaky), optionally has an accompanying meal bolus
    (``require_bolus``), and follows at least ``min_fast`` without another meal.
    Days with no such meal (e.g. skipped breakfast) are skipped — so meal-relative
    anchoring is an honest *subset* sensitivity check alongside the wall-clock
    sweep, not a replacement for it.

    Attributes:
        lead: Gap between the end of the forecast window and the meal.
        carb_col: Per-step carbohydrate-intake column (grams).
        window: ``(start, end)`` local time-of-day window a meal must fall in.
        min_fast: Minimum time without another meal required before the meal.
        min_meal_carbs: Grams below which a carb event is treated as a rescue,
            not a meal.
        exclude_hypo_bg: Drop carb events eaten at/just after a low BG (rescues).
        bg_col: BG column for the hypo check; defaults to the builder's
            ``target_col`` when ``None``, and overrides it when set.
        hypo_threshold: BG (mmol/L) at/below which a carb event is a likely rescue.
        hypo_lookback: Also exclude if BG was below ``hypo_threshold`` this recently
            before the carb.
        require_bolus: Require a meal bolus near the carb (meals are bolused,
            rescues are not). No-op (with a warning) if ``insulin_col`` is absent.
        insulin_col: Insulin-dose column (may include basal, hence ``min_bolus``).
        min_bolus: Units within ``bolus_window`` needed to count as a meal bolus.
        bolus_window: Half-window around the carb searched for a bolus.
    """

    lead: timedelta = timedelta(minutes=30)
    carb_col: str = "carbohydrate_g"
    window: Tuple[time, time] = (time(4, 0), time(11, 0))
    min_fast: timedelta = timedelta(hours=5)
    min_meal_carbs: float = 20.0
    exclude_hypo_bg: bool = True
    bg_col: Optional[str] = None
    hypo_threshold: float = 4.5
    hypo_lookback: timedelta = timedelta(minutes=30)
    require_bolus: bool = False
    insulin_col: str = "dose_units"
    min_bolus: float = 1.0
    bolus_window: timedelta = timedelta(minutes=30)

    def __post_init__(self) -> None:
        if self.window[0] >= self.window[1]:
            raise ValueError(
                f"window start {self.window[0]} must be before end {self.window[1]}"
            )
        if self.min_meal_carbs < 0:
            raise ValueError(f"min_meal_carbs must be >= 0, got {self.min_meal_carbs}")
        if self.min_bolus < 0:
            raise ValueError(f"min_bolus must be >= 0, got {self.min_bolus}")
        for name in ("lead", "min_fast", "hypo_lookback", "bolus_window"):
            if getattr(self, name) < timedelta(0):
                raise ValueError(f"{name} must be non-negative")


#: An episode anchor: a wall-clock time-of-day or a meal-relative spec.
Anchor = Union[time, MealRelativeAnchor]


@dataclass(frozen=True)
class SleepEvidenceConfig:
    """How to flag an overnight episode as a "quiet" (likely-sleep) night.

    A quiet night has **no insulin bolus** in the forecast horizon: meals and
    corrections are bolused (awake behaviour), whereas rescue carbs that treat a
    (looming) hypo are not — so a hypo-rescue night still counts as quiet, which
    is the point (those nights are part of the scenario, not evidence of being
    awake). The bolus is detected as a **peak single-step dose** since basal is a
    thin per-step drip rolled into ``dose_units`` for pump therapy.

    Attributes:
        insulin_col: Insulin-dose column.
        bolus_threshold: Peak single-step dose (units) for a step to count as a
            bolus. The default ``1.0`` U is a deliberate floor: a meal bolus or a
            correction is typically a few units, so ``1.0`` U cleanly separates a
            real bolus spike from both basal drip and sub-unit micro-dosing noise.
            Lower it (e.g. ``0.5``) to treat small corrections as awake behaviour,
            or raise it to require a clearly meal-sized bolus.
        carb_col: Carbohydrate column (only used when ``max_horizon_carbs`` is set).
        max_horizon_carbs: If set, a night whose un-bolused horizon carbohydrates
            sum to at least this is also treated as not-quiet (a large un-bolused
            meal). ``None`` (default) keeps rescue-carb nights quiet regardless of
            carb amount.
    """

    insulin_col: str = "dose_units"
    bolus_threshold: float = 1.0
    carb_col: str = "carbohydrate_g"
    max_horizon_carbs: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.insulin_col:
            raise ValueError("insulin_col must be a non-empty column name")
        if self.bolus_threshold <= 0:
            raise ValueError(
                f"bolus_threshold must be > 0, got {self.bolus_threshold} "
                "(a non-positive threshold marks every horizon as containing a bolus)"
            )
        if self.max_horizon_carbs is not None:
            if not self.carb_col:
                raise ValueError(
                    "carb_col must be a non-empty column name when "
                    "max_horizon_carbs is set"
                )
            if self.max_horizon_carbs <= 0:
                raise ValueError(
                    f"max_horizon_carbs must be > 0 when set, got "
                    f"{self.max_horizon_carbs}"
                )


def _has_bolus(doses: Any, threshold: float) -> bool:
    """``True`` if any single step reaches a bolus-sized dose.

    Uses the **peak** single-step dose, not the window sum: a meal/correction bolus
    is a spike, while basal (rolled into ``dose_units`` for pump therapy) is a thin
    per-step drip whose sum could masquerade as a bolus. ``MealRelativeAnchor``'s
    ``require_bolus`` filter uses the same peak-not-sum principle (with a rolling
    window, since it scores every candidate anchor rather than one horizon).
    """
    doses = doses.fillna(0.0)
    return bool(len(doses)) and float(doses.max()) >= threshold


def _quiet_night(forecast_window: pd.DataFrame, config: SleepEvidenceConfig) -> bool:
    """``True`` when the forecast horizon shows no awake insulin/meal behaviour."""
    if config.insulin_col in forecast_window.columns and _has_bolus(
        forecast_window[config.insulin_col], config.bolus_threshold
    ):
        return False
    if (
        config.max_horizon_carbs is not None
        and config.carb_col in forecast_window.columns
    ):
        carbs = forecast_window[config.carb_col].fillna(0.0)
        if float(carbs.sum()) >= config.max_horizon_carbs:
            return False
    return True


def parse_anchor(spec: str) -> Anchor:
    """Parse an anchor spec string (e.g. a CLI value) into an :data:`Anchor`.

    ``"meal"`` -> a default :class:`MealRelativeAnchor`; ``"HH:MM"`` -> a
    wall-clock :class:`datetime.time`. Raises ``ValueError`` on anything else.
    """
    s = spec.strip().lower()
    if s == "meal":
        return MealRelativeAnchor()
    try:
        hh, mm = s.split(":")
        return time(int(hh), int(mm))
    except (ValueError, TypeError):
        raise ValueError(f"invalid anchor {spec!r}; use 'HH:MM' or 'meal'") from None


def anchor_label(anchor: Anchor) -> str:
    """Short, filesystem-safe label for an anchor (e.g. ``"2230"`` or ``"meal"``)."""
    if isinstance(anchor, MealRelativeAnchor):
        return "meal"
    return f"{anchor.hour:02d}{anchor.minute:02d}"


def build_overnight_episodes(
    patient_df: pd.DataFrame,
    context_length: int,
    forecast_length: int,
    target_col: str = "bg_mM",
    covariate_cols: Optional[List[str]] = None,
    interval_mins: int = SAMPLING_INTERVAL_MINUTES,
    imputation_threshold_mins: int = DEFAULT_IMPUTATION_THRESHOLD_MINS,
    anchor: Anchor = time(0, 0),
    sleep_evidence: Optional[SleepEvidenceConfig] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build overnight-anchored episodes for nocturnal forecasting evaluation.

    Extracts context windows ending at the anchor with covariate values
    (e.g., IOB, COB) for both context and forecast horizon.

    A night is an episode when its glucose is complete after short gaps are
    filled with a straight line, and its last context step is a reading. Without
    that reading the gap spans the forecast start, and its filled values would
    lean towards a reading the model must not know. A gap inside the forecast is
    filled up to the same limit and scored like readings.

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
        imputation_threshold_mins: Longest gap in BG to fill, as in ``fit()``. A
            night with a longer one is skipped. 0 fills nothing.

    Returns:
        Tuple of (episodes, skip_stats):
            - episodes: List of episode dicts. Empty if no valid windows exist.
            - skip_stats: Dict with keys:
                - total_anchors: Total midnight anchors considered
                - skipped_bg_nan: Count skipped due to a gap in BG that is too
                  long, or that reaches the edge of the window
                - skipped_start_gap: Count skipped only because the last context
                  step has no reading
                - interpolated_episodes: Count of episodes where gaps were filled
                - skipped_anchors: List of skipped anchor timestamps

    Note:
        Covariate availability is determined at the patient level — a covariate
        is "available" if it has ANY non-NaN values for this patient. Zero values
        (e.g., COB=0 when patient didn't eat) are valid data, not missing data.
        Episodes are only skipped when BG values are missing (required for eval).
    """
    if imputation_threshold_mins < 0:
        raise ValueError(
            f"imputation_threshold_mins must be 0 or more, "
            f"got {imputation_threshold_mins}"
        )
    max_gap_rows = imputation_threshold_mins // interval_mins
    skip_stats = {
        "total_anchors": 0,
        "skipped_bg_nan": 0,
        "skipped_start_gap": 0,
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
        target_col=target_col,
    )
    skip_stats["total_anchors"] = len(all_anchors)

    # When sleep evidence is requested but the insulin column is absent, we cannot
    # tell a quiet night from an awake one, so quiet_night is left undefined (None)
    # rather than defaulting to "quiet" — a single warning avoids per-episode spam.
    sleep_insulin_available = (
        sleep_evidence is not None and sleep_evidence.insulin_col in df.columns
    )
    if sleep_evidence is not None and not sleep_insulin_available:
        log.warning(
            "sleep_evidence requested but insulin column %r is absent; "
            "quiet_night will be undefined (None) for these episodes",
            sleep_evidence.insulin_col,
        )

    for anchor_ts in all_anchors:
        window_start = anchor_ts - context_length * dt
        window_end = anchor_ts + forecast_length * dt
        window_index = pd.date_range(
            window_start, window_end, freq=freq, inclusive="left"
        )

        full_window = df.reindex(window_index)
        window_df = full_window[cols_to_get]

        # A gap is filled whole or not at all, as in fit().
        recorded = window_df[target_col].notna().to_numpy()
        window_df = interpolate_small_gaps(window_df, max_gap_rows, target_col)
        skipped_for = None
        if window_df[target_col].isna().any():
            skipped_for = "skipped_bg_nan"
        elif not recorded[context_length - 1]:
            skipped_for = "skipped_start_gap"
        if skipped_for:
            skip_stats[skipped_for] += 1
            skip_stats["skipped_anchors"].append(anchor_ts)
            continue
        if not recorded.all():
            skip_stats["interpolated_episodes"] += 1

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

        episode = {
            "anchor": anchor_ts,
            "context_df": context_df,
            "target_bg": target_bg,
            "future_covariates": future_covariates,
        }
        if sleep_evidence is not None:
            episode["quiet_night"] = (
                _quiet_night(full_window.iloc[context_length:], sleep_evidence)
                if sleep_insulin_available
                else None
            )
        episodes.append(episode)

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
    target_col: str,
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
            target_col=target_col,
        )

    # Wall-clock time-of-day, repeated daily within the valid range. The anchor is
    # snapped to the sampling grid so an un-aligned time (e.g. 00:02 with 5-min
    # sampling) can't land the window off-grid and silently yield empty episodes.
    offset = pd.Timedelta(
        hours=anchor.hour, minutes=anchor.minute, seconds=anchor.second
    )
    first = (earliest.normalize() + offset).floor(freq)
    if first < earliest:
        first += pd.Timedelta(days=1)
    last = (latest.normalize() + offset).floor(freq)
    if last > latest:
        last -= pd.Timedelta(days=1)
    if last < first:
        return pd.DatetimeIndex([])
    return pd.date_range(first, last, freq="D")


def _meal_mask(
    df: pd.DataFrame, anchor: MealRelativeAnchor, dt: pd.Timedelta, target_col: str
) -> np.ndarray:
    """Boolean mask of timestamps that count as a genuine *meal* (not a rescue).

    A meal is a carb event of at least ``min_meal_carbs`` grams that is not eaten
    at/just after a low BG and (optionally) is accompanied by a meal bolus. A carb
    event with a missing BG is treated as non-hypo (not excluded) — conservative,
    since we can't confirm it was a rescue.
    """
    carbs = df[anchor.carb_col].fillna(0.0).to_numpy()
    mask = carbs >= anchor.min_meal_carbs

    bg_col = anchor.bg_col or target_col
    if anchor.exclude_hypo_bg and bg_col in df.columns:
        bg = df[bg_col]
        hypo_now = (bg <= anchor.hypo_threshold).to_numpy()
        # +1 so the rolling window spans the full lookback (a window of N steps
        # covers N-1 steps of history before the current point).
        lookback_steps = int(anchor.hypo_lookback / dt) + 1
        recent_min = bg.rolling(window=lookback_steps, min_periods=1).min()
        hypo_recent = (recent_min <= anchor.hypo_threshold).to_numpy()
        mask = mask & ~(hypo_now | hypo_recent)

    if anchor.require_bolus:
        if anchor.insulin_col in df.columns:
            doses = df[anchor.insulin_col].fillna(0.0)
            bolus_steps = max(1, int(anchor.bolus_window / dt))
            # Use the peak single-step dose (not the sum): a meal bolus is a spike,
            # while basal — which is rolled into dose_units for pump therapy — is a
            # thin per-step drip whose sum over the window could masquerade as a
            # bolus. The peak separates the two. (``SleepEvidenceConfig`` /
            # ``_has_bolus`` apply the same peak-not-sum principle to the horizon.)
            peak = doses.rolling(
                window=2 * bolus_steps + 1, center=True, min_periods=1
            ).max()
            mask = mask & (peak.to_numpy() >= anchor.min_bolus)
        else:
            log.warning(
                "MealRelativeAnchor.require_bolus set but column %r is absent; "
                "skipping the bolus filter",
                anchor.insulin_col,
            )

    return mask


def _meal_relative_anchors(
    df: pd.DataFrame,
    anchor: MealRelativeAnchor,
    *,
    earliest: pd.Timestamp,
    latest: pd.Timestamp,
    dt: pd.Timedelta,
    freq: str,
    forecast_length: int,
    target_col: str,
) -> pd.DatetimeIndex:
    """One anchor per day, placed ``lead`` before that day's first qualifying meal.

    ``anchor = first_meal - forecast_length * dt - lead``, snapped to the grid.
    Only the **first** in-window meal of each day is considered: it must follow at
    least ``min_fast`` without another meal, otherwise that day is skipped (a day
    whose first meal isn't post-overnight-fast is treated as ambiguous rather than
    falling back to a later meal). Days without such a meal are skipped. See
    :class:`MealRelativeAnchor` for the rescue-vs-meal detection.
    """
    if anchor.carb_col not in df.columns:
        return pd.DatetimeIndex([])

    meal_mask = _meal_mask(df, anchor, dt, target_col)
    all_meal_times = df.index[meal_mask]
    if len(all_meal_times) == 0:
        return pd.DatetimeIndex([])

    in_window = np.zeros(len(df), dtype=bool)
    in_window[df.index.indexer_between_time(anchor.window[0], anchor.window[1])] = True
    window_meal_times = df.index[meal_mask & in_window]

    anchors: list[pd.Timestamp] = []
    seen_days: set[Any] = set()
    horizon = forecast_length * dt
    for meal_ts in window_meal_times:  # sorted, so the first per day is considered
        day = meal_ts.normalize()
        if day in seen_days:
            continue
        seen_days.add(day)
        # Require an overnight fast: no other meal in (meal - min_fast, meal).
        fast_start = meal_ts - anchor.min_fast
        prior = all_meal_times[
            (all_meal_times > fast_start) & (all_meal_times < meal_ts)
        ]
        if len(prior) > 0:
            continue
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
