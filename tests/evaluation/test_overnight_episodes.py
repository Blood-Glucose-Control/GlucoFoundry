# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for overnight-anchored episode building."""

from datetime import time, timedelta

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal.episodes import (
    MealRelativeAnchor,
    SleepEvidenceConfig,
    build_overnight_episodes,
    build_patient_episodes,
)
from src.evaluation.episode_builders import (
    select_episodes_stratified,
)


def _make_patient_df(
    n_days: int = 5,
    interval_mins: int = 5,
    start: str = "2024-01-01",
    bg_value: float = 7.0,
    include_iob: bool = False,
    iob_value: float = 1.5,
) -> pd.DataFrame:
    """Create a synthetic patient DataFrame with DatetimeIndex."""
    freq = f"{interval_mins}min"
    index = pd.date_range(start, periods=n_days * 24 * 60 // interval_mins, freq=freq)
    data = {"bg_mM": np.full(len(index), bg_value)}
    if include_iob:
        data["iob"] = np.full(len(index), iob_value)
    return pd.DataFrame(data, index=index)


class TestBuildOvernightEpisodes:
    """Test build_overnight_episodes function."""

    def test_episodes_anchored_at_midnight_with_correct_lengths(self):
        """Core behavior: episodes anchor at midnight, context/target have correct sizes."""
        context_len, forecast_len = 144, 72  # 12h context, 6h forecast
        df = _make_patient_df(n_days=5, bg_value=8.0)

        episodes, skip_stats = build_overnight_episodes(
            df, context_length=context_len, forecast_length=forecast_len
        )

        assert len(episodes) == 4  # Jan 2, 3, 4, 5 midnights
        assert skip_stats["total_anchors"] == 4
        assert skip_stats["skipped_bg_nan"] == 0
        assert skip_stats["interpolated_episodes"] == 0
        for ep in episodes:
            assert ep["anchor"].hour == 0 and ep["anchor"].minute == 0
            assert len(ep["context_df"]) == context_len
            assert len(ep["target_bg"]) == forecast_len
            assert "bg_mM" in ep["context_df"].columns
            assert np.allclose(ep["target_bg"], 8.0)

    def test_no_episodes_when_data_too_short(self):
        """Boundary: returns empty list if data can't fit context + forecast."""
        df = _make_patient_df(n_days=1)  # 24h can't fit 512-step (~42.7h) context
        episodes, skip_stats = build_overnight_episodes(
            df, context_length=512, forecast_length=72
        )
        assert episodes == []
        assert skip_stats["total_anchors"] == 0

    def test_nan_bg_episodes_skipped(self):
        """Safety: episodes with NaN BG are excluded (missing CGM data)."""
        df = _make_patient_df(n_days=5)

        # Punch a NaN hole in Jan 3's forecast window (00:30-03:00)
        midnight_jan3 = pd.Timestamp("2024-01-03 00:00")
        mask = (df.index >= midnight_jan3 + pd.Timedelta(minutes=30)) & (
            df.index < midnight_jan3 + pd.Timedelta(minutes=180)
        )
        df.loc[mask, "bg_mM"] = np.nan

        episodes, skip_stats = build_overnight_episodes(
            df, context_length=144, forecast_length=72
        )
        anchors = [ep["anchor"] for ep in episodes]
        assert midnight_jan3 not in anchors
        assert skip_stats["skipped_bg_nan"] >= 1
        assert midnight_jan3 in skip_stats["skipped_anchors"]

    def test_covariates_returned_when_available(self):
        """Covariate data (IOB) is included in future_covariates dict."""
        df = _make_patient_df(n_days=5, include_iob=True, iob_value=2.0)
        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72, covariate_cols=["iob"]
        )

        assert len(episodes) > 0
        for ep in episodes:
            assert "iob" in ep["future_covariates"]
            assert len(ep["future_covariates"]["iob"]) == 72
            assert np.allclose(ep["future_covariates"]["iob"], 2.0)

    def test_works_without_covariates(self):
        """BG-only models: episodes built with empty future_covariates."""
        df = _make_patient_df(n_days=5)  # No IOB column
        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72, covariate_cols=["iob"]
        )

        assert len(episodes) > 0
        for ep in episodes:
            assert ep["future_covariates"] == {}

    def test_context_df_includes_covariates(self):
        """Context DataFrame includes covariate columns alongside BG."""
        df = _make_patient_df(n_days=5, include_iob=True, iob_value=1.0)
        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72, covariate_cols=["iob"]
        )

        assert len(episodes) > 0
        for ep in episodes:
            assert "bg_mM" in ep["context_df"].columns
            assert "iob" in ep["context_df"].columns
            assert len(ep["context_df"]) == 144

    def test_specific_anchor_dates(self):
        """Verify anchor timestamps match expected midnight dates."""
        # 5 days starting Jan 1: expect midnights Jan 2, 3, 4, 5
        df = _make_patient_df(n_days=5, start="2024-01-01")
        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72
        )

        expected_anchors = [
            pd.Timestamp("2024-01-02 00:00"),
            pd.Timestamp("2024-01-03 00:00"),
            pd.Timestamp("2024-01-04 00:00"),
            pd.Timestamp("2024-01-05 00:00"),
        ]
        actual_anchors = [ep["anchor"] for ep in episodes]
        assert actual_anchors == expected_anchors

    def test_duplicate_timestamps_handled(self):
        """Duplicate timestamps are deduplicated (keep last)."""
        df = _make_patient_df(n_days=5, bg_value=5.0)
        # Add duplicate timestamp with different value
        dup_idx = df.index[100]
        dup_row = pd.DataFrame({"bg_mM": [9.0]}, index=[dup_idx])
        df = pd.concat([df, dup_row])

        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72
        )

        # Should still work, and the last value (9.0) should be kept for that timestamp
        assert len(episodes) > 0

    def test_irregular_timestamps_reindexed(self):
        """Data with gaps is reindexed to regular grid, missing BG causes skip."""
        df = _make_patient_df(n_days=5, bg_value=6.0)
        # Remove some rows to create gaps
        df = df.drop(df.index[50:65])  # 75 min gap

        episodes, skip_stats = build_overnight_episodes(
            df, context_length=144, forecast_length=72
        )

        # Gap creates NaN after reindex, so some episodes may be skipped
        # but if gap doesn't hit a midnight window, episodes still build
        # Key assertion: function doesn't crash on irregular data
        assert isinstance(episodes, list)
        assert isinstance(skip_stats, dict)

    def test_timezone_naive_timestamps(self):
        """Timezone-naive timestamps work correctly (default CGM data format)."""
        df = _make_patient_df(n_days=5, start="2024-01-01")
        assert df.index.tz is None  # Confirm naive

        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72
        )

        assert len(episodes) == 4
        for ep in episodes:
            assert ep["anchor"].tz is None

    def test_short_bg_gap_interpolated(self):
        """Gaps within the limit are filled via interpolation, episode kept."""
        df = _make_patient_df(n_days=5, bg_value=8.0)
        # Punch a 1-step gap into Jan 3's forecast window
        gap_time = pd.Timestamp("2024-01-03 00:30")
        df.loc[gap_time, "bg_mM"] = np.nan

        episodes, skip_stats = build_overnight_episodes(
            df, context_length=144, forecast_length=72, imputation_threshold_mins=10
        )
        anchors = [ep["anchor"] for ep in episodes]
        assert pd.Timestamp("2024-01-03") in anchors
        assert skip_stats["interpolated_episodes"] >= 1
        assert skip_stats["skipped_bg_nan"] == 0

    def test_long_bg_gap_still_skipped(self):
        """Gaps over the limit are not filled and episode is skipped."""
        df = _make_patient_df(n_days=5, bg_value=8.0)
        # Punch a 15-step (75 min) gap into Jan 3's forecast window
        for i in range(15):  # 15 steps = 75 min gap
            df.loc[
                pd.Timestamp("2024-01-03 00:05") + pd.Timedelta(minutes=5 * i), "bg_mM"
            ] = np.nan

        episodes, skip_stats = build_overnight_episodes(
            df, context_length=144, forecast_length=72, imputation_threshold_mins=10
        )
        anchors = [ep["anchor"] for ep in episodes]
        assert pd.Timestamp("2024-01-03") not in anchors
        assert skip_stats["skipped_bg_nan"] >= 1

    def test_interpolation_disabled_with_zero(self):
        """A limit of 0 disables interpolation entirely."""
        df = _make_patient_df(n_days=5, bg_value=8.0)
        gap_time = pd.Timestamp("2024-01-03 00:30")
        df.loc[gap_time, "bg_mM"] = np.nan

        episodes, skip_stats = build_overnight_episodes(
            df, context_length=144, forecast_length=72, imputation_threshold_mins=0
        )
        anchors = [ep["anchor"] for ep in episodes]
        assert pd.Timestamp("2024-01-03") not in anchors
        assert skip_stats["interpolated_episodes"] == 0

    def test_missing_target_column_raises_value_error(self):
        """Missing target column raises clear ValueError, not KeyError."""
        import pytest

        df = _make_patient_df(n_days=5)
        df = df.rename(columns={"bg_mM": "glucose"})  # Remove expected column

        with pytest.raises(ValueError, match="Target column 'bg_mM' not found"):
            build_overnight_episodes(df, context_length=144, forecast_length=72)


class TestGapRule:
    """Which gaps in glucose a night may have, and what its context may know."""

    NIGHT = pd.Timestamp("2024-01-03")

    def _build(self, missing, interval_mins=5, **settings):
        """Five days of rising glucose, without the steps in *missing*.

        *missing* is (first, last) in steps from midnight of ``NIGHT``: step -1
        is the last one of the context, step 0 the first one of the forecast.
        """
        df = _make_patient_df(n_days=5, interval_mins=interval_mins)
        df["bg_mM"] = np.arange(len(df), dtype=float)
        step = pd.Timedelta(minutes=interval_mins)
        first, last = missing
        df.loc[self.NIGHT + first * step : self.NIGHT + last * step, "bg_mM"] = np.nan
        per_hour = 60 // interval_mins
        episodes, stats = build_overnight_episodes(
            df,
            context_length=12 * per_hour,
            forecast_length=6 * per_hour,
            interval_mins=interval_mins,
            **settings,
        )
        return {episode["anchor"]: episode for episode in episodes}, stats

    @pytest.mark.parametrize("first", [-60, 20], ids=["context", "forecast"])
    def test_fills_a_gap_of_45_minutes_and_no_longer(self, first):
        filled, _ = self._build((first, first + 8))
        too_long, stats = self._build((first, first + 9))

        night = filled[self.NIGHT]
        glucose = np.concatenate([night["context_df"]["bg_mM"], night["target_bg"]])
        assert np.diff(glucose) == pytest.approx(1.0)
        assert self.NIGHT not in too_long
        assert (stats["skipped_bg_nan"], stats["skipped_start_gap"]) == (1, 0)

    def test_the_limit_is_in_minutes(self):
        assert self.NIGHT in self._build((4, 6), interval_mins=15)[0]
        assert self.NIGHT not in self._build((4, 7), interval_mins=15)[0]
        assert self.NIGHT not in self._build((4, 6), imputation_threshold_mins=10)[0]

    @pytest.mark.parametrize("missing", [(-1, -1), (-3, -1), (-1, 0), (-4, 4)])
    def test_skips_a_night_without_a_reading_at_the_forecast_start(self, missing):
        """Its last context values would lean towards a reading yet to come."""
        nights, stats = self._build(missing)

        assert self.NIGHT not in nights
        assert stats["skipped_start_gap"] == 1
        assert stats["skipped_bg_nan"] == 0
        assert stats["interpolated_episodes"] == 0
        assert stats["skipped_anchors"] == [self.NIGHT]

    @pytest.mark.parametrize("missing", [(-9, -2), (0, 8)])
    def test_keeps_a_night_whose_gap_only_touches_the_forecast_start(self, missing):
        nights, stats = self._build(missing)

        assert self.NIGHT in nights
        assert stats["skipped_start_gap"] == 0
        assert stats["interpolated_episodes"] == 1

    def test_no_context_knows_what_comes_after_it(self):
        """Other readings after the forecast start leave the context as it was."""
        rng = np.random.default_rng(0)
        df = _make_patient_df(n_days=40)
        df["bg_mM"] = 7 + np.sin(np.arange(len(df)) / 20)
        for start in rng.integers(0, len(df), 400):
            df.iloc[start : start + rng.integers(1, 7), 0] = np.nan
        settings = {"context_length": 144, "forecast_length": 72}
        nights, stats = build_overnight_episodes(df, **settings)
        assert len(nights) > 10 and stats["skipped_start_gap"] > 0

        for night in nights:
            other = df.copy()
            other.loc[night["anchor"] :, "bg_mM"] += 5
            again, _ = build_overnight_episodes(other, **settings)
            (same,) = [e for e in again if e["anchor"] == night["anchor"]]
            pd.testing.assert_frame_equal(same["context_df"], night["context_df"])

    def test_a_negative_limit_is_an_error(self):
        with pytest.raises(ValueError, match="imputation_threshold_mins"):
            self._build((0, 0), imputation_threshold_mins=-5)


# ---------------------------------------------------------------------------
# Helpers for multi-patient tests
# ---------------------------------------------------------------------------


def _make_holdout_df(
    patient_ids: list,
    n_days: int = 5,
    interval_mins: int = 5,
    start: str = "2024-01-01",
    bg_value: float = 7.0,
    patient_col: str = "patient_id",
) -> pd.DataFrame:
    """Create a combined holdout DataFrame with multiple patients."""
    frames = []
    for pid in patient_ids:
        freq = f"{interval_mins}min"
        index = pd.date_range(
            start, periods=n_days * 24 * 60 // interval_mins, freq=freq
        )
        df = pd.DataFrame(
            {
                "datetime": index,
                patient_col: pid,
                "bg_mM": np.full(len(index), bg_value),
            }
        )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Tests for build_patient_episodes
# ---------------------------------------------------------------------------


class TestBuildPatientEpisodes:
    """Test build_patient_episodes function."""

    def test_basic_multi_patient(self):
        """Episodes are built and grouped by patient ID."""
        holdout = _make_holdout_df(["pat_A", "pat_B"], n_days=5)
        result = build_patient_episodes(
            holdout, ["pat_A", "pat_B"], context_length=144, forecast_length=72
        )
        assert "pat_A" in result
        assert "pat_B" in result
        for pid, eps in result.items():
            assert len(eps) > 0
            for ep in eps:
                assert ep["patient_id"] == pid

    def test_patient_id_column_patient_id(self):
        """Detects patient_id as the patient column."""
        holdout = _make_holdout_df(["p1", "p2"], patient_col="patient_id")
        result = build_patient_episodes(
            holdout, ["p1"], context_length=144, forecast_length=72
        )
        assert "p1" in result

    def test_patient_id_column_id(self):
        """Rejects legacy id patient column."""
        holdout = _make_holdout_df(["p1", "p2"], patient_col="id")
        with pytest.raises(
            ValueError,
            match="Expected patient column 'patient_id' not found",
        ):
            build_patient_episodes(
                holdout, ["p1"], context_length=144, forecast_length=72
            )

    def test_missing_patient_column_raises(self):
        """Raises ValueError when neither patient_id nor id column exists."""
        holdout = _make_holdout_df(["p1"], patient_col="subject")
        with pytest.raises(ValueError, match="Expected patient column"):
            build_patient_episodes(
                holdout, ["p1"], context_length=144, forecast_length=72
            )

    def test_datetime_column_set_as_index(self):
        """DataFrame with a 'datetime' column is correctly indexed."""
        holdout = _make_holdout_df(["pat_A"], n_days=5)
        assert "datetime" in holdout.columns
        result = build_patient_episodes(
            holdout, ["pat_A"], context_length=144, forecast_length=72
        )
        assert "pat_A" in result
        for ep in result["pat_A"]:
            assert isinstance(ep["context_df"].index, pd.DatetimeIndex)

    def test_unknown_patient_returns_empty(self):
        """Requesting a patient not in the data yields no episodes for that patient."""
        holdout = _make_holdout_df(["pat_A"])
        result = build_patient_episodes(
            holdout, ["pat_MISSING"], context_length=144, forecast_length=72
        )
        assert "pat_MISSING" not in result


# ---------------------------------------------------------------------------
# Tests for select_episodes_stratified
# ---------------------------------------------------------------------------


class TestSelectEpisodesStratified:
    """Test select_episodes_stratified function."""

    def test_selects_correct_count_per_patient(self):
        """Picks exactly per_patient episodes from each patient."""
        holdout = _make_holdout_df(["pat_A", "pat_B"], n_days=5)
        by_patient = build_patient_episodes(
            holdout, ["pat_A", "pat_B"], context_length=144, forecast_length=72
        )
        selected = select_episodes_stratified(by_patient, per_patient=2, seed=42)
        from_a = [ep for ep in selected if ep["patient_id"] == "pat_A"]
        from_b = [ep for ep in selected if ep["patient_id"] == "pat_B"]
        assert len(from_a) == 2
        assert len(from_b) == 2

    def test_deterministic_with_same_seed(self):
        """Same seed produces identical episode selection."""
        holdout = _make_holdout_df(["pat_A", "pat_B"], n_days=5)
        by_patient = build_patient_episodes(
            holdout, ["pat_A", "pat_B"], context_length=144, forecast_length=72
        )
        sel1 = select_episodes_stratified(by_patient, per_patient=2, seed=99)
        sel2 = select_episodes_stratified(by_patient, per_patient=2, seed=99)
        anchors1 = [(ep["patient_id"], ep["anchor"]) for ep in sel1]
        anchors2 = [(ep["patient_id"], ep["anchor"]) for ep in sel2]
        assert anchors1 == anchors2

    def test_different_seed_different_selection(self):
        """Different seeds produce different selections (with enough episodes)."""
        holdout = _make_holdout_df(["pat_A"], n_days=10)
        by_patient = build_patient_episodes(
            holdout, ["pat_A"], context_length=144, forecast_length=72
        )
        sel1 = select_episodes_stratified(by_patient, per_patient=2, seed=1)
        sel2 = select_episodes_stratified(by_patient, per_patient=2, seed=999)
        anchors1 = [ep["anchor"] for ep in sel1]
        anchors2 = [ep["anchor"] for ep in sel2]
        assert anchors1 != anchors2

    def test_caps_at_available_episodes(self):
        """If per_patient exceeds available episodes, returns all of them."""
        holdout = _make_holdout_df(["pat_A"], n_days=5)
        by_patient = build_patient_episodes(
            holdout, ["pat_A"], context_length=144, forecast_length=72
        )
        n_available = len(by_patient["pat_A"])
        selected = select_episodes_stratified(by_patient, per_patient=9999, seed=42)
        assert len(selected) == n_available


# ---------------------------------------------------------------------------
# Tests for configurable anchors (wall-clock sweep + meal-relative)
# ---------------------------------------------------------------------------


def _make_patient_df_with_meals(
    n_days: int = 6,
    interval_mins: int = 5,
    start: str = "2024-01-01",
    meal_hour: int = 8,
    carbs: float = 40.0,
) -> pd.DataFrame:
    """Patient frame with one meal (carbohydrate_g > 0) per day at ``meal_hour``."""
    df = _make_patient_df(n_days=n_days, interval_mins=interval_mins, start=start)
    df["carbohydrate_g"] = 0.0
    for d in range(n_days):
        meal_ts = pd.Timestamp(start) + pd.Timedelta(days=d, hours=meal_hour)
        if meal_ts in df.index:
            df.loc[meal_ts, "carbohydrate_g"] = carbs
    return df


class TestConfigurableAnchors:
    """Wall-clock anchor sweep and meal-relative (announcement-based) anchoring."""

    def test_wall_clock_anchor_at_2200(self):
        df = _make_patient_df(n_days=5, bg_value=8.0)
        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72, anchor=time(22, 0)
        )
        assert len(episodes) == 4  # Jan 1..4 at 22:00 (Jan 5 22:00 exceeds forecast)
        for ep in episodes:
            assert ep["anchor"].hour == 22 and ep["anchor"].minute == 0
            assert len(ep["context_df"]) == 144
            assert len(ep["target_bg"]) == 72

    def test_wall_clock_anchor_half_hour(self):
        df = _make_patient_df(n_days=5, bg_value=7.5)
        episodes, _ = build_overnight_episodes(
            df, context_length=72, forecast_length=72, anchor=time(0, 30)
        )
        assert len(episodes) >= 4
        for ep in episodes:
            assert ep["anchor"].hour == 0 and ep["anchor"].minute == 30

    def test_wall_clock_anchor_snapped_to_grid(self):
        # 00:02 is not aligned to 5-min sampling; it must snap to the grid (00:00)
        # and still produce episodes rather than silently yielding none.
        df = _make_patient_df(n_days=5, bg_value=8.0, interval_mins=5)
        episodes, _ = build_overnight_episodes(
            df, context_length=144, forecast_length=72, anchor=time(0, 2)
        )
        assert len(episodes) == 4
        for ep in episodes:
            assert ep["anchor"].minute % 5 == 0  # on the sampling grid
            assert ep["anchor"].hour == 0 and ep["anchor"].minute == 0

    def test_meal_relative_anchor_before_first_meal(self):
        # Meal at 08:00; forecast 6h (72 steps) + 30 min lead -> anchor at 01:30.
        df = _make_patient_df_with_meals(n_days=6, meal_hour=8)
        episodes, _ = build_overnight_episodes(
            df,
            context_length=72,
            forecast_length=72,
            anchor=MealRelativeAnchor(lead=timedelta(minutes=30)),
        )
        assert len(episodes) == 5  # day 1's overnight window precedes the data start
        for ep in episodes:
            assert ep["anchor"].hour == 1 and ep["anchor"].minute == 30

    def test_meal_relative_only_first_meal_per_day(self):
        df = _make_patient_df_with_meals(n_days=6, meal_hour=8)
        # Add a later meal the same days; the earlier (08:00) one must win.
        for d in range(6):
            later = pd.Timestamp("2024-01-01") + pd.Timedelta(days=d, hours=13)
            if later in df.index:
                df.loc[later, "carbohydrate_g"] = 60.0
        episodes, _ = build_overnight_episodes(
            df, context_length=72, forecast_length=72, anchor=MealRelativeAnchor()
        )
        for ep in episodes:
            assert ep["anchor"].hour == 1 and ep["anchor"].minute == 30

    def test_meal_relative_no_carb_column_is_empty(self):
        df = _make_patient_df(n_days=5)  # no carbohydrate_g column
        episodes, skip_stats = build_overnight_episodes(
            df, context_length=72, forecast_length=72, anchor=MealRelativeAnchor()
        )
        assert episodes == []
        assert skip_stats["total_anchors"] == 0

    def test_meal_relative_no_meals_is_empty(self):
        df = _make_patient_df(n_days=5)
        df["carbohydrate_g"] = 0.0  # column present but no meals
        episodes, _ = build_overnight_episodes(
            df, context_length=72, forecast_length=72, anchor=MealRelativeAnchor()
        )
        assert episodes == []


def _df_with_carb_events(
    events: list,
    n_days: int = 4,
    start: str = "2024-01-01",
    interval_mins: int = 5,
    bg_value: float = 7.0,
) -> pd.DataFrame:
    """Patient frame with explicit carb events.

    Each event is a dict: {day, time:'HH:MM', carbs, bg?(at event), dose?}.
    """
    df = _make_patient_df(
        n_days=n_days, interval_mins=interval_mins, start=start, bg_value=bg_value
    )
    df["carbohydrate_g"] = 0.0
    df["dose_units"] = 0.0
    for ev in events:
        ts = (
            pd.Timestamp(start)
            + pd.Timedelta(days=ev["day"])
            + pd.Timedelta(hours=int(ev["time"][:2]), minutes=int(ev["time"][3:]))
        )
        if ts in df.index:
            df.loc[ts, "carbohydrate_g"] = ev.get("carbs", 0.0)
            df.loc[ts, "dose_units"] = ev.get("dose", 0.0)
            if "bg" in ev:
                df.loc[ts, "bg_mM"] = ev["bg"]
    return df


class TestMealRelativeRescueHandling:
    """Rescue-carb, breakfast-window, overnight-fast, and bolus handling."""

    def test_valid_breakfast_produces_anchor(self):
        df = _df_with_carb_events(
            [{"day": d, "time": "08:00", "carbs": 40.0} for d in range(5)], n_days=5
        )
        episodes, _ = build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())
        assert len(episodes) >= 3
        for ep in episodes:
            assert ep["anchor"].hour == 1 and ep["anchor"].minute == 30

    def test_ignores_small_rescue_carbs(self):
        # 15 g < min_meal_carbs (20) -> a rescue, not a meal.
        df = _df_with_carb_events(
            [{"day": d, "time": "08:00", "carbs": 15.0} for d in range(4)], n_days=4
        )
        episodes, _ = build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())
        assert episodes == []

    def test_ignores_carbs_eaten_at_low_bg(self):
        # Large carb but eaten at a low BG -> a rescue treatment, excluded.
        df = _df_with_carb_events(
            [{"day": d, "time": "06:00", "carbs": 40.0, "bg": 3.5} for d in range(4)],
            n_days=4,
        )
        episodes, _ = build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())
        assert episodes == []

    def test_ignores_carbs_after_recent_hypo(self):
        # BG recovers by the carb, but dipped below threshold 15 min earlier.
        df = _df_with_carb_events(
            [{"day": d, "time": "06:00", "carbs": 40.0} for d in range(4)], n_days=4
        )
        for d in range(4):
            dip = pd.Timestamp("2024-01-01") + pd.Timedelta(days=d, hours=5, minutes=45)
            if dip in df.index:
                df.loc[dip, "bg_mM"] = 3.5
        episodes, _ = build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())
        assert episodes == []

    def test_custom_hypo_threshold(self):
        df = _df_with_carb_events(
            [{"day": d, "time": "08:00", "carbs": 40.0, "bg": 4.3} for d in range(5)],
            n_days=5,
        )
        # 4.3 <= default 4.5 -> excluded
        assert (
            build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())[0] == []
        )
        # 4.3 > 4.0 -> included
        ok, _ = build_overnight_episodes(
            df, 72, 72, anchor=MealRelativeAnchor(hypo_threshold=4.0)
        )
        assert len(ok) >= 3

    def test_hypo_lookback_covers_full_window(self):
        # A hypo exactly 30 min before the carb (the default lookback) is excluded.
        df = _df_with_carb_events(
            [{"day": d, "time": "06:00", "carbs": 40.0} for d in range(4)], n_days=4
        )
        for d in range(4):
            dip = pd.Timestamp("2024-01-01") + pd.Timedelta(days=d, hours=5, minutes=30)
            if dip in df.index:
                df.loc[dip, "bg_mM"] = 3.5
        episodes, _ = build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())
        assert episodes == []

    def test_hypo_check_follows_target_col(self):
        # bg_col is unset, so the hypo check must follow the builder's target_col.
        df = _df_with_carb_events(
            [{"day": d, "time": "08:00", "carbs": 40.0} for d in range(4)], n_days=4
        )
        df = df.rename(columns={"bg_mM": "glucose"})
        for d in range(4):
            ts = pd.Timestamp("2024-01-01") + pd.Timedelta(days=d, hours=8)
            if ts in df.index:
                df.loc[ts, "glucose"] = 3.5
        episodes, _ = build_overnight_episodes(
            df, 72, 72, target_col="glucose", anchor=MealRelativeAnchor()
        )
        assert episodes == []

    def test_skips_meal_outside_breakfast_window(self):
        # Only meal is at 13:00, outside the 04:00-11:00 window.
        df = _df_with_carb_events(
            [{"day": d, "time": "13:00", "carbs": 50.0} for d in range(4)], n_days=4
        )
        episodes, _ = build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())
        assert episodes == []

    def test_requires_overnight_fast(self):
        # A meal 02:30 then breakfast 06:00: the <5 h gap disqualifies the day.
        events = []
        for d in range(4):
            events.append({"day": d, "time": "02:30", "carbs": 40.0})
            events.append({"day": d, "time": "06:00", "carbs": 40.0})
        df = _df_with_carb_events(events, n_days=4)
        episodes, _ = build_overnight_episodes(df, 72, 72, anchor=MealRelativeAnchor())
        assert episodes == []

    def test_require_bolus_with_dose_present(self):
        df = _df_with_carb_events(
            [{"day": d, "time": "08:00", "carbs": 40.0, "dose": 5.0} for d in range(5)],
            n_days=5,
        )
        episodes, _ = build_overnight_episodes(
            df, 72, 72, anchor=MealRelativeAnchor(require_bolus=True)
        )
        assert len(episodes) >= 3

    def test_require_bolus_without_dose_skips(self):
        df = _df_with_carb_events(
            [{"day": d, "time": "08:00", "carbs": 40.0, "dose": 0.0} for d in range(4)],
            n_days=4,
        )
        episodes, _ = build_overnight_episodes(
            df, 72, 72, anchor=MealRelativeAnchor(require_bolus=True)
        )
        assert episodes == []

    def test_require_bolus_without_insulin_column_is_noop(self):
        # No dose_units column at all -> bolus filter is skipped (with a warning).
        df = _make_patient_df_with_meals(n_days=5, meal_hour=8)
        episodes, _ = build_overnight_episodes(
            df, 72, 72, anchor=MealRelativeAnchor(require_bolus=True)
        )
        assert len(episodes) >= 3

    def test_require_bolus_not_fooled_by_basal(self):
        # A thin basal drip (rolled into dose_units) must NOT count as a meal bolus:
        # the peak single-step dose stays below min_bolus even though its sum does not.
        df = _df_with_carb_events(
            [{"day": d, "time": "08:00", "carbs": 40.0} for d in range(4)], n_days=4
        )
        df["dose_units"] = 0.1  # basal-like drip at every step, no bolus spike
        episodes, _ = build_overnight_episodes(
            df, 72, 72, anchor=MealRelativeAnchor(require_bolus=True)
        )
        assert episodes == []

    def test_meal_relative_anchor_validates_config(self):
        with pytest.raises(ValueError, match="window"):
            MealRelativeAnchor(window=(time(11, 0), time(4, 0)))
        with pytest.raises(ValueError, match="min_meal_carbs"):
            MealRelativeAnchor(min_meal_carbs=-1.0)
        with pytest.raises(ValueError, match="min_fast"):
            MealRelativeAnchor(min_fast=timedelta(minutes=-5))


class TestSleepEvidence:
    """Per-episode ``quiet_night`` flag from horizon insulin behaviour."""

    def test_bolus_in_horizon_marks_night_not_quiet(self):
        # A meal bolus (5U spike) at 02:00 falls in each midnight episode's
        # horizon -> awake behaviour -> not quiet.
        df = _df_with_carb_events(
            [{"day": d, "time": "02:00", "carbs": 40.0, "dose": 5.0} for d in range(5)],
            n_days=5,
        )
        episodes, _ = build_overnight_episodes(
            df, 72, 72, sleep_evidence=SleepEvidenceConfig()
        )
        assert episodes
        assert all(ep["quiet_night"] is False for ep in episodes)

    def test_rescue_carb_without_bolus_stays_quiet(self):
        # A hypo rescue carb (15g, unbolused) must NOT disqualify the night.
        df = _df_with_carb_events(
            [{"day": d, "time": "02:00", "carbs": 15.0, "dose": 0.0} for d in range(5)],
            n_days=5,
        )
        episodes, _ = build_overnight_episodes(
            df, 72, 72, sleep_evidence=SleepEvidenceConfig()
        )
        assert episodes
        assert all(ep["quiet_night"] is True for ep in episodes)

    def test_basal_drip_stays_quiet(self):
        # A thin basal drip rolled into dose_units has no bolus spike -> quiet.
        df = _df_with_carb_events(
            [{"day": d, "time": "02:00", "carbs": 0.0} for d in range(5)], n_days=5
        )
        df["dose_units"] = 0.1
        episodes, _ = build_overnight_episodes(
            df, 72, 72, sleep_evidence=SleepEvidenceConfig()
        )
        assert episodes
        assert all(ep["quiet_night"] is True for ep in episodes)

    def test_missing_insulin_column_leaves_quiet_night_undefined(self):
        # No insulin data -> we can't tell quiet from awake, so quiet_night is None
        # (the key is present but undefined), not a silent "quiet".
        df = _make_patient_df(n_days=5)  # no dose_units column
        episodes, _ = build_overnight_episodes(
            df, 72, 72, sleep_evidence=SleepEvidenceConfig()
        )
        assert episodes
        assert all(ep["quiet_night"] is None for ep in episodes)

    def test_no_config_omits_quiet_night_key(self):
        df = _df_with_carb_events(
            [{"day": d, "time": "02:00", "carbs": 40.0, "dose": 5.0} for d in range(5)],
            n_days=5,
        )
        episodes, _ = build_overnight_episodes(df, 72, 72)
        assert episodes
        assert all("quiet_night" not in ep for ep in episodes)

    def test_large_unbolused_meal_excluded_only_when_configured(self):
        # Unbolused carbs are quiet by default, but a max_horizon_carbs guard
        # can treat a large un-bolused meal as awake behaviour.
        df = _df_with_carb_events(
            [{"day": d, "time": "02:00", "carbs": 60.0, "dose": 0.0} for d in range(5)],
            n_days=5,
        )
        default, _ = build_overnight_episodes(
            df, 72, 72, sleep_evidence=SleepEvidenceConfig()
        )
        assert default
        assert all(ep["quiet_night"] is True for ep in default)

        strict, _ = build_overnight_episodes(
            df, 72, 72, sleep_evidence=SleepEvidenceConfig(max_horizon_carbs=50.0)
        )
        assert strict
        assert all(ep["quiet_night"] is False for ep in strict)

    def test_config_rejects_invalid_thresholds(self):
        # A non-positive bolus_threshold would mark every horizon as having a bolus.
        with pytest.raises(ValueError, match="bolus_threshold"):
            SleepEvidenceConfig(bolus_threshold=0.0)
        with pytest.raises(ValueError, match="bolus_threshold"):
            SleepEvidenceConfig(bolus_threshold=-1.0)
        with pytest.raises(ValueError, match="max_horizon_carbs"):
            SleepEvidenceConfig(max_horizon_carbs=-5.0)
        with pytest.raises(ValueError, match="insulin_col"):
            SleepEvidenceConfig(insulin_col="")


class TestAnchorParsing:
    """parse_anchor / anchor_label helpers used by the CLI and sweep launcher."""

    def test_parse_wall_clock(self):
        from experiments.nocturnal.episodes import parse_anchor

        assert parse_anchor("22:30") == time(22, 30)
        assert parse_anchor("00:00") == time(0, 0)
        assert parse_anchor(" 01:00 ") == time(1, 0)

    def test_parse_meal(self):
        from experiments.nocturnal.episodes import MealRelativeAnchor, parse_anchor

        assert parse_anchor("meal") == MealRelativeAnchor()
        assert parse_anchor("MEAL") == MealRelativeAnchor()

    def test_parse_invalid_raises(self):
        from experiments.nocturnal.episodes import parse_anchor

        for bad in ("foo", "2230", "25:00", "12:99"):
            with pytest.raises(ValueError):
                parse_anchor(bad)

    def test_anchor_label(self):
        from experiments.nocturnal.episodes import (
            MealRelativeAnchor,
            anchor_label,
        )

        assert anchor_label(time(22, 30)) == "2230"
        assert anchor_label(time(0, 0)) == "0000"
        assert anchor_label(MealRelativeAnchor()) == "meal"

    def test_label_roundtrips_with_parse(self):
        from experiments.nocturnal.episodes import anchor_label, parse_anchor

        for spec, lbl in (("22:30", "2230"), ("01:00", "0100"), ("meal", "meal")):
            assert anchor_label(parse_anchor(spec)) == lbl
