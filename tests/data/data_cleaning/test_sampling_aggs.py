import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing.sampling import (
    ensure_regular_time_intervals_with_aggregation,
)


class TestEnsureRegularTimeIntervalsWithAggregation:
    @pytest.fixture
    def sample_data_within_bins(self):
        # Regular 5-min grid intended: 00:00, 00:05, 00:10, 00:15
        # Provide multiple rows within the 00:05 window to trigger aggregation,
        # and no rows near 00:10 to create an empty bin after reindex.
        dt = pd.to_datetime(
            [
                "2024-01-01 00:00:00",  # -> rounds to 00:00
                "2024-01-01 00:05:00",  # -> rounds to 00:05
                "2024-01-01 00:06:00",  # -> rounds to 00:05 (aggregation target)
                # no time around 00:10 to leave an empty bin
                "2024-01-01 00:15:00",  # -> rounds to 00:15
            ]
        )

        df = pd.DataFrame(
            {
                "patient_id": ["patient_01", "patient_01", "patient_01", "patient_01"],
                "bg_mM": [5.0, 6.0, 4.0, 7.0],  # BG should be averaged within bin
                "rate": [0.8, 0.6, 0.4, 1.0],  # basal rate: last within bin
                "hr_bpm": [70, 72, 74, 69],  # other numeric should be summed within bin
                "carbohydrate_g": [5, 10, 2, 0],  # summed
                "msg_type": ["A", "B", "C", "D"],  # categorical => first within bin
            },
            index=dt,
        )
        df.index.name = "datetime"
        return df

    def test_aggregation_rules_and_reindexing(self, sample_data_within_bins):
        result, freq = ensure_regular_time_intervals_with_aggregation(
            sample_data_within_bins
        )

        # Frequency detected should be 5 minutes
        assert freq == 5

        # Index should be regular from min to max at 5-min intervals
        expected_index = pd.date_range(
            "2024-01-01 00:00:00", "2024-01-01 00:15:00", freq="5min"
        )
        assert list(result.index) == list(expected_index)

        # Index name preserved as 'datetime'
        assert result.index.name == "datetime"

        # patient_id should be filled for empty bins (e.g., 00:10) and match original
        assert result.loc["2024-01-01 00:10:00", "patient_id"] == "patient_01"

        # Check aggregation at 00:05:00 (two rows mapped here: 00:05 and 00:06)
        bg_mean = np.mean([6.0, 4.0])
        rate_last = 0.4
        hr_sum = np.mean([72, 74])
        food_sum = 10 + 2
        # msg_type takes the first within that bin, which should be the first occurrence among rows that map there (00:05 -> "B")
        assert np.isclose(result.loc["2024-01-01 00:05:00", "bg_mM"], bg_mean)
        assert np.isclose(result.loc["2024-01-01 00:05:00", "rate"], rate_last)
        assert result.loc["2024-01-01 00:05:00", "hr_bpm"] == hr_sum
        assert result.loc["2024-01-01 00:05:00", "carbohydrate_g"] == food_sum
        assert result.loc["2024-01-01 00:05:00", "msg_type"] == "B"

        # Check non-aggregated bins (single-row bins) are unchanged except dtype coercions
        assert result.loc["2024-01-01 00:00:00", "bg_mM"] == 5.0
        assert result.loc["2024-01-01 00:15:00", "bg_mM"] == 7.0

        # Empty bin (00:10) should exist, with NaNs in numeric/categorical except patient_id
        row_0010 = result.loc["2024-01-01 00:10:00"]
        assert row_0010["patient_id"] == "patient_01"
        assert row_0010["bg_mM"] != row_0010["bg_mM"]  # NaN
        assert row_0010["hr_bpm"] != row_0010["hr_bpm"]  # NaN
        assert row_0010["carbohydrate_g"] != row_0010["carbohydrate_g"]  # NaN
        assert row_0010["rate"] != row_0010["rate"]  # NaN
        assert row_0010["msg_type"] != row_0010["msg_type"]  # NaN

    def test_shared_bin_sums_only_event_quantities(self):
        """Two rows in one bin keep per-row constants and sum event quantities (#218).

        Lynch's lyn_426 had age_at_diagnosis 9 -> 18, type 1 -> 2 and
        insulinModality 1 -> 2 on bins that held two raw rows.
        """
        dt = pd.to_datetime(
            [
                "2024-01-01 00:00:00",
                "2024-01-01 00:05:00",
                "2024-01-01 00:06:00",  # rounds to 00:05: shares the bin
                "2024-01-01 00:10:00",
            ]
        )
        df = pd.DataFrame(
            {
                "patient_id": ["patient_01"] * 4,
                "bg_mM": [5.0, 6.0, 4.0, 7.0],
                # Event quantities: summed
                "carbohydrate_g": [0.0, 30.0, 15.0, 0.0],
                "dose_units": [0.0, 2.0, 1.5, 0.0],
                "bolus": [0.0, 2.0, 1.0, 0.0],
                "calories": [1.0, 3.0, 4.0, 1.0],
                "step_count": [0.0, 10.0, 20.0, 0.0],
                # Aleppo ale_229: a cancelled dual bolus (0.0 U extended), then
                # one that delivered 0.7 U extended
                "extendedBolus": [np.nan, 0.0, 0.7, np.nan],
                # Per-row constants and demographics: unchanged
                "age_at_diagnosis": [9.0] * 4,
                "type": [1] * 4,
                "insulinModality": [1] * 4,
                "bmi": [24.5] * 4,
                # Time-varying, but not a quantity: first
                "cr": [10.0, 10.0, 12.0, 10.0],
            },
            index=dt,
        )
        df.index.name = "datetime"

        result, _ = ensure_regular_time_intervals_with_aggregation(df)

        shared = result.loc["2024-01-01 00:05:00"]
        assert shared["carbohydrate_g"] == 45.0
        assert shared["dose_units"] == 3.5
        assert shared["bolus"] == 3.0
        assert shared["calories"] == 7.0
        assert shared["step_count"] == 30.0
        assert shared["extendedBolus"] == 0.7
        assert shared["age_at_diagnosis"] == 9.0
        assert shared["type"] == 1
        assert shared["insulinModality"] == 1
        assert shared["bmi"] == 24.5
        assert shared["cr"] == 10.0
        assert np.isclose(shared["bg_mM"], 5.0)

    def test_shared_bin_keeps_the_basal_record_in_effect(self):
        """Basal records sharing a bin keep the last one: it is in effect afterwards.

        From Aleppo ale_229: a suspend (rate 0, 0 min) and the resumed rate
        (1.3 U/h for 340 min) 21 s apart. Averaging the rate halves the basal;
        keeping the first duration drops 340 minutes of it.
        """
        dt = pd.to_datetime(
            [
                "2024-01-01 00:00:00",
                "2024-01-01 00:04:33",  # suspend, rounds to 00:05
                "2024-01-01 00:04:54",  # resume, rounds to 00:05
                "2024-01-01 00:10:00",
            ]
        )
        df = pd.DataFrame(
            {
                "patient_id": ["patient_01"] * 4,
                "bg_mM": [5.0, np.nan, np.nan, 6.0],
                "rate": [np.nan, 0.0, 1.3, np.nan],
                "basal_duration_mins": [np.nan, 0.0, 340.0, np.nan],
                "supr_rate": [np.nan, 1.3, np.nan, np.nan],
                "supr_basal_type": [None, "scheduled", None, None],
            },
            index=dt,
        )
        df.index.name = "datetime"

        result, _ = ensure_regular_time_intervals_with_aggregation(df, freq_mins=5)

        shared = result.loc["2024-01-01 00:05:00"]
        assert shared["rate"] == 1.3
        assert shared["basal_duration_mins"] == 340.0
        assert shared["supr_rate"] == 1.3
        assert shared["supr_basal_type"] == "scheduled"

    def test_input_dataframe_is_not_modified(self):
        """Zero glucose is dropped from the mean on a copy, not in the caller's frame."""
        dt = pd.date_range("2024-01-01", periods=3, freq="5min", name="datetime")
        df = pd.DataFrame(
            {
                "patient_id": ["patient_01"] * 3,
                "bg_mM": [5.0, 0.0, 6.0],
                "hr_bpm": [70.0, 0.0, 72.0],
            },
            index=dt,
        )
        before = df.copy()

        result, _ = ensure_regular_time_intervals_with_aggregation(df)

        pd.testing.assert_frame_equal(df, before)
        assert np.isnan(result["bg_mM"].iloc[1])

    def test_unsorted_input_keeps_the_latest_basal_record(self):
        """Order-sensitive columns follow time, not the order rows arrive in."""
        dt = pd.to_datetime(
            [
                "2024-01-01 00:10:00",
                "2024-01-01 00:04:54",  # resume: latest record in the 00:05 bin
                "2024-01-01 00:00:00",
                "2024-01-01 00:04:33",  # suspend
            ]
        )
        df = pd.DataFrame(
            {
                "patient_id": ["patient_01"] * 4,
                "bg_mM": [6.0, np.nan, 5.0, np.nan],
                "rate": [np.nan, 1.3, np.nan, 0.0],
                "basal_duration_mins": [np.nan, 340.0, np.nan, 0.0],
            },
            index=dt,
        )
        df.index.name = "datetime"

        result, _ = ensure_regular_time_intervals_with_aggregation(df, freq_mins=5)

        assert list(result.index) == list(
            pd.date_range("2024-01-01 00:00", "2024-01-01 00:10", freq="5min")
        )
        assert result.loc["2024-01-01 00:05:00", "rate"] == 1.3
        assert result.loc["2024-01-01 00:05:00", "basal_duration_mins"] == 340.0

    def test_rejects_more_than_one_patient(self):
        """Bins are keyed on time alone, so two patients would share bins."""
        dt = pd.date_range("2024-01-01", periods=4, freq="5min", name="datetime")
        df = pd.DataFrame(
            {"patient_id": ["p1", "p1", "p2", "p2"], "bg_mM": [5.0, 6.0, 7.0, 8.0]},
            index=dt,
        )
        with pytest.raises(ValueError, match="one patient"):
            ensure_regular_time_intervals_with_aggregation(df)

    def test_empty_dataframe(self):
        empty = pd.DataFrame(columns=["patient_id", "bg_mM"])
        empty.index = pd.DatetimeIndex([])
        empty.index.name = "datetime"

        result, freq = ensure_regular_time_intervals_with_aggregation(empty)
        assert freq == 0
        assert result.empty
        assert list(result.columns) == ["patient_id", "bg_mM"]

    def test_validation_errors(self):
        # Non-DatetimeIndex
        df = pd.DataFrame({"patient_id": ["p1", "p1"], "bg_mM": [5.0, 6.0]})
        with pytest.raises(ValueError, match="datetime index"):
            ensure_regular_time_intervals_with_aggregation(df)

        # Missing patient_id
        dt = pd.date_range("2024-01-01", periods=2, freq="5min")
        df = pd.DataFrame({"bg_mM": [5.0, 6.0]}, index=dt)
        df.index.name = "datetime"
        with pytest.raises(ValueError, match="patient_id"):
            ensure_regular_time_intervals_with_aggregation(df)

        # Too few rows (<=1)
        df = pd.DataFrame({"patient_id": ["p1"], "bg_mM": [5.0]}, index=dt[:1])
        df.index.name = "datetime"
        with pytest.raises(ValueError, match="more than 1 row"):
            ensure_regular_time_intervals_with_aggregation(df)

    def test_unaligned_timestamps_date_range_alignment(self):
        """
        Test that handles timestamps not aligned to the standard grid.

        This tests the bug fix where timestamps that round to a standard grid
        (e.g., 00:02:30 -> 00:00 for 5min freq) need the date_range to also
        be aligned to the rounded grid, otherwise reindexing produces all NaNs.
        """
        # Timestamps offset from standard 5-min grid
        # Intentionally not create middle timestamp like 02:30 which is between 00:00 and 00:05
        # Harder to debug due to rounding to the nearest and likely to happen irl anyway
        dt = pd.to_datetime(
            [
                "2024-01-01 00:02:25",  # -> rounds to 00:00
                "2024-01-01 00:07:25",  # -> rounds to 00:05
                "2024-01-01 00:08:00",  # -> rounds to 00:10
                "2024-01-01 00:13:00",  # -> rounds to 00:15
                "2024-01-01 00:17:25",  # -> rounds to 00:15
            ]
        )

        df = pd.DataFrame(
            {
                "patient_id": [
                    "patient_02",
                    "patient_02",
                    "patient_02",
                    "patient_02",
                    "patient_02",
                ],
                "bg_mM": [5.0, 6.0, 4.0, 7.0, 8.0],
                "rate": [0.8, 0.6, 0.4, 1.0, 1.2],
                "hr_bpm": [70, 72, 74, 69, 71],
                "carbohydrate_g": [5, 10, 2, 0, 3],
                "msg_type": ["A", "B", "C", "D", "E"],
            },
            index=dt,
        )
        df.index.name = "datetime"

        result, freq = ensure_regular_time_intervals_with_aggregation(df)

        # Frequency detected should be 5 minutes
        assert freq == 5

        # Verify we don't get all NaNs (the bug that was fixed)
        # At least some rows should have valid data
        assert not result["bg_mM"].isna().all(), (
            "All bg_mM values are NaN - date range alignment bug!"
        )

        # Index should be regular from rounded min to rounded max at 5-min intervals
        # Original min: 00:02:30 -> rounds to 00:00:00
        # Original max: 00:17:30 -> rounds to 00:15:00
        expected_index = pd.date_range(
            "2024-01-01 00:00:00", "2024-01-01 00:15:00", freq="5min"
        )
        assert list(result.index) == list(expected_index)

        # Verify data at rounded bins
        # 00:00:00 bin should have data from 00:02:30
        assert np.isclose(result.loc["2024-01-01 00:00:00", "bg_mM"], 5.0)
        assert result.loc["2024-01-01 00:00:00", "patient_id"] == "patient_02"

        # 00:05:00 bin should have data from 00:07:25 only
        assert np.isclose(result.loc["2024-01-01 00:05:00", "bg_mM"], 6.0)
        assert result.loc["2024-01-01 00:05:00", "patient_id"] == "patient_02"

        # 00:10:00 bin should have data from 00:08:00
        assert np.isclose(result.loc["2024-01-01 00:10:00", "bg_mM"], 4.0)
        assert result.loc["2024-01-01 00:10:00", "patient_id"] == "patient_02"

        # 00:15:00 bin should have data aggregated from 00:13:00 and 00:17:25
        bg_mean_15 = np.mean([7.0, 8.0])
        rate_last_15 = 1.2
        assert np.isclose(result.loc["2024-01-01 00:15:00", "bg_mM"], bg_mean_15)
        assert np.isclose(result.loc["2024-01-01 00:15:00", "rate"], rate_last_15)
        assert result.loc["2024-01-01 00:15:00", "patient_id"] == "patient_02"

    def test_edge_case_large_time_offset(self):
        """
        Test edge case with very large offset from standard grid.
        """
        # Timestamps with significant offset that will round to different grid points
        # This tests various edge cases: near boundaries, large gaps, multiple aggregations
        dt = pd.to_datetime(
            [
                "2024-01-01 00:03:59",  # -> floors to 04 (just under 4min)
                "2024-01-01 00:04:30",  # -> floors to 04 (aggregation target)
                "2024-01-01 00:07:15",  # -> floors to 08
                "2024-01-01 00:08:45",  # -> floors to 08 (aggregation target)
                "2024-01-01 00:09:30",  # -> floors to 10
                "2024-01-01 00:12:30",  # -> floors to 12
                "2024-01-01 00:14:01",  # -> floors to 14
                "2024-01-01 00:17:45",  # -> floors to 18
                "2024-01-01 00:19:30",  # -> floors to 20
                "2024-01-01 00:22:15",  # -> floors to 22
            ]
        )

        df = pd.DataFrame(
            {
                "patient_id": ["patient_03"] * 10,
                "bg_mM": [5.0, 5.5, 6.0, 6.5, 4.0, 7.0, 7.5, 8.0, 8.5, 9.0],
                "rate": [0.8, 0.9, 0.6, 0.7, 0.4, 1.0, 1.1, 1.2, 1.3, 1.4],
                "hr_bpm": [70, 71, 72, 73, 74, 69, 70, 71, 72, 73],
                "carbohydrate_g": [5, 2, 10, 3, 2, 0, 5, 3, 4, 2],
                "msg_type": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
            },
            index=dt,
        )
        df.index.name = "datetime"

        result, freq = ensure_regular_time_intervals_with_aggregation(df)

        assert freq == 2

        # Verify no all-NaN issue
        assert not result["bg_mM"].isna().all()

        # Index should span from rounded min (00:00) to rounded max (00:22)
        # Min: 00:03:59 -> rounds to 00:04:00
        # Max: 00:22:15 -> rounds to 00:22:00
        expected_index = pd.date_range(
            "2024-01-01 00:04:00", "2024-01-01 00:22:00", freq="2min"
        )
        assert list(result.index) == list(expected_index)

        # Verify data is correctly placed
        # 00:04:00 bin should have aggregated data from 00:03:59 and 00:04:30
        bg_mean_04 = np.mean([5.0, 5.5])
        assert np.isclose(result.loc["2024-01-01 00:04:00", "bg_mM"], bg_mean_04)

        # 00:08:00 bin should have aggregated data from 00:07:15 and 00:08:45
        bg_mean_08 = np.mean([6.0, 6.5])
        assert np.isclose(result.loc["2024-01-01 00:08:00", "bg_mM"], bg_mean_08)

        # 00:10:00 bin should have data from 00:09:30
        assert np.isclose(result.loc["2024-01-01 00:10:00", "bg_mM"], 4.0)

        # 00:12:00 bin should have data from 00:12:30
        assert np.isclose(result.loc["2024-01-01 00:12:00", "bg_mM"], 7.0)

        # 00:14:00 bin should have data from 00:14:01
        assert np.isclose(result.loc["2024-01-01 00:14:00", "bg_mM"], 7.5)

        # 00:18:00 bin should have data from 00:17:45
        assert np.isclose(result.loc["2024-01-01 00:18:00", "bg_mM"], 8.0)

        # 00:20:00 bin should have data from 00:19:30
        assert np.isclose(result.loc["2024-01-01 00:20:00", "bg_mM"], 8.5)

        # 00:22:00 bin should have data from 00:22:15
        assert np.isclose(result.loc["2024-01-01 00:22:00", "bg_mM"], 9.0)

    def test_rate_zero_preserved_not_replaced_with_nan(self):
        """
        Bug A (issue #350): rate=0 means pump suspension (zero insulin delivery).
        The zero-to-NaN replacement for mean-aggregated columns must NOT apply
        to the rate column, otherwise pump suspensions are destroyed and basal
        rollover forward-fills phantom insulin into the IOB calculation.
        """
        dt = pd.to_datetime(
            [
                "2024-01-01 00:00:00",
                "2024-01-01 00:05:00",
                "2024-01-01 00:10:00",
                "2024-01-01 00:15:00",
            ]
        )

        df = pd.DataFrame(
            {
                "patient_id": ["patient_01"] * 4,
                "bg_mM": [6.0, 7.0, 5.5, 6.5],
                "rate": [0.8, 0.0, 0.0, 0.6],  # Two pump suspensions (rate=0)
                "hr_bpm": [70, 72, 74, 69],
                "carbohydrate_g": [0, 0, 0, 0],
            },
            index=dt,
        )
        df.index.name = "datetime"

        result, freq = ensure_regular_time_intervals_with_aggregation(df)

        assert freq == 5

        # rate=0 must be preserved as 0.0, NOT converted to NaN
        assert result.loc["2024-01-01 00:05:00", "rate"] == 0.0
        assert result.loc["2024-01-01 00:10:00", "rate"] == 0.0
        assert not np.isnan(result.loc["2024-01-01 00:05:00", "rate"])
        assert not np.isnan(result.loc["2024-01-01 00:10:00", "rate"])

        # Non-zero rates should still be correct
        assert np.isclose(result.loc["2024-01-01 00:00:00", "rate"], 0.8)
        assert np.isclose(result.loc["2024-01-01 00:15:00", "rate"], 0.6)

    def test_rate_zero_aggregation_preserves_pump_suspension(self):
        """
        When a pump suspension (rate=0) is the bin's last basal record, the bin
        keeps rate 0: the suspension is in effect, so no basal is delivered.
        """
        dt = pd.to_datetime(
            [
                "2024-01-01 00:00:00",
                "2024-01-01 00:05:00",
                "2024-01-01 00:06:00",  # rounds to 00:05 bin
                "2024-01-01 00:15:00",
            ]
        )

        df = pd.DataFrame(
            {
                "patient_id": ["patient_01"] * 4,
                "bg_mM": [6.0, 7.0, 5.0, 6.5],
                "rate": [0.8, 0.4, 0.0, 0.6],  # 00:05 bin: suspended at 00:06
                "hr_bpm": [70, 72, 74, 69],
                "carbohydrate_g": [0, 0, 0, 0],
            },
            index=dt,
        )
        df.index.name = "datetime"

        result, freq = ensure_regular_time_intervals_with_aggregation(df)

        # Not NaN (a lost suspension) and not 0.4 (the rate before it)
        assert result.loc["2024-01-01 00:05:00", "rate"] == 0.0
