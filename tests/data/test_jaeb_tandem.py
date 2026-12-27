# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the reading rules shared by the Jaeb Tandem trial loaders."""

import numpy as np
import pandas as pd
import pytest

from src.data.diabetes_datasets.jaeb_tandem import (
    bmi_from_weight_and_height,
    has_full_history,
    hold_from_visits,
    mean_rate_on_grid,
    nearest_step,
    parse_jaeb_datetime,
    pump_cgm_mg_dl,
    pump_is_worn,
    rate_on_grid,
    spread_over_steps,
    values_in_effect,
    wear_periods,
)


def test_parse_jaeb_datetime_reads_both_formats():
    parsed = parse_jaeb_datetime(
        pd.Series(["3/9/2021 12:03:55 AM", "3/9/2021", "12/31/2021 1:05:00 PM", None])
    )

    assert parsed.tolist()[:3] == [
        pd.Timestamp("2021-03-09 00:03:55"),
        pd.Timestamp("2021-03-09 00:00:00"),
        pd.Timestamp("2021-12-31 13:05:00"),
    ]
    assert pd.isna(parsed.iloc[3])


def test_parse_jaeb_datetime_rejects_another_format():
    with pytest.raises(ValueError, match="2021-03-09"):
        parse_jaeb_datetime(pd.Series(["3/9/2021 1:00:00 PM", "2021-03-09 13:00:00"]))


def test_pump_cgm_out_of_range_readings_are_missing():
    mg_dl = pump_cgm_mg_dl(pd.Series([120, 0, 0, 40]), pd.Series([0, 1, 2, 0]))

    assert mg_dl.iloc[0] == 120.0
    assert mg_dl.iloc[1:3].isna().all()
    assert mg_dl.iloc[3] == 40.0


@pytest.mark.parametrize(
    ("values", "flags", "message"),
    [
        ([120, 0], [0, 3], "HighLowIndicator"),  # a code the glossary does not list
        ([120, 0], [0, 0], "0 mg/dL"),  # zero with no out-of-range flag
        ([120, 250], [0, 1], "0 mg/dL"),  # a flag on a real reading
    ],
)
def test_pump_cgm_rejects_inconsistent_codes(values, flags, message):
    with pytest.raises(ValueError, match=message):
        pump_cgm_mg_dl(pd.Series(values), pd.Series(flags))


def test_nearest_step_half_way_times():
    """A sensor that reports at hh:02:30, hh:07:30 loses no step if ties go up."""
    times = pd.date_range("2021-03-09 12:02:30", periods=4, freq="5min")

    to_even = nearest_step(times, 5)
    up = nearest_step(times, 5, ties="up")

    assert to_even.strftime("%H:%M").tolist() == ["12:00", "12:10", "12:10", "12:20"]
    assert up.strftime("%H:%M").tolist() == ["12:05", "12:10", "12:15", "12:20"]


@pytest.mark.parametrize("ties", ["even", "up"])
def test_nearest_step_other_times(ties):
    times = pd.DatetimeIndex(["2021-03-09 12:02:29", "2021-03-09 12:02:31"])

    steps = nearest_step(times, 5, ties=ties)

    assert steps.strftime("%H:%M").tolist() == ["12:00", "12:05"]


def test_spread_over_steps_splits_evenly_from_the_starting_step():
    spread = spread_over_steps(
        pd.DatetimeIndex(["2021-03-09 12:01:10"]), [1.2], [60], freq_mins=5
    )

    assert len(spread) == 12
    assert spread.index[0] == pd.Timestamp("2021-03-09 12:00")
    assert spread.index[-1] == pd.Timestamp("2021-03-09 12:55")
    assert np.allclose(spread.to_numpy(), 0.1)


@pytest.mark.parametrize("duration", [0, 0.5, 4.99, 9.99])
def test_spread_over_steps_short_delivery_stays_in_one_step(duration):
    spread = spread_over_steps(
        pd.DatetimeIndex(["2021-03-09 12:03:00"]), [0.7], [duration], freq_mins=5
    )

    assert spread.index.tolist() == [pd.Timestamp("2021-03-09 12:05")]
    assert spread.iloc[0] == pytest.approx(0.7)


def test_spread_over_steps_adds_overlapping_deliveries_and_keeps_the_total():
    spread = spread_over_steps(
        pd.DatetimeIndex(["2021-03-09 12:00:00", "2021-03-09 12:05:00"]),
        [1.0, 3.0],
        [10, 15],
        freq_mins=5,
    )

    assert spread.index.tolist() == list(
        pd.date_range("2021-03-09 12:00", periods=4, freq="5min")
    )
    assert spread.tolist() == pytest.approx([0.5, 1.5, 1.0, 1.0])
    assert spread.sum() == pytest.approx(4.0)


def test_spread_over_steps_half_way_start_does_not_pair_up_shares():
    # 12:02:30 rounds to 12:00 (half to even); the later shares follow that step
    spread = spread_over_steps(
        pd.DatetimeIndex(["2021-03-09 12:02:30"]), [0.6], [15], freq_mins=5
    )

    assert spread.index.tolist() == list(
        pd.date_range("2021-03-09 12:00", periods=3, freq="5min")
    )
    assert spread.tolist() == pytest.approx([0.2, 0.2, 0.2])


def test_spread_over_steps_of_nothing_is_empty():
    spread = spread_over_steps(pd.DatetimeIndex([]), [], [], freq_mins=5)

    assert spread.empty
    assert isinstance(spread.index, pd.DatetimeIndex)


@pytest.mark.parametrize("duration", [-1.0, np.nan])
def test_spread_over_steps_needs_a_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        spread_over_steps(
            pd.DatetimeIndex(["2021-03-09 12:00"]), [1.0], [duration], freq_mins=5
        )


def test_bmi_converts_pounds_and_inches():
    bmi = bmi_from_weight_and_height(
        pd.Series([16.0, 35.27396195, 16.0, 16.0]),
        pd.Series(["kg", "lbs", "kg", "kg"]),
        pd.Series([100.0, 39.37007874, np.nan, 100.0]),
        pd.Series(["cm", "in", "cm", None]),
    )

    assert bmi.iloc[0] == pytest.approx(16.0)
    assert bmi.iloc[1] == pytest.approx(16.0)
    assert bmi.iloc[2:].isna().all()  # no height, or a height with no unit


def test_bmi_rejects_an_unknown_unit():
    with pytest.raises(ValueError, match="stone"):
        bmi_from_weight_and_height(
            pd.Series([2.5]),
            pd.Series(["stone"]),
            pd.Series([100.0]),
            pd.Series(["cm"]),
        )


def test_values_in_effect_holds_each_measurement_until_the_next():
    times = pd.date_range("2021-03-01", periods=5, freq="D")
    measured_at = pd.DatetimeIndex(["2021-03-04", "2021-03-02"])  # not in order

    held = values_in_effect(times, measured_at, [7.1, 8.3])

    assert np.isnan(held[0])  # nothing measured yet
    assert held[1:].tolist() == [8.3, 8.3, 7.1, 7.1]


def test_values_in_effect_without_measurements_is_missing():
    times = pd.date_range("2021-03-01", periods=2, freq="D")

    assert np.isnan(values_in_effect(times, pd.DatetimeIndex([]), [])).all()


def test_rate_on_grid_keeps_the_last_record_of_a_step_and_bridges_short_gaps():
    grid = pd.date_range("2021-03-09 12:00", periods=8, freq="5min")
    times = pd.DatetimeIndex(
        [
            "2021-03-09 12:06:30",  # after the 12:04 record, but listed first
            "2021-03-09 12:04:00",
            # no record in the 12:10 step
            "2021-03-09 12:15:10",
            # none from 12:20 to 12:30
            "2021-03-09 12:35:00",
        ]
    )

    rate = rate_on_grid(grid, times, [0.3, 0.9, 0.0, 0.4], freq_mins=5, hold_steps=1)

    assert rate.index.equals(grid)
    expected = [np.nan, 0.3, 0.3, 0.0, 0.0, np.nan, np.nan, 0.4]
    assert rate.tolist() == pytest.approx(expected, nan_ok=True)


def test_rate_on_grid_keeps_file_order_for_records_at_the_same_time():
    """The pump logs a stop and the new rate with one timestamp, the rate last."""
    grid = pd.date_range("2021-03-09 12:00", periods=1, freq="5min")
    times = pd.DatetimeIndex(["2021-03-09 12:00:10", "2021-03-09 12:00:10"])

    rate = rate_on_grid(grid, times, [0.0, 0.5], freq_mins=5, hold_steps=1)

    assert rate.tolist() == [0.5]


def test_rate_on_grid_without_records_is_missing():
    grid = pd.date_range("2021-03-09 12:00", periods=3, freq="5min")

    rate = rate_on_grid(grid, pd.DatetimeIndex([]), [], freq_mins=5, hold_steps=1)

    assert rate.isna().all() and rate.index.equals(grid)


def test_mean_rate_on_grid_adds_up_to_what_was_delivered():
    """A step covers 2.5 minutes on either side of its mark."""
    grid = pd.date_range("2021-03-09 12:00", periods=5, freq="5min")
    times = pd.DatetimeIndex(
        [
            "2021-03-09 12:08:30",  # listed first, but later
            "2021-03-09 12:03:30",
            "2021-03-09 12:09:30",
        ]
    )

    rate = mean_rate_on_grid(grid, times, [6.0, 1.2, 0.0], freq_mins=5)

    assert rate.index.equals(grid)
    # 12:05 covers 12:02:30 to 12:07:30, of which the first minute is unknown.
    # 12:10 covers one minute at 1.2 U/h, one at 6 U/h and three at 0.
    assert rate.tolist() == pytest.approx([np.nan, 1.2, 1.44, 0.0, 0.0], nan_ok=True)
    assert rate.iloc[3] == 0.0  # exactly: no rounding error where the pump is stopped
    from_12_10 = rate.iloc[2:].sum() * 5 / 60
    assert from_12_10 == pytest.approx(1.2 / 60 + 6.0 / 60)


def test_mean_rate_on_grid_holds_a_rate_until_the_next_record():
    grid = pd.date_range("2021-03-09 12:00", periods=300, freq="5min")

    rate = mean_rate_on_grid(grid, grid[:1], [0.8], freq_mins=5)

    assert rate.tolist() == pytest.approx([0.8] * 300)


def test_mean_rate_on_grid_missing_rate_means_unknown_from_then_on():
    grid = pd.date_range("2021-03-09 12:00", periods=5, freq="5min")
    times = pd.DatetimeIndex(
        ["2021-03-09 11:00", "2021-03-09 12:05", "2021-03-09 12:15"]
    )

    rate = mean_rate_on_grid(grid, times, [0.6, np.nan, 0.9], freq_mins=5)

    assert rate.tolist() == pytest.approx([0.6, 0.6, np.nan, 0.9, 0.9], nan_ok=True)


def test_mean_rate_on_grid_of_records_at_the_same_time_takes_the_last():
    grid = pd.date_range("2021-03-09 12:00", periods=2, freq="5min")
    times = pd.DatetimeIndex(["2021-03-09 11:50", "2021-03-09 11:50"])

    rate = mean_rate_on_grid(grid, times, [0.0, 0.5], freq_mins=5)

    assert rate.tolist() == pytest.approx([0.5, 0.5])


def test_mean_rate_on_grid_without_records_is_missing():
    grid = pd.date_range("2021-03-09 12:00", periods=3, freq="5min")

    rate = mean_rate_on_grid(grid, pd.DatetimeIndex([]), [], freq_mins=5)

    assert rate.isna().all() and rate.index.equals(grid)


def test_wear_periods_end_at_a_long_gap():
    signs = pd.DatetimeIndex(
        [
            "2021-03-12 08:00",  # not in order
            "2021-03-09 12:00",
            "2021-03-10 12:00",  # exactly the longest gap that still counts
            "2021-03-12 09:00",
        ]
    )

    starts, ends = wear_periods(signs, max_gap=pd.Timedelta("24h"))

    assert starts.tolist() == [
        pd.Timestamp("2021-03-09 12:00"),
        pd.Timestamp("2021-03-12 08:00"),
    ]
    assert ends.tolist() == [
        pd.Timestamp("2021-03-10 12:00"),
        pd.Timestamp("2021-03-12 09:00"),
    ]
    assert pump_is_worn(starts.union(ends), signs, pd.Timedelta("24h")).all()


def test_wear_periods_without_signs_of_wear():
    starts, ends = wear_periods(pd.DatetimeIndex([]), max_gap=pd.Timedelta("24h"))

    assert len(starts) == len(ends) == 0


def _visits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Visit": ["Randomization", "Week 16", "Week 28"],
            "VisitDt": pd.to_datetime(["2021-03-02", "2021-03-04", "2021-03-06"]),
        }
    )


def test_hold_from_visits_holds_the_baseline_backwards_only():
    grid = pd.date_range("2021-03-01", periods=5, freq="D")
    measured = pd.DataFrame(
        {
            "Visit": ["Randomization", "Week 16", "Week 16", "Week 28"],
            "value": [7.0, 8.0, 9.0, np.nan],  # two results of one visit: averaged
        }
    )

    held = hold_from_visits(measured, _visits(), grid, baseline=("Randomization",))
    without_baseline = hold_from_visits(
        measured[1:], _visits(), grid, baseline=("Randomization",)
    )

    assert held.tolist() == [7.0, 7.0, 7.0, 8.5, 8.5]
    assert without_baseline.tolist() == pytest.approx(
        [np.nan, np.nan, np.nan, 8.5, 8.5], nan_ok=True
    )


def test_hold_from_visits_needs_the_date_of_the_visit():
    measured = pd.DataFrame({"Visit": ["Week 40"], "value": [7.0]})

    with pytest.raises(ValueError, match="Week 40"):
        hold_from_visits(
            measured, _visits(), pd.DatetimeIndex(["2021-03-01"]), baseline=()
        )


def test_pump_is_worn_only_between_signs_of_wear():
    signs_of_wear = pd.DatetimeIndex(
        ["2021-03-12 08:00", "2021-03-09 12:00", "2021-03-10 09:00"]  # not in order
    )
    times = pd.DatetimeIndex(
        [
            "2021-03-09 11:55",  # switched on, before the first sign
            "2021-03-09 12:00",
            "2021-03-10 01:00",  # between two signs 21 h apart
            "2021-03-10 09:00",
            "2021-03-11 09:00",  # between two signs 47 h apart
            "2021-03-12 08:00",
            "2021-03-12 08:05",  # after the last sign
        ]
    )

    worn = pump_is_worn(times, signs_of_wear, max_gap=pd.Timedelta("24h"))

    assert worn.tolist() == [False, True, True, True, False, True, False]


def test_pump_is_worn_without_signs_of_wear():
    times = pd.date_range("2021-03-09", periods=3, freq="5min")

    worn = pump_is_worn(times, pd.DatetimeIndex([]), max_gap=pd.Timedelta("24h"))

    assert worn.tolist() == [False, False, False]


def test_has_full_history_needs_every_step_of_the_window():
    known = [True, True, True, False, True, True, True, True]

    # Nothing is known before the first row, so the window has to fill up there too
    assert has_full_history(known, window_steps=3).tolist() == [
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        True,
    ]


def test_has_full_history_shorter_than_the_window():
    assert has_full_history([True, True], window_steps=3).tolist() == [False, False]
