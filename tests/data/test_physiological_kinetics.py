# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""IOB/COB by convolution must match the per-dose Hovorka loop it replaced (#258)."""

import numpy as np
import pandas as pd
import pytest

from src.data.physiological.carb_model.carb_model import (
    calculate_carb_availability_and_cob_single_meal,
    create_cob_and_carb_availability_cols,
    hovorka_carb_kernels,
)
from src.data.physiological.carb_model.constants import (
    CARB_ABSORPTION,
    CARB_AVAIL_COL,
    COB_COL,
    T_ACTION_MAX_MIN,
)
from src.data.physiological.insulin_model.constants import INSULIN_AVAIL_COL, IOB_COL
from src.data.physiological.insulin_model.insulin_model import (
    calculate_insulin_availability_and_iob_single_delivery,
    create_iob_and_ins_availability_cols,
    hovorka_insulin_kernels,
)
from src.data.physiological.kinetics import (
    activity_from_iob,
    convolve_dose_series,
    require_regular_grid,
)

TOLERANCE = 1e-9


# --- Reference: the per-dose loops as they were before #258 -----------------


def _loop_iob(df: pd.DataFrame, ts_min: int) -> pd.DataFrame:
    result_df = df.copy()
    result_df[INSULIN_AVAIL_COL] = 0.0
    result_df[IOB_COL] = 0.0
    mask = (result_df["dose_units"].notna()) & (result_df["dose_units"] > 0)
    for ins_time in result_df.index[mask]:
        insulin_dose = result_df.loc[ins_time, "dose_units"]
        ins_avail, iob, _, _, _ = (
            calculate_insulin_availability_and_iob_single_delivery(
                insulin_dose, ts_min, T_ACTION_MAX_MIN
            )
        )
        time_range = pd.date_range(
            start=ins_time, periods=len(ins_avail), freq=f"{ts_min}min"
        )
        valid_indices = time_range.intersection(result_df.index)
        time_positions = [
            (idx - ins_time).total_seconds() // (ts_min * 60) for idx in valid_indices
        ]
        time_positions = [int(pos) for pos in time_positions if pos < len(ins_avail)]
        valid_indices = valid_indices[: len(time_positions)]
        result_df.loc[valid_indices, INSULIN_AVAIL_COL] += ins_avail[time_positions]
        result_df.loc[valid_indices, IOB_COL] += iob[time_positions]
    return result_df


def _loop_cob(df: pd.DataFrame, ts_min: int) -> pd.DataFrame:
    result_df = df.copy()
    result_df[COB_COL] = 0.0
    result_df[CARB_AVAIL_COL] = 0.0
    for meal_time in result_df.index[result_df["carbohydrate_g"].notna()]:
        meal_value = result_df.loc[meal_time, "carbohydrate_g"]
        meal_avail, cob = calculate_carb_availability_and_cob_single_meal(
            meal_value, CARB_ABSORPTION, ts_min, T_ACTION_MAX_MIN
        )
        time_range = pd.date_range(
            start=meal_time, periods=len(meal_avail), freq=f"{ts_min}min"
        )
        valid_indices = time_range.intersection(result_df.index)
        time_positions = [
            (idx - meal_time).total_seconds() // (ts_min * 60) for idx in valid_indices
        ]
        time_positions = [int(pos) for pos in time_positions if pos < len(meal_avail)]
        valid_indices = valid_indices[: len(time_positions)]
        result_df.loc[valid_indices, CARB_AVAIL_COL] += meal_avail[time_positions]
        result_df.loc[valid_indices, COB_COL] += cob[time_positions]
    return result_df


# --- Fixtures ----------------------------------------------------------------


def _random_frame(n_rows: int, ts_min: int, seed: int) -> pd.DataFrame:
    """A regular grid with sparse doses and meals, plus NaN, zero and negative values."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-03-01 00:00", periods=n_rows, freq=f"{ts_min}min")

    dose = np.where(rng.random(n_rows) < 0.6, rng.gamma(0.5, 0.4, n_rows), 0.0)
    dose[rng.random(n_rows) < 0.15] = np.nan
    dose[rng.random(n_rows) < 0.05] = -1.0  # negative doses are ignored
    dose[rng.integers(0, n_rows, max(1, n_rows // 40))] = rng.uniform(2, 10)

    carbs = np.full(n_rows, np.nan)
    meal_rows = rng.integers(0, n_rows, max(2, n_rows // 30))
    carbs[meal_rows] = rng.uniform(5, 90, len(meal_rows))
    carbs[meal_rows[0]] = 0.0

    return pd.DataFrame(
        {
            "bg_mM": rng.uniform(4, 12, n_rows),
            "dose_units": dose,
            "carbohydrate_g": carbs,
        },
        index=index,
    )


def _kernel_rows(ts_min: int) -> int:
    return T_ACTION_MAX_MIN // ts_min


# --- Equivalence with the per-dose loop --------------------------------------


@pytest.mark.parametrize("ts_min", [1, 5, 15])
@pytest.mark.parametrize("seed", [0, 1])
def test_iob_matches_per_dose_loop(ts_min: int, seed: int):
    df = _random_frame(n_rows=4 * _kernel_rows(ts_min) + 7, ts_min=ts_min, seed=seed)
    expected = _loop_iob(df, ts_min)
    actual = create_iob_and_ins_availability_cols(df, ts_min)
    pd.testing.assert_frame_equal(
        actual, expected, check_exact=False, atol=TOLERANCE, rtol=0
    )


@pytest.mark.parametrize("ts_min", [1, 5, 15])
@pytest.mark.parametrize("seed", [0, 1])
def test_cob_matches_per_meal_loop(ts_min: int, seed: int):
    df = _random_frame(n_rows=4 * _kernel_rows(ts_min) + 7, ts_min=ts_min, seed=seed)
    expected = _loop_cob(df, ts_min)
    actual = create_cob_and_carb_availability_cols(df, ts_min)
    pd.testing.assert_frame_equal(
        actual, expected, check_exact=False, atol=TOLERANCE, rtol=0
    )


@pytest.mark.parametrize("n_rows", [1, 2, _kernel_rows(5) - 1])
def test_series_shorter_than_kernel_matches_loop(n_rows: int):
    df = _random_frame(n_rows=n_rows, ts_min=5, seed=3)
    df["dose_units"] = np.linspace(0.5, 3.0, n_rows)
    df["carbohydrate_g"] = np.linspace(10.0, 40.0, n_rows)
    pd.testing.assert_frame_equal(
        create_iob_and_ins_availability_cols(df, 5),
        _loop_iob(df, 5),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )
    pd.testing.assert_frame_equal(
        create_cob_and_carb_availability_cols(df, 5),
        _loop_cob(df, 5),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )


def test_step_equal_to_window_matches_loop():
    # One kernel entry: the response at the dose instant only.
    ts_min = T_ACTION_MAX_MIN
    df = _random_frame(n_rows=12, ts_min=ts_min, seed=6)
    df["dose_units"] = np.linspace(0.5, 3.0, 12)
    df["carbohydrate_g"] = np.linspace(10.0, 40.0, 12)
    pd.testing.assert_frame_equal(
        create_iob_and_ins_availability_cols(df, ts_min),
        _loop_iob(df, ts_min),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )
    pd.testing.assert_frame_equal(
        create_cob_and_carb_availability_cols(df, ts_min),
        _loop_cob(df, ts_min),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )


@pytest.mark.parametrize("doses", [1.0, np.nan])
@pytest.mark.parametrize(
    "create_cols",
    [create_iob_and_ins_availability_cols, create_cob_and_carb_availability_cols],
)
def test_step_longer_than_window_raises(create_cols, doses: float):
    # The kernel would be empty, so even the dose row would read 0. Raise,
    # also when there is nothing to convolve.
    ts_min = T_ACTION_MAX_MIN + 60
    index = pd.date_range("2024-01-01", periods=4, freq=f"{ts_min}min")
    df = pd.DataFrame({"dose_units": doses, "carbohydrate_g": doses}, index=index)
    with pytest.raises(ValueError, match="longer than the 180-minute action window"):
        create_cols(df, ts_min)


@pytest.mark.parametrize("build", [hovorka_insulin_kernels, hovorka_carb_kernels])
def test_kernel_builders_reject_step_longer_than_window(build):
    with pytest.raises(ValueError, match="longer than the 180-minute action window"):
        build(240, T_ACTION_MAX_MIN)


def test_no_doses_or_meals_gives_zeros():
    df = _random_frame(n_rows=50, ts_min=5, seed=4)
    df["dose_units"] = np.nan
    df["carbohydrate_g"] = 0.0
    iob = create_iob_and_ins_availability_cols(df, 5)
    cob = create_cob_and_carb_availability_cols(df, 5)
    assert (iob[[IOB_COL, INSULIN_AVAIL_COL]] == 0.0).all().all()
    assert (cob[[COB_COL, CARB_AVAIL_COL]] == 0.0).all().all()


def test_empty_frame_gets_empty_columns():
    # The regularizers return freq 0 for an empty frame; that must not fail.
    df = pd.DataFrame(
        {"dose_units": [], "carbohydrate_g": []}, index=pd.DatetimeIndex([])
    )
    iob = create_iob_and_ins_availability_cols(df, 0)
    cob = create_cob_and_carb_availability_cols(df, 0)
    assert iob.empty and {IOB_COL, INSULIN_AVAIL_COL} <= set(iob.columns)
    assert cob.empty and {COB_COL, CARB_AVAIL_COL} <= set(cob.columns)


def test_input_frame_is_not_modified():
    df = _random_frame(n_rows=60, ts_min=5, seed=5)
    before = df.copy()
    create_iob_and_ins_availability_cols(df, 5)
    create_cob_and_carb_availability_cols(df, 5)
    pd.testing.assert_frame_equal(df, before)


# --- Non-regular index -------------------------------------------------------


def _with_index(index: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(index)
    return pd.DataFrame(
        {"dose_units": np.ones(n), "carbohydrate_g": np.full(n, 10.0)}, index=index
    )


NON_REGULAR_INDEXES = {
    "gap": pd.DatetimeIndex(
        ["2024-01-01 00:00", "2024-01-01 00:05", "2024-01-01 00:15"]
    ),
    "duplicate": pd.DatetimeIndex(
        ["2024-01-01 00:00", "2024-01-01 00:05", "2024-01-01 00:05"]
    ),
    "unsorted": pd.DatetimeIndex(
        ["2024-01-01 00:05", "2024-01-01 00:00", "2024-01-01 00:10"]
    ),
    "step_differs_from_ts_min": pd.date_range("2024-01-01", periods=10, freq="1min"),
    "nat": pd.DatetimeIndex(["2024-01-01 00:00", pd.NaT, "2024-01-01 00:10"]),
    "single_nat": pd.DatetimeIndex([pd.NaT]),
}


@pytest.mark.parametrize("name", sorted(NON_REGULAR_INDEXES))
@pytest.mark.parametrize(
    "create_cols",
    [create_iob_and_ins_availability_cols, create_cob_and_carb_availability_cols],
)
def test_non_regular_index_raises(name: str, create_cols):
    df = _with_index(NON_REGULAR_INDEXES[name])
    with pytest.raises(ValueError, match="regular 5-minute grid"):
        create_cols(df, 5)


@pytest.mark.parametrize(
    "create_cols",
    [create_iob_and_ins_availability_cols, create_cob_and_carb_availability_cols],
)
def test_non_datetime_index_raises(create_cols):
    df = pd.DataFrame({"dose_units": [1.0, 2.0], "carbohydrate_g": [1.0, 2.0]})
    with pytest.raises(ValueError, match="datetime index"):
        create_cols(df, 5)


def test_non_positive_step_raises():
    with pytest.raises(ValueError, match="positive"):
        require_regular_grid(pd.date_range("2024-01-01", periods=3, freq="5min"), 0)


def test_tz_aware_grid_is_regular():
    index = pd.date_range("2024-03-10 00:00", periods=48, freq="5min", tz="US/Eastern")
    require_regular_grid(index, 5)  # spans the DST change; UTC steps stay 5 minutes


# --- Kernels and convolution -------------------------------------------------


def test_insulin_kernels_match_unit_dose_simulation():
    avail, iob, _, _, _ = calculate_insulin_availability_and_iob_single_delivery(
        1.0, 5, T_ACTION_MAX_MIN
    )
    kernels = hovorka_insulin_kernels(5, T_ACTION_MAX_MIN)
    np.testing.assert_array_equal(kernels.iob, iob)
    np.testing.assert_array_equal(kernels.availability, avail)
    np.testing.assert_array_equal(kernels.activity, activity_from_iob(iob))
    assert kernels.iob[0] == 1.0


def test_carb_kernels_match_unit_meal_simulation():
    avail, cob = calculate_carb_availability_and_cob_single_meal(
        1.0, CARB_ABSORPTION, 5, T_ACTION_MAX_MIN
    )
    kernels = hovorka_carb_kernels(5, T_ACTION_MAX_MIN)
    np.testing.assert_array_equal(kernels.cob, cob)
    np.testing.assert_array_equal(kernels.availability, avail)


def test_cached_kernels_are_read_only():
    kernels = hovorka_insulin_kernels(5, T_ACTION_MAX_MIN)
    with pytest.raises(ValueError):
        kernels.iob[0] = 2.0
    with pytest.raises(ValueError):
        hovorka_carb_kernels(5, T_ACTION_MAX_MIN).cob[0] = 2.0


def test_activity_from_iob_is_clipped_decrement():
    iob = np.array([1.0, 0.7, 0.75, 0.2, 0.0])
    np.testing.assert_allclose(activity_from_iob(iob), [0.0, 0.3, 0.0, 0.55, 0.2])


def test_convolve_dose_series_treats_nan_as_zero_and_keeps_length():
    kernel = np.array([1.0, 0.5, 0.25])
    out = convolve_dose_series(np.array([2.0, np.nan, 0.0, 1.0]), kernel)
    np.testing.assert_allclose(out, [2.0, 1.0, 0.5, 1.0])
