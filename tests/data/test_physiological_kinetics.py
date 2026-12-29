# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Hovorka IOB/COB: exact unit-dose kernels, convolved over a regular grid (#258)."""

import numpy as np
import pandas as pd
import pytest

from src.data.physiological.carb_model.carb_model import (
    CARB_ACTION_WINDOW_MIN,
    HOVORKA_CARB_RATES,
    create_cob_and_carb_availability_cols,
    hovorka_carb_kernels,
)
from src.data.physiological.carb_model.constants import (
    CARB_ABSORPTION,
    CARB_AVAIL_COL,
    CARB_TMAX,
    COB_COL,
)
from src.data.physiological.insulin_model.constants import (
    INSULIN_AVAIL_COL,
    IOB_COL,
    KE,
    TMAX,
)
from src.data.physiological.insulin_model.insulin_model import (
    HOVORKA_INSULIN_RATES,
    INSULIN_ACTION_WINDOW_MIN,
    create_iob_and_ins_availability_cols,
    hovorka_insulin_kernels,
)
from src.data.physiological.kinetics import (
    MAX_ACTION_WINDOW_MIN,
    ON_BOARD_TOLERANCE,
    action_window_min,
    activity_from_iob,
    compartment_kernel,
    convolve_dose_series,
    kernel_length,
    require_regular_grid,
)

TOLERANCE = 1e-9
STEPS_MIN = [1, 5, 7, 10, 15, 30, 60, 240, 400]


# --- Reference: closed-form solutions of the two models ----------------------


def _insulin_closed_form(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(plasma insulin, IOB) at ``t`` minutes after one unit, solved by hand."""
    a, k = 1 / TMAX, KE
    d = k - a
    s1 = np.exp(-a * t)
    s2 = a * t * np.exp(-a * t)
    plasma = a**2 * ((t / d - 1 / d**2) * np.exp(-a * t) + np.exp(-k * t) / d**2)
    return plasma, s1 + s2 + plasma


def _carb_closed_form(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(q2, COB) at ``t`` minutes after one gram, solved by hand."""
    c = 1 / CARB_TMAX
    q1 = CARB_ABSORPTION * np.exp(-c * t)
    q2 = CARB_ABSORPTION * c * t * np.exp(-c * t)
    return q2, q1 + q2


def _sum_of_responses(doses, ts_min, window_min, closed_form):
    """Add up each dose's closed-form response, row by row, within the window."""
    n = len(doses)
    first = np.zeros(n)
    second = np.zeros(n)
    for row, dose in enumerate(doses):
        lag = np.arange(n - row) * ts_min
        lag = lag[lag < window_min]
        availability, on_board = closed_form(lag)
        first[row : row + len(lag)] += dose * availability
        second[row : row + len(lag)] += dose * on_board
    return first, second


def _reference_iob(df: pd.DataFrame, ts_min: int) -> pd.DataFrame:
    expected = df.copy()
    doses = df["dose_units"].to_numpy(dtype=float)
    doses = np.where(doses > 0, doses, 0.0)  # NaN, zero and negative are no dose
    availability, iob = _sum_of_responses(
        doses, ts_min, INSULIN_ACTION_WINDOW_MIN, _insulin_closed_form
    )
    expected[INSULIN_AVAIL_COL] = availability
    expected[IOB_COL] = iob
    return expected


def _reference_cob(df: pd.DataFrame, ts_min: int) -> pd.DataFrame:
    expected = df.copy()
    carbs = np.nan_to_num(df["carbohydrate_g"].to_numpy(dtype=float))
    availability, cob = _sum_of_responses(
        carbs, ts_min, CARB_ACTION_WINDOW_MIN, _carb_closed_form
    )
    expected[COB_COL] = cob
    expected[CARB_AVAIL_COL] = availability
    return expected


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
    return kernel_length(INSULIN_ACTION_WINDOW_MIN, ts_min)


# --- Columns match the sum of each dose's exact response ---------------------


@pytest.mark.parametrize("ts_min", STEPS_MIN)
@pytest.mark.parametrize("seed", [0, 1])
def test_iob_matches_sum_of_exact_responses(ts_min: int, seed: int):
    df = _random_frame(n_rows=4 * _kernel_rows(ts_min) + 7, ts_min=ts_min, seed=seed)
    pd.testing.assert_frame_equal(
        create_iob_and_ins_availability_cols(df, ts_min),
        _reference_iob(df, ts_min),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )


@pytest.mark.parametrize("ts_min", STEPS_MIN)
@pytest.mark.parametrize("seed", [0, 1])
def test_cob_matches_sum_of_exact_responses(ts_min: int, seed: int):
    df = _random_frame(n_rows=4 * _kernel_rows(ts_min) + 7, ts_min=ts_min, seed=seed)
    pd.testing.assert_frame_equal(
        create_cob_and_carb_availability_cols(df, ts_min),
        _reference_cob(df, ts_min),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )


@pytest.mark.parametrize("n_rows", [1, 2, _kernel_rows(5) - 1])
def test_series_shorter_than_kernel(n_rows: int):
    df = _random_frame(n_rows=n_rows, ts_min=5, seed=3)
    df["dose_units"] = np.linspace(0.5, 3.0, n_rows)
    df["carbohydrate_g"] = np.linspace(10.0, 40.0, n_rows)
    pd.testing.assert_frame_equal(
        create_iob_and_ins_availability_cols(df, 5),
        _reference_iob(df, 5),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )
    pd.testing.assert_frame_equal(
        create_cob_and_carb_availability_cols(df, 5),
        _reference_cob(df, 5),
        check_exact=False,
        atol=TOLERANCE,
        rtol=0,
    )


def test_coarse_and_fine_grids_give_the_same_values_at_shared_times():
    fine = _random_frame(n_rows=600, ts_min=5, seed=7)
    fine["dose_units"] = 0.0
    fine["carbohydrate_g"] = np.nan
    fine.iloc[::24, fine.columns.get_loc("dose_units")] = 2.0  # every 2 hours
    fine.iloc[::36, fine.columns.get_loc("carbohydrate_g")] = 30.0  # every 3 hours
    coarse = fine.iloc[::3]  # 15-minute grid; every dose falls on it
    for create_cols, cols in (
        (create_iob_and_ins_availability_cols, [IOB_COL, INSULIN_AVAIL_COL]),
        (create_cob_and_carb_availability_cols, [COB_COL, CARB_AVAIL_COL]),
    ):
        pd.testing.assert_frame_equal(
            create_cols(coarse, 15)[cols],
            create_cols(fine, 5)[cols].iloc[::3],
            check_exact=False,
            atol=TOLERANCE,
            rtol=0,
        )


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


@pytest.mark.parametrize("ts_min", STEPS_MIN)
def test_insulin_kernels_match_closed_form(ts_min: int):
    kernels = hovorka_insulin_kernels(ts_min)
    t = np.arange(len(kernels.iob)) * ts_min
    plasma, iob = _insulin_closed_form(t)
    np.testing.assert_allclose(kernels.iob, iob, rtol=0, atol=1e-12)
    np.testing.assert_allclose(kernels.availability, plasma, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(kernels.activity, activity_from_iob(kernels.iob))


@pytest.mark.parametrize("ts_min", STEPS_MIN)
def test_carb_kernels_match_closed_form(ts_min: int):
    kernels = hovorka_carb_kernels(ts_min)
    t = np.arange(len(kernels.cob)) * ts_min
    q2, cob = _carb_closed_form(t)
    np.testing.assert_allclose(kernels.cob, cob, rtol=0, atol=1e-12)
    np.testing.assert_allclose(kernels.availability, q2, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ts_min", range(1, 61))
def test_kernels_are_physically_valid_at_any_step(ts_min: int):
    insulin = hovorka_insulin_kernels(ts_min)
    carbs = hovorka_carb_kernels(ts_min)
    assert insulin.iob[0] == 1.0 and carbs.cob[0] == CARB_ABSORPTION
    assert insulin.availability[0] == 0.0 and carbs.availability[0] == 0.0
    for on_board in (insulin.iob, carbs.cob):
        assert np.all(np.diff(on_board) < 0)
    assert np.all(insulin.availability >= 0) and np.all(carbs.availability >= 0)


@pytest.mark.parametrize(
    "window_min, closed_form, dose",
    [
        (INSULIN_ACTION_WINDOW_MIN, _insulin_closed_form, 1.0),
        (CARB_ACTION_WINDOW_MIN, _carb_closed_form, CARB_ABSORPTION),
    ],
)
def test_window_ends_when_less_than_one_percent_is_on_board(
    window_min, closed_form, dose
):
    _, on_board = closed_form(np.array([window_min - 1, window_min], dtype=float))
    assert on_board[0] / dose >= ON_BOARD_TOLERANCE > on_board[1] / dose


@pytest.mark.parametrize("ts_min", [1, 5, 7, 60, 400])
@pytest.mark.parametrize(
    "build, window_min",
    [
        (hovorka_insulin_kernels, INSULIN_ACTION_WINDOW_MIN),
        (hovorka_carb_kernels, CARB_ACTION_WINDOW_MIN),
    ],
)
def test_kernels_cover_grid_times_before_the_window(build, window_min, ts_min):
    kernel = build(ts_min)[0]
    assert (len(kernel) - 1) * ts_min < window_min <= len(kernel) * ts_min


@pytest.mark.parametrize("build", [hovorka_insulin_kernels, hovorka_carb_kernels])
@pytest.mark.parametrize("ts_min", [0, -5])
def test_kernel_builders_reject_non_positive_step(build, ts_min):
    with pytest.raises(ValueError, match="positive"):
        build(ts_min)


def test_compartment_kernel_rejects_bad_arguments():
    rates = np.array([[-0.1]])
    with pytest.raises(ValueError, match="positive"):
        compartment_kernel(rates, 0, 3)
    with pytest.raises(ValueError, match="at least 1"):
        compartment_kernel(rates, 5, 0)


def test_action_window_raises_when_dose_never_leaves():
    with pytest.raises(ValueError, match=f"after {MAX_ACTION_WINDOW_MIN} minutes"):
        action_window_min(np.array([[0.0]]))


# --- Read-only rate matrices (#296) -------------------------------------------


def _read_only_rates() -> np.ndarray:
    """A 3-compartment chain, read-only like the model constants.

    scipy 1.11's ``expm`` rejects a read-only matrix only from 3x3 up; smaller
    ones take a path that never asks for a writable buffer.
    """
    rates = np.array(
        [
            [-0.02, 0.0, 0.0],
            [0.02, -0.03, 0.0],
            [0.0, 0.03, -0.1],
        ]
    )
    rates.flags.writeable = False
    return rates


@pytest.fixture
def expm_rejecting_read_only(monkeypatch):
    """Make ``expm`` refuse a read-only matrix, as scipy 1.11.4 does.

    The Moirai environment is held at that scipy by uni2ts' numpy pin. Newer
    scipy accepts a read-only matrix, so without this the tests below could not
    fail in the core environment.
    """
    from src.data.physiological import kinetics

    real_expm = kinetics.expm

    def strict_expm(matrix):
        if not np.asarray(matrix).flags.writeable:
            raise ValueError("buffer source array is read-only")
        return real_expm(matrix)

    monkeypatch.setattr(kinetics, "expm", strict_expm)


def test_action_window_accepts_read_only_rates(expm_rejecting_read_only):
    rates = _read_only_rates()
    assert action_window_min(rates) == action_window_min(rates.copy())
    assert not rates.flags.writeable  # the caller's array is left as it was


def test_compartment_kernel_accepts_read_only_rates(expm_rejecting_read_only):
    rates = _read_only_rates()
    np.testing.assert_array_equal(
        compartment_kernel(rates, 5, 6), compartment_kernel(rates.copy(), 5, 6)
    )
    assert not rates.flags.writeable


def test_model_rate_constants_are_read_only():
    # The two tests above only matter while the constants stay read-only.
    assert not HOVORKA_INSULIN_RATES.flags.writeable
    assert not HOVORKA_CARB_RATES.flags.writeable


def test_cached_kernels_are_read_only():
    kernels = hovorka_insulin_kernels(5)
    with pytest.raises(ValueError):
        kernels.iob[0] = 2.0
    with pytest.raises(ValueError):
        hovorka_carb_kernels(5).cob[0] = 2.0


def test_activity_from_iob_is_clipped_decrement():
    iob = np.array([1.0, 0.7, 0.75, 0.2, 0.0])
    np.testing.assert_allclose(activity_from_iob(iob), [0.0, 0.3, 0.0, 0.55, 0.2])


def test_convolve_dose_series_treats_nan_as_zero_and_keeps_length():
    kernel = np.array([1.0, 0.5, 0.25])
    out = convolve_dose_series(np.array([2.0, np.nan, 0.0, 1.0]), kernel)
    np.testing.assert_allclose(out, [2.0, 1.0, 0.5, 1.0])
