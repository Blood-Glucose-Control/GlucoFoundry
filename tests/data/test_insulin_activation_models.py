# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Selectable insulin activation models for IOB (#216).

The reference values are typed in from the sources a second time, or computed
by another route (numerical integration of the published activity curve, the
GlucoDyn percentage form of the Walsh fits), so they do not come from
``curves.py``.
"""

import logging

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from src.data.physiological.insulin_model.constants import INSULIN_AVAIL_COL, IOB_COL
from src.data.physiological.insulin_model.curves import (
    EXPONENTIAL_PRESETS,
    WALSH_POLYNOMIALS,
)
from src.data.physiological.insulin_model.insulin_model import (
    DEFAULT_INSULIN_MODEL,
    INSULIN_MODELS,
    InsulinActivationModel,
    as_insulin_model,
    create_iob_and_ins_availability_cols,
    hovorka_insulin_kernels,
    insulin_kernels,
)
from src.data.physiological.kinetics import curve_kernel
from src.data.preprocessing.feature_engineering import create_physiological_features
from src.data.preprocessing.pipeline import preprocessing_pipeline

Model = InsulinActivationModel

#: One of each model, and each kind of parameter.
MODELS = {
    "hovorka": Model("hovorka"),
    "bilinear_3h": Model("bilinear"),
    "bilinear_5h": Model("bilinear", dia_min=300),
    "exponential_openaps": Model("exponential", preset="openaps_rapid_acting"),
    "exponential_loop": Model("exponential", preset="loop_rapid_acting_adult"),
    "exponential_custom": Model("exponential", peak_min=60, dia_min=420, delay_min=7),
    "walsh_3h": Model("walsh", dia_min=180),
    "walsh_4h": Model("walsh", dia_min=240),
    "walsh_5h": Model("walsh", dia_min=300, delay_min=10),
    "walsh_6h": Model("walsh", dia_min=360),
}
#: The largest total rise of IOB after a dose, per unit. The compartment model
#: and the exponential curve never rise. The bilinear quadratics and the Walsh
#: fits rise a little where their sources' rounded coefficients do.
MAX_TOTAL_RISE = {"hovorka": 0.0, "exponential": 0.0, "bilinear": 2e-4, "walsh": 3e-3}
STEPS_MIN = [1, 5, 15]


@pytest.fixture(autouse=True)
def _quiet_pipeline_logging():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _frame(n_rows: int = 200, ts_min: int = 5) -> pd.DataFrame:
    index = pd.date_range(
        "2024-03-01", periods=n_rows, freq=f"{ts_min}min", name="datetime"
    )
    dose = np.zeros(n_rows)
    dose[[3, 20, 21, 90]] = [4.0, 1.5, 0.35, 6.25]
    dose[40] = np.nan
    dose[41] = -2.0  # negative doses are ignored
    carbs = np.full(n_rows, np.nan)
    carbs[[2, 30]] = [45.0, 12.5]
    return pd.DataFrame(
        {
            "patient_id": "p1",
            "bg_mM": 6.0 + np.sin(np.arange(n_rows) / 9.0),
            "dose_units": dose,
            "carbohydrate_g": carbs,
        },
        index=index,
    )


# --- Choosing and checking a model --------------------------------------------


def test_default_model_is_hovorka():
    assert DEFAULT_INSULIN_MODEL == "hovorka"
    assert Model() == Model("hovorka") == as_insulin_model("hovorka")


def test_default_argument_equals_naming_hovorka():
    df = _frame()
    default = create_iob_and_ins_availability_cols(df, 5)
    pd.testing.assert_frame_equal(
        default, create_iob_and_ins_availability_cols(df, 5, "hovorka")
    )
    pd.testing.assert_frame_equal(
        default, create_iob_and_ins_availability_cols(df, 5, Model("hovorka"))
    )


@pytest.mark.parametrize("name", ["", "Hovorka", "loop_openaps", "wilinska", "exp"])
def test_unknown_model_name_raises(name: str):
    with pytest.raises(ValueError, match="Unknown insulin activation model"):
        Model(name)
    with pytest.raises(ValueError, match="hovorka, bilinear, exponential, walsh"):
        create_iob_and_ins_availability_cols(_frame(), 5, name)


@pytest.mark.parametrize("model", [None, 5, ("exponential", 75, 300)])
def test_model_must_be_a_name_or_a_model(model):
    with pytest.raises(ValueError, match="a name or an InsulinActivationModel"):
        as_insulin_model(model)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": "hovorka", "dia_min": 300}, "does not take dia_min"),
        ({"name": "hovorka", "preset": "loop_fiasp"}, "does not take preset"),
        ({"name": "bilinear", "peak_min": 75}, "does not take peak_min"),
        ({"name": "bilinear", "delay_min": 10}, "does not take delay_min"),
        ({"name": "bilinear", "dia_min": 120}, "at least 180"),
        ({"name": "walsh"}, r"dia_min of \[180, 240, 300, 360\]"),
        ({"name": "walsh", "dia_min": 210}, r"dia_min of \[180, 240, 300, 360\]"),
        ({"name": "walsh", "dia_min": 300, "peak_min": 75}, "does not take peak_min"),
        ({"name": "exponential"}, "needs a preset, or peak_min and dia_min"),
        ({"name": "exponential", "peak_min": 75}, "missing dia_min"),
        ({"name": "exponential", "dia_min": 300}, "missing peak_min"),
        ({"name": "exponential", "preset": "humalog"}, "Unknown exponential preset"),
        (
            {"name": "exponential", "preset": "loop_fiasp", "dia_min": 300},
            "not both",
        ),
        (
            {"name": "exponential", "peak_min": 150, "dia_min": 300},
            r"greater than 2 \* peak_min",
        ),
        ({"name": "exponential", "peak_min": 0, "dia_min": 300}, "positive"),
        ({"name": "exponential", "peak_min": 75, "dia_min": -300}, "positive"),
        (
            {"name": "exponential", "peak_min": 75, "dia_min": float("inf")},
            "positive",
        ),
        (
            {"name": "exponential", "peak_min": 75, "dia_min": 300, "delay_min": -1},
            "zero or more",
        ),
        ({"name": "exponential", "peak_min": "75", "dia_min": 300}, "number"),
        ({"name": "exponential", "peak_min": True, "dia_min": 300}, "number"),
    ],
)
def test_invalid_parameters_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Model(**kwargs)


def test_a_bare_name_cannot_choose_a_model_that_needs_parameters():
    with pytest.raises(ValueError, match="needs a preset"):
        create_iob_and_ins_availability_cols(_frame(), 5, "exponential")
    with pytest.raises(ValueError, match="dia_min"):
        create_iob_and_ins_availability_cols(_frame(), 5, "walsh")
    # The bilinear curve is defined at a DIA, so its name alone is enough.
    assert as_insulin_model("bilinear").dia_min == 180


def test_parameters_are_filled_in_and_identify_the_curve():
    assert Model("hovorka").identity() == {"model": "hovorka"}
    assert Model("bilinear").identity() == {"model": "bilinear", "dia_min": 180.0}
    assert Model("walsh", dia_min=240).identity() == {
        "model": "walsh",
        "dia_min": 240.0,
        "delay_min": 0.0,
    }
    preset = Model("exponential", preset="loop_fiasp")
    explicit = Model("exponential", peak_min=55, dia_min=360, delay_min=10)
    assert preset.identity() == {
        "model": "exponential",
        "dia_min": 360.0,
        "peak_min": 55.0,
        "delay_min": 10.0,
    }
    # The same numbers are the same curve, with or without the preset's name.
    assert preset == explicit and hash(preset) == hash(explicit)
    assert preset.identity() == explicit.identity()
    assert insulin_kernels(preset, 5) is insulin_kernels(explicit, 5)
    assert Model("exponential", peak_min=55, dia_min=360).delay_min == 0.0


def test_numpy_numbers_are_numbers_of_minutes():
    # HPO samplers and DataFrame cells hand over NumPy scalars.
    from_numpy = Model("exponential", peak_min=np.int64(75), dia_min=np.float32(300))
    assert from_numpy == Model("exponential", peak_min=75, dia_min=300)
    assert type(from_numpy.peak_min) is float and type(from_numpy.dia_min) is float


def test_exponential_presets_are_the_published_ones():
    # oref0 lib/iob/total.js curveDefaults and the OpenAPS IOB documentation;
    # LoopKit ExponentialInsulinModelPreset.swift. (peak, DIA, delay) in minutes.
    assert {name: tuple(preset) for name, preset in EXPONENTIAL_PRESETS.items()} == {
        "openaps_rapid_acting": (75, 300, 0),
        "openaps_ultra_rapid": (55, 300, 0),
        "loop_rapid_acting_adult": (75, 360, 10),
        "loop_rapid_acting_child": (65, 360, 10),
        "loop_fiasp": (55, 360, 10),
        "loop_lyumjev": (55, 360, 10),
        "loop_afrezza": (29, 300, 10),
    }


def test_every_model_name_has_a_test_model():
    assert {model.name for model in MODELS.values()} == set(INSULIN_MODELS)


# --- Invariants every kernel keeps ---------------------------------------------


@pytest.mark.parametrize("ts_min", STEPS_MIN)
@pytest.mark.parametrize("key", sorted(MODELS))
def test_activity_is_the_decrement_of_iob(key: str, ts_min: int):
    kernels = insulin_kernels(MODELS[key], ts_min)
    decrement = np.empty_like(kernels.iob)
    decrement[0] = 0.0
    decrement[1:] = kernels.iob[:-1] - kernels.iob[1:]
    # activity[t] = iob[t-1] - iob[t]; a rise of IOB counts as no activity.
    np.testing.assert_array_equal(kernels.activity, np.clip(decrement, 0.0, None))
    rise = -decrement[decrement < 0].sum()
    assert rise <= MAX_TOTAL_RISE[MODELS[key].name]


@pytest.mark.parametrize("ts_min", STEPS_MIN)
@pytest.mark.parametrize("key", sorted(MODELS))
def test_kernel_starts_at_the_full_dose_and_stays_in_range(key: str, ts_min: int):
    kernels = insulin_kernels(MODELS[key], ts_min)
    assert kernels.iob[0] == 1.0 and kernels.activity[0] == 0.0
    assert np.all((kernels.iob >= 0.0) & (kernels.iob <= 1.0))
    assert np.all(kernels.activity >= 0.0)
    for kernel in (kernels.iob, kernels.activity):
        assert not kernel.flags.writeable


@pytest.mark.parametrize("ts_min", STEPS_MIN + [7, 60, 400])
@pytest.mark.parametrize("key", sorted(MODELS))
def test_mass_balance_activity_accounts_for_the_dose(key: str, ts_min: int):
    model = MODELS[key]
    kernels = insulin_kernels(model, ts_min)
    absorbed = kernels.activity.sum()
    if model.name == "hovorka":
        # The kernel covers the grid times before the action window, which ends
        # with 1% on board; what is on board at its last row is not counted.
        np.testing.assert_allclose(absorbed, 1.0 - kernels.iob[-1], rtol=0, atol=1e-12)
        if ts_min <= 15:
            assert 0.98 < absorbed < 1.0
    else:
        assert kernels.iob[-1] == 0.0
        assert 1.0 - 1e-12 <= absorbed <= 1.0 + MAX_TOTAL_RISE[model.name]


@pytest.mark.parametrize("key", ["hovorka", "exponential_loop", "exponential_custom"])
def test_series_mass_balance_holds_row_by_row(key: str):
    # iob[t] = iob[t-1] - activity[t] + dose[t], for the models whose IOB never rises.
    rng = np.random.default_rng(11)
    n = 400
    dose = np.where(rng.random(n) < 0.1, rng.uniform(0.2, 8.0, n), 0.0)
    kernels = insulin_kernels(MODELS[key], 5)
    iob = np.convolve(dose, kernels.iob)[:n]
    activity = np.convolve(dose, kernels.activity)[:n]
    # Past the kernel's end, what is still on board at its last row is dropped.
    dropped = np.zeros(n)
    dropped[len(kernels.iob) :] = dose[: n - len(kernels.iob)] * kernels.iob[-1]
    np.testing.assert_allclose(
        iob[1:], iob[:-1] - activity[1:] + dose[1:] - dropped[1:], rtol=0, atol=1e-9
    )


# --- Each model's curve ----------------------------------------------------------


def _exponential_activity(t: float, tp: float, td: float) -> float:
    """dm61's activity curve Ia(t), from LoopKit/Loop issue 388."""
    tau = tp * (1 - tp / td) / (1 - 2 * tp / td)
    a = 2 * tau / td
    s = 1 / (1 - a + (1 + a) * np.exp(-td / tau))
    return (s / tau**2) * t * (1 - t / td) * np.exp(-t / tau)


@pytest.mark.parametrize("preset", sorted(EXPONENTIAL_PRESETS))
def test_exponential_iob_is_one_minus_the_integral_of_activity(preset: str):
    peak, dia, delay = EXPONENTIAL_PRESETS[preset]
    kernels = insulin_kernels(Model("exponential", preset=preset), 5)
    t = np.arange(len(kernels.iob)) * 5.0 - delay
    expected = np.ones_like(t)
    for k, minutes in enumerate(t):
        if minutes >= dia:
            expected[k] = 0.0
        elif minutes > 0:
            expected[k] = 1.0 - quad(_exponential_activity, 0, minutes, (peak, dia))[0]
    np.testing.assert_allclose(kernels.iob, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("preset", sorted(EXPONENTIAL_PRESETS))
def test_exponential_peak_and_end(preset: str):
    peak, dia, delay = EXPONENTIAL_PRESETS[preset]
    kernels = insulin_kernels(Model("exponential", preset=preset), 1)
    # Fully on board through the delay, then gone exactly at delay + DIA.
    assert np.all(kernels.iob[: int(delay) + 1] == 1.0)
    assert kernels.iob[int(delay) + 1] < 1.0
    assert kernels.iob[int(delay + dia) - 1] > 0.0
    assert kernels.iob[int(delay + dia)] == 0.0
    assert len(kernels.iob) == int(delay + dia) + 1
    # activity[k] covers the minute ending at k, so the largest one ends at or
    # one minute after the peak.
    assert int(np.argmax(kernels.activity)) in (delay + peak, delay + peak + 1)


def test_exponential_peak_moves_with_peak_min_and_tail_with_dia_min():
    def kernel(peak_min, dia_min):
        return insulin_kernels(
            Model("exponential", peak_min=peak_min, dia_min=dia_min), 1
        )

    assert int(np.argmax(kernel(45, 300).activity)) in (45, 46)
    assert int(np.argmax(kernel(90, 300).activity)) in (90, 91)
    assert len(kernel(75, 300).iob) == 301 and len(kernel(75, 480).iob) == 481
    # A longer DIA leaves more on board at the same time.
    assert kernel(75, 480).iob[240] > kernel(75, 300).iob[240] > 0


def test_delay_shifts_the_curve():
    plain = insulin_kernels(Model("exponential", peak_min=75, dia_min=300), 5)
    delayed = insulin_kernels(
        Model("exponential", peak_min=75, dia_min=300, delay_min=10), 5
    )
    np.testing.assert_array_equal(delayed.iob[:2], [1.0, 1.0])
    np.testing.assert_array_equal(delayed.iob[2:], plain.iob)


def test_bilinear_matches_the_openaps_description():
    kernels = insulin_kernels("bilinear", 1)
    # OpenAPS documentation, DIA of 3 hours: "about 70 percent of insulin is
    # still available an hour after an insulin dosage, and about 17 percent is
    # still available two hours afterwards", and activity peaks at 75 minutes.
    assert kernels.iob[60] == pytest.approx(0.70, abs=0.02)
    assert kernels.iob[120] == pytest.approx(0.17, abs=0.01)
    assert int(np.argmax(kernels.activity)) == 75
    # oref0's two quadratics, evaluated by hand at 60 and 120 minutes.
    x1, x2 = 60 / 5 + 1, (120 - 75) / 5
    assert kernels.iob[60] == pytest.approx(-0.001852 * x1**2 + 0.001852 * x1 + 1)
    assert kernels.iob[120] == pytest.approx(0.001323 * x2**2 - 0.054233 * x2 + 0.55556)
    assert kernels.iob[179] < 0.001 and kernels.iob[180] == 0.0
    assert len(kernels.iob) == 181


def test_bilinear_scales_in_time_with_dia():
    # oref0 scales the minutes since the dose by 3 hours / DIA, so the peak
    # moves to 75 * DIA / 180 and the curve is the 3-hour one stretched.
    three_hours = insulin_kernels("bilinear", 5)
    six_hours = insulin_kernels(Model("bilinear", dia_min=360), 10)
    np.testing.assert_allclose(six_hours.iob, three_hours.iob, rtol=0, atol=1e-12)
    four_hours = insulin_kernels(Model("bilinear", dia_min=240), 1)
    assert int(np.argmax(four_hours.activity)) == 100  # the documentation's example
    assert four_hours.iob[230] > 0.0 and four_hours.iob[240] == 0.0


def test_bilinear_quadratic_dips_below_zero_before_the_end():
    # oref0's second quadratic is negative from 175.4 to 179.6 scaled minutes
    # (down to -0.0002) and is clipped to 0 there.
    kernels = insulin_kernels("bilinear", 1)
    assert kernels.iob[175] > 0.0
    assert np.all(kernels.iob[176:180] == 0.0)


def _glucodyn_iob_percent(g: float, idur: int) -> float:
    """GlucoDyn gd5.html ``iob(g, idur)``: percent on board ``g`` minutes after a bolus."""
    if g <= 0.0:
        return 100.0
    if g >= idur * 60.0:
        return 0.0
    if idur == 3:
        return (
            -3.203e-7 * g**4 + 1.354e-4 * g**3 - 1.759e-2 * g**2 + 9.255e-2 * g + 99.951
        )
    if idur == 4:
        return -3.31e-8 * g**4 + 2.53e-5 * g**3 - 5.51e-3 * g**2 - 9.086e-2 * g + 99.95
    if idur == 5:
        return -2.95e-8 * g**4 + 2.32e-5 * g**3 - 5.55e-3 * g**2 + 4.49e-2 * g + 99.3
    return -1.493e-8 * g**4 + 1.413e-5 * g**3 - 4.095e-3 * g**2 + 6.365e-2 * g + 99.7


@pytest.mark.parametrize("hours", [3, 4, 5, 6])
@pytest.mark.parametrize("ts_min", [1, 5])
def test_walsh_matches_glucodyn(hours: int, ts_min: int):
    kernels = insulin_kernels(Model("walsh", dia_min=hours * 60), ts_min)
    minutes = np.arange(len(kernels.iob)) * ts_min
    expected = np.array([_glucodyn_iob_percent(g, hours) for g in minutes]) / 100
    np.testing.assert_allclose(
        kernels.iob, np.clip(expected, 0.0, 1.0), rtol=0, atol=1e-12
    )
    assert set(WALSH_POLYNOMIALS) == {180, 240, 300, 360}


@pytest.mark.parametrize("hours, peak_minute", [(3, 61), (4, 97), (5, 111), (6, 135)])
def test_walsh_peak_and_tail(hours: int, peak_minute: int):
    dia = hours * 60
    kernels = insulin_kernels(Model("walsh", dia_min=dia), 1)
    # The fits start below 1 (0.993 for 5 hours), so the first minute takes a
    # step down that is not part of the curve's shape; the same goes for the
    # cut to 0 at the DIA. The peak is looked for between the two.
    peak = 15 + int(np.argmax(kernels.activity[15:dia]))
    assert abs(peak - peak_minute) <= 1
    # Less than 1% is on board in the last minute, and nothing from the DIA on.
    assert 0.0 < kernels.iob[dia - 1] < 0.01
    assert kernels.iob[dia] == 0.0 and len(kernels.iob) == dia + 1
    # Half the dose is gone between 30% and 50% of the DIA.
    half_gone = int(np.argmax(kernels.iob < 0.5))
    assert 0.3 * dia < half_gone < 0.5 * dia


def test_longer_walsh_dia_keeps_more_on_board():
    at_two_hours = [
        insulin_kernels(Model("walsh", dia_min=dia), 5).iob[24]
        for dia in (180, 240, 300, 360)
    ]
    assert at_two_hours == sorted(at_two_hours)


def test_models_differ_from_each_other():
    at_one_hour = {
        key: round(float(insulin_kernels(model, 5).iob[12]), 6)
        for key, model in MODELS.items()
    }
    assert len(set(at_one_hour.values())) == len(at_one_hour)


# --- curve_kernel ----------------------------------------------------------------


def test_curve_kernel_samples_and_clips():
    def line(t):
        return 1.2 - 0.02 * t  # above 1 until t = 10, below 0 from t = 60

    kernel = curve_kernel(line, 80, 10)
    np.testing.assert_allclose(kernel, [1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0, 0.0])
    delayed = curve_kernel(line, 80, 10, delay_min=15)
    np.testing.assert_allclose(delayed[:4], [1.0, 1.0, 1.0, 0.9])
    assert delayed[-1] == 0.0 and len(delayed) == 11


def test_curve_kernel_with_a_step_longer_than_the_action():
    np.testing.assert_array_equal(curve_kernel(lambda t: 0.5 + 0 * t, 30, 60), [1, 0])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"duration_min": 0, "ts_min": 5}, "duration_min"),
        ({"duration_min": 60, "ts_min": 0}, "ts_min"),
        ({"duration_min": 60, "ts_min": 5, "delay_min": -1}, "delay_min"),
    ],
)
def test_curve_kernel_rejects_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        curve_kernel(lambda t: t, **kwargs)


@pytest.mark.parametrize("ts_min", [0, -5])
@pytest.mark.parametrize("key", sorted(MODELS))
def test_kernels_reject_a_non_positive_step(key: str, ts_min: int):
    with pytest.raises(ValueError, match="positive"):
        insulin_kernels(MODELS[key], ts_min)


def test_hovorka_kernels_are_the_same_object_by_name_or_builder():
    assert insulin_kernels("hovorka", 5) is hovorka_insulin_kernels(5)
    assert insulin_kernels("hovorka", 5).availability is not None
    assert insulin_kernels("bilinear", 5).availability is None


# --- The feature column ----------------------------------------------------------


def _sum_of_responses(doses: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    total = np.zeros(len(doses))
    for row, dose in enumerate(doses):
        if dose > 0:
            reach = min(len(kernel), len(doses) - row)
            total[row : row + reach] += dose * kernel[:reach]
    return total


@pytest.mark.parametrize("ts_min", [5, 15])
@pytest.mark.parametrize("key", sorted(set(MODELS) - {"hovorka"}))
def test_curve_model_columns(key: str, ts_min: int):
    df = _frame(ts_min=ts_min)
    out = create_iob_and_ins_availability_cols(df, ts_min, MODELS[key])
    expected = _sum_of_responses(
        df["dose_units"].to_numpy(), insulin_kernels(MODELS[key], ts_min).iob
    )
    np.testing.assert_allclose(out[IOB_COL].to_numpy(), expected, rtol=0, atol=1e-12)
    # The curve models have no plasma compartment.
    assert out[INSULIN_AVAIL_COL].isna().all()
    assert list(out.columns) == [*df.columns, INSULIN_AVAIL_COL, IOB_COL]
    pd.testing.assert_frame_equal(out[df.columns], df)


@pytest.mark.parametrize("key", sorted(set(MODELS) - {"hovorka"}))
def test_curve_model_gives_the_same_values_on_a_coarser_grid(key: str):
    fine = _frame(n_rows=300, ts_min=5)
    fine["dose_units"] = 0.0
    fine.iloc[::24, fine.columns.get_loc("dose_units")] = 2.0  # every 2 hours
    coarse = fine.iloc[::3]  # 15-minute grid; every dose falls on it
    pd.testing.assert_series_equal(
        create_iob_and_ins_availability_cols(coarse, 15, MODELS[key])[IOB_COL],
        create_iob_and_ins_availability_cols(fine, 5, MODELS[key])[IOB_COL].iloc[::3],
        check_exact=False,
        atol=1e-12,
        rtol=0,
    )


def test_curve_model_without_doses_or_rows():
    model = MODELS["exponential_loop"]
    df = _frame()
    df["dose_units"] = np.nan
    out = create_iob_and_ins_availability_cols(df, 5, model)
    assert (out[IOB_COL] == 0.0).all() and out[INSULIN_AVAIL_COL].isna().all()

    empty = pd.DataFrame({"dose_units": []}, index=pd.DatetimeIndex([]))
    out = create_iob_and_ins_availability_cols(empty, 0, model)
    assert out.empty and {IOB_COL, INSULIN_AVAIL_COL} <= set(out.columns)


def test_curve_model_still_needs_a_regular_grid():
    df = _frame().drop(index=_frame().index[5])
    with pytest.raises(ValueError, match="regular 5-minute grid"):
        create_iob_and_ins_availability_cols(df, 5, MODELS["walsh_4h"])


# --- Through feature engineering and the pipeline --------------------------------


@pytest.mark.parametrize("key", ["exponential_loop", "bilinear_5h", "walsh_5h"])
def test_pipeline_uses_the_chosen_insulin_model(key: str):
    model = MODELS[key]
    default = preprocessing_pipeline("p1", _frame(), use_aggregation=True)
    chosen = preprocessing_pipeline(
        "p1", _frame(), use_aggregation=True, insulin_model=model
    )
    assert list(chosen.columns) == list(default.columns)
    expected = _sum_of_responses(
        _frame()["dose_units"].to_numpy(), insulin_kernels(model, 5).iob
    )
    np.testing.assert_allclose(
        chosen["iob"].to_numpy(), np.round(expected, 2), rtol=0, atol=1e-9
    )
    assert not np.allclose(chosen["iob"], default["iob"])
    assert chosen["insulin_availability"].isna().all()
    assert default["insulin_availability"].notna().all()
    # Nothing but the two insulin columns depends on the insulin model.
    others = [c for c in default.columns if c not in ("iob", "insulin_availability")]
    pd.testing.assert_frame_equal(chosen[others], default[others])


def test_pipeline_default_equals_naming_the_defaults():
    default = preprocessing_pipeline("p1", _frame(), use_aggregation=True)
    named = preprocessing_pipeline(
        "p1",
        _frame(),
        use_aggregation=True,
        insulin_model="hovorka",
        carb_model="hovorka",
    )
    pd.testing.assert_frame_equal(default, named)
    pd.testing.assert_frame_equal(
        default,
        create_physiological_features(
            _frame(), use_aggregation=True, insulin_model=Model("hovorka")
        ),
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"insulin_model": "loop_openaps"}, "Unknown insulin activation model"),
        ({"insulin_model": "exponential"}, "needs a preset"),
        ({"carb_model": "exponential"}, "Unknown carbohydrate activation model"),
        ({"carb_model": None}, "a name or a CarbActivationModel"),
    ],
)
def test_pipeline_rejects_an_invalid_model_even_without_doses_or_meals(kwargs, message):
    cgm_only = _frame()[["patient_id", "bg_mM"]]
    with pytest.raises(ValueError, match=message):
        preprocessing_pipeline("p1", cgm_only, use_aggregation=True, **kwargs)
    with pytest.raises(ValueError, match=message):
        create_physiological_features(cgm_only, use_aggregation=True, **kwargs)
