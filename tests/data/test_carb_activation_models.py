# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Selectable carbohydrate activation models for COB (#216).

The reference curves are computed by another route than ``curves.py``: the
integral of Loop's published absorption rates, and LoopKit 3.0's form of the
parabolic curve against GlucoDyn's.
"""

import logging

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from src.data.physiological.carb_model.carb_model import (
    CARB_MODELS,
    DEFAULT_CARB_MODEL,
    CarbActivationModel,
    as_carb_model,
    carb_kernels,
    create_cob_and_carb_availability_cols,
    hovorka_carb_kernels,
)
from src.data.physiological.carb_model.constants import CARB_AVAIL_COL, COB_COL
from src.data.physiological.kinetics import activity_from_iob
from src.data.preprocessing.feature_engineering import create_physiological_features
from src.data.preprocessing.pipeline import preprocessing_pipeline

Model = CarbActivationModel

#: One of each model, and each kind of parameter.
MODELS = {
    "hovorka": Model("hovorka"),
    "linear": Model("linear", absorption_min=180),
    "piecewise_linear": Model("piecewise_linear", absorption_min=180, delay_min=10),
    "piecewise_linear_odd": Model("piecewise_linear", absorption_min=200, delay_min=7),
    "parabolic_high_gi": Model("parabolic", absorption_min=90),
    "parabolic_low_gi": Model("parabolic", absorption_min=240),
}
CURVES = sorted(set(MODELS) - {"hovorka"})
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
    dose[[3, 20]] = [4.0, 1.5]
    carbs = np.full(n_rows, np.nan)
    carbs[[2, 12, 90]] = [45.0, 12.5, 80.0]  # the first two overlap
    carbs[50] = 0.0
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
    assert DEFAULT_CARB_MODEL == "hovorka"
    assert Model() == Model("hovorka") == as_carb_model("hovorka")
    df = _frame()
    pd.testing.assert_frame_equal(
        create_cob_and_carb_availability_cols(df, 5),
        create_cob_and_carb_availability_cols(df, 5, "hovorka"),
    )
    assert carb_kernels("hovorka", 5) is hovorka_carb_kernels(5)


def test_every_model_name_has_a_test_model():
    assert {model.name for model in MODELS.values()} == set(CARB_MODELS)


@pytest.mark.parametrize("name", ["", "Hovorka", "exponential", "piecewiseLinear"])
def test_unknown_model_name_raises(name: str):
    with pytest.raises(ValueError, match="Unknown carbohydrate activation model"):
        Model(name)
    with pytest.raises(ValueError, match="hovorka, linear, piecewise_linear, parab"):
        create_cob_and_carb_availability_cols(_frame(), 5, name)


@pytest.mark.parametrize("model", [None, 5, ("linear", 180)])
def test_model_must_be_a_name_or_a_model(model):
    with pytest.raises(ValueError, match="a name or a CarbActivationModel"):
        as_carb_model(model)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"name": "hovorka", "absorption_min": 180}, "does not take absorption_min"),
        ({"name": "hovorka", "delay_min": 0}, "does not take delay_min"),
        ({"name": "linear"}, "needs absorption_min"),
        ({"name": "parabolic", "delay_min": 10}, "needs absorption_min"),
        ({"name": "linear", "absorption_min": 0}, "absorption_min must be a positive"),
        ({"name": "linear", "absorption_min": float("nan")}, "positive"),
        ({"name": "linear", "absorption_min": "180"}, "must be a number"),
        (
            {"name": "linear", "absorption_min": 180, "delay_min": -1},
            "delay_min must be a zero or more",
        ),
    ],
)
def test_invalid_parameters_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Model(**kwargs)


@pytest.mark.parametrize("name", ["linear", "piecewise_linear", "parabolic"])
def test_a_bare_curve_name_is_not_enough(name: str):
    # The sources do not fix the absorption time: it belongs to the meal.
    with pytest.raises(ValueError, match="needs absorption_min"):
        create_cob_and_carb_availability_cols(_frame(), 5, name)


def test_parameters_identify_the_curve():
    assert Model("hovorka").identity() == {"model": "hovorka"}
    model = Model("linear", absorption_min=np.int64(180))
    assert model.identity() == {
        "model": "linear",
        "absorption_min": 180.0,
        "delay_min": 0.0,
    }
    assert model == Model("linear", absorption_min=180.0, delay_min=0)
    identities = {tuple(sorted(m.identity().items())) for m in MODELS.values()}
    assert len(identities) == len(MODELS)


# --- Invariants every kernel keeps ---------------------------------------------


@pytest.mark.parametrize("ts_min", STEPS_MIN + [7, 60, 400])
@pytest.mark.parametrize("key", CURVES)
def test_curve_kernels_fall_from_the_whole_meal_to_nothing(key: str, ts_min: int):
    model = MODELS[key]
    kernels = carb_kernels(model, ts_min)
    end = model.absorption_min + model.delay_min
    assert kernels.cob[0] == 1.0 and kernels.cob[-1] == 0.0
    # The last row is the first grid time at or after the end of absorption.
    assert (len(kernels.cob) - 2) * ts_min < end <= (len(kernels.cob) - 1) * ts_min
    assert np.all(np.diff(kernels.cob) <= 0.0)
    # What leaves COB in each step adds up to the meal.
    np.testing.assert_array_equal(
        activity_from_iob(kernels.cob)[1:], kernels.cob[:-1] - kernels.cob[1:]
    )
    assert activity_from_iob(kernels.cob).sum() == pytest.approx(1.0, abs=1e-12)
    assert not kernels.cob.flags.writeable
    assert kernels.availability is None


@pytest.mark.parametrize("ts_min", [0, -5])
@pytest.mark.parametrize("key", sorted(MODELS))
def test_kernels_reject_a_non_positive_step(key: str, ts_min: int):
    with pytest.raises(ValueError, match="positive"):
        carb_kernels(MODELS[key], ts_min)


# --- Each model's curve ----------------------------------------------------------


def _loop_piecewise_rate(p: float) -> float:
    """LoopAlgorithm ``PiecewiseLinearAbsorption.percentRateAtPercentTime``."""
    scale = 2.0 / (1.0 + 0.5 - 0.15)
    if 0 < p < 0.15:
        return scale * p / 0.15
    if 0.15 <= p < 0.5:
        return scale
    if 0.5 <= p < 1:
        return scale * ((1.0 - p) / (1.0 - 0.5))
    return 0.0


def test_piecewise_linear_is_the_integral_of_loops_rate():
    cob = carb_kernels(Model("piecewise_linear", absorption_min=180), 5).cob
    expected = [
        1.0 - quad(_loop_piecewise_rate, 0, p, points=[0.15, 0.5])[0]
        for p in np.arange(len(cob)) * 5 / 180
    ]
    np.testing.assert_allclose(cob, expected, rtol=0, atol=1e-9)


def test_piecewise_linear_rate_rises_holds_and_falls():
    # Over 200 minutes: rises to minute 30, holds to minute 100, falls to 200.
    rate = activity_from_iob(
        carb_kernels(Model("piecewise_linear", absorption_min=200), 1).cob
    )
    assert np.all(np.diff(rate[1:31]) > 0)
    np.testing.assert_allclose(rate[31:101], 2 / 1.35 / 200, rtol=0, atol=1e-12)
    assert np.all(np.diff(rate[101:201]) < 0)


def _loopkit_parabolic_absorbed(p: float) -> float:
    """LoopKit 3.0 ``ParabolicAbsorption.percentAbsorptionAtPercentTime``."""
    if p < 0.0:
        return 0.0
    if p <= 0.5:
        return 2.0 * p**2
    if p < 1.0:
        return -1.0 + 2.0 * p * (2.0 - p)
    return 1.0


@pytest.mark.parametrize("absorption_min", [90, 180, 240])  # GlucoDyn's three
def test_parabolic_matches_loopkit(absorption_min: int):
    cob = carb_kernels(Model("parabolic", absorption_min=absorption_min), 1).cob
    expected = [
        1.0 - _loopkit_parabolic_absorbed(minute / absorption_min)
        for minute in range(absorption_min + 1)
    ]
    np.testing.assert_allclose(cob, expected, rtol=0, atol=1e-12)
    # The rate peaks, and half the meal is gone, at half the absorption time.
    half = absorption_min // 2
    assert int(np.argmax(np.round(activity_from_iob(cob), 12))) in (half, half + 1)
    assert cob[half] == pytest.approx(0.5)


def test_linear_absorbs_at_a_constant_rate():
    cob = carb_kernels(Model("linear", absorption_min=180), 5).cob
    np.testing.assert_allclose(cob, 1 - np.arange(37) / 36, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["linear", "piecewise_linear", "parabolic"])
def test_delay_shifts_the_curve(name: str):
    plain = carb_kernels(Model(name, absorption_min=180), 5).cob
    delayed = carb_kernels(Model(name, absorption_min=180, delay_min=10), 5).cob
    np.testing.assert_array_equal(delayed[:2], [1.0, 1.0])
    np.testing.assert_array_equal(delayed[2:], plain)


# --- The feature columns ---------------------------------------------------------


def _sum_of_responses(carbs: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    total = np.zeros(len(carbs))
    for row, grams in enumerate(np.nan_to_num(carbs)):
        reach = min(len(kernel), len(carbs) - row)
        total[row : row + reach] += grams * kernel[:reach]
    return total


@pytest.mark.parametrize("ts_min", [5, 15])
@pytest.mark.parametrize("key", CURVES)
def test_curve_model_columns(key: str, ts_min: int):
    df = _frame(ts_min=ts_min)
    out = create_cob_and_carb_availability_cols(df, ts_min, MODELS[key])
    expected = _sum_of_responses(
        df["carbohydrate_g"].to_numpy(), carb_kernels(MODELS[key], ts_min).cob
    )
    np.testing.assert_allclose(out[COB_COL].to_numpy(), expected, rtol=0, atol=1e-10)
    # The curves count the whole meal; Hovorka counts 80% of it.
    assert out[COB_COL].iloc[2] == pytest.approx(45.0)
    # The curve models have no gut compartments.
    assert out[CARB_AVAIL_COL].isna().all()
    assert list(out.columns) == [*df.columns, COB_COL, CARB_AVAIL_COL]
    pd.testing.assert_frame_equal(out[df.columns], df)


def test_curve_model_without_rows_or_a_regular_grid():
    model = MODELS["linear"]
    empty = pd.DataFrame({"carbohydrate_g": []}, index=pd.DatetimeIndex([]))
    out = create_cob_and_carb_availability_cols(empty, 0, model)
    assert out.empty and {COB_COL, CARB_AVAIL_COL} <= set(out.columns)
    with pytest.raises(ValueError, match="regular 5-minute grid"):
        create_cob_and_carb_availability_cols(
            _frame().drop(index=_frame().index[5]), 5, model
        )


@pytest.mark.parametrize("key", ["linear", "piecewise_linear", "parabolic_high_gi"])
def test_pipeline_uses_the_chosen_carb_model(key: str):
    model = MODELS[key]
    default = preprocessing_pipeline("p1", _frame(), use_aggregation=True)
    chosen = preprocessing_pipeline(
        "p1", _frame(), use_aggregation=True, carb_model=model
    )
    assert list(chosen.columns) == list(default.columns)
    expected = _sum_of_responses(
        _frame()["carbohydrate_g"].to_numpy(), carb_kernels(model, 5).cob
    )
    np.testing.assert_allclose(
        chosen["cob"].to_numpy(), np.round(expected, 2), rtol=0, atol=1e-9
    )
    assert chosen["carb_availability"].isna().all()
    assert default["carb_availability"].notna().all()
    # Nothing but the two carbohydrate columns depends on the carb model.
    others = [c for c in default.columns if c not in ("cob", "carb_availability")]
    pd.testing.assert_frame_equal(chosen[others], default[others])


def test_pipeline_rejects_a_curve_without_an_absorption_time():
    cgm_only = _frame()[["patient_id", "bg_mM"]]
    with pytest.raises(ValueError, match="needs absorption_min"):
        create_physiological_features(
            cgm_only, use_aggregation=True, carb_model="linear"
        )
