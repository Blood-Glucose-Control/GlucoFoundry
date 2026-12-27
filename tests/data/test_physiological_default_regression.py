# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The default activation model gives the IOB/COB values it gave before #216.

The expected numbers were printed from the code as it was before the ``model``
argument existed (Hovorka only), so they do not come from the code under test.
Every loader that derives IOB/COB takes the default, so these tests are what
shows a loader's output is unchanged.
"""

import ast
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.physiological.carb_model.carb_model import (
    create_cob_and_carb_availability_cols,
)
from src.data.physiological.insulin_model.insulin_model import (
    create_iob_and_ins_availability_cols,
)
from src.data.preprocessing.feature_engineering import create_physiological_features
from src.data.preprocessing.pipeline import preprocessing_pipeline

#: Rows whose values are pinned: before, at and after doses and meals, and the tail.
ROWS = [0, 3, 4, 20, 21, 40, 61, 100, 119]


def _frame(ts_min: int = 5) -> pd.DataFrame:
    """One made-up patient: four boluses and three meals on a regular grid."""
    n = 120
    index = pd.date_range(
        "2024-03-01 00:00", periods=n, freq=f"{ts_min}min", name="datetime"
    )
    dose = np.zeros(n)
    dose[[3, 20, 21, 60]] = [4.0, 1.5, 0.35, 6.25]
    carbs = np.full(n, np.nan)
    carbs[[2, 30, 61]] = [45.0, 12.5, 80.0]
    return pd.DataFrame(
        {
            "patient_id": "p1",
            "bg_mM": 6.0 + np.sin(np.arange(n) / 9.0),
            "dose_units": dose,
            "carbohydrate_g": carbs,
        },
        index=index,
    )


# column -> (values at ROWS, sum of the whole column), per grid step in minutes.
EXPECTED_FEATURES = {
    5: {
        "iob": (
            [
                0.0,
                4.0,
                3.9969204120436843,
                3.8512864856183273,
                4.077344207707389,
                1.6038668019107585,
                6.627646476670982,
                0.8505683686440529,
                0.2094414086605521,
            ],
            286.4836731575703,
        ),
        "insulin_availability": (
            [
                0.0,
                0.0,
                0.012480922811994446,
                0.18037080096198685,
                0.18011956593139933,
                0.14391765044877064,
                0.05990217414538962,
                0.0870757427708239,
                0.023152200569564137,
            ],
            17.15885418776269,
        ),
        "cob": (
            [
                0.0,
                35.74112455467611,
                35.04603523821322,
                12.331709273738111,
                11.301260439095598,
                8.23725883640024,
                65.01177397134286,
                2.8707954262913384,
                0.0,
            ],
            1805.4766814631075,
        ),
        "carb_availability": (
            [
                0.0,
                3.97123606163068,
                7.009207047642645,
                8.537337189511002,
                7.952738827511719,
                5.060749840485999,
                0.8042305926058636,
                2.3821493962843023,
                0.0,
            ],
            870.4272601419905,
        ),
    },
    15: {
        "iob": (
            [
                0.0,
                4.0,
                3.9432387494333607,
                1.7449151433862797,
                2.0244401060968467,
                0.06022520127068634,
                6.161310545989626,
                0.0,
                0.0,
            ],
            100.08139134289728,
        ),
        "insulin_availability": (
            [
                0.0,
                0.0,
                0.06752768988563967,
                0.026384747605571617,
                0.04663115452714797,
                0.006662964731409274,
                0.10551201544631199,
                0.0,
                0.0,
            ],
            5.779054779282443,
        ),
        "cob": (
            [
                0.0,
                34.02081930015313,
                29.75909282268392,
                0.0,
                0.0,
                1.1170929281604316,
                64.0,
                0.0,
                0.0,
            ],
            638.1512041365492,
        ),
        "carb_availability": (
            [
                0.0,
                9.278405263678126,
                12.753896924007398,
                0.0,
                0.0,
                0.8819154696003407,
                0.0,
                0.0,
                0.0,
            ],
            286.800272461038,
        ),
    },
}

# What preprocessing_pipeline returns for the 5-minute frame (rounded to 2 decimals).
EXPECTED_PIPELINE = {
    "iob": [0.0, 4.0, 4.0, 3.85, 4.08, 1.6, 6.63, 0.85, 0.21],
    "insulin_availability": [0.0, 0.0, 0.01, 0.18, 0.18, 0.14, 0.06, 0.09, 0.02],
    "cob": [0.0, 35.74, 35.05, 12.33, 11.3, 8.24, 65.01, 2.87, 0.0],
    "carb_availability": [0.0, 3.97, 7.01, 8.54, 7.95, 5.06, 0.8, 2.38, 0.0],
}
# The same frame with an automated basal rate rolled into dose_units.
EXPECTED_PIPELINE_WITH_BASAL = {
    "iob": [0.07, 4.27, 4.33, 4.96, 5.22, 3.08, 8.57, 3.21, 2.59],
    "insulin_availability": [0.0, 0.0, 0.02, 0.23, 0.23, 0.23, 0.17, 0.23, 0.17],
}
PIPELINE_COLUMNS = [
    "patient_id",
    "bg_mM",
    "dose_units",
    "carbohydrate_g",
    "cob",
    "carb_availability",
    "insulin_availability",
    "iob",
    "hour_sin",
    "hour_cos",
]


@pytest.fixture(autouse=True)
def _quiet_pipeline_logging():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _assert_pinned(series: pd.Series, at_rows: list[float], total: float) -> None:
    np.testing.assert_allclose(series.to_numpy()[ROWS], at_rows, rtol=0, atol=1e-12)
    np.testing.assert_allclose(series.sum(), total, rtol=0, atol=1e-9)


@pytest.mark.parametrize("ts_min", sorted(EXPECTED_FEATURES))
def test_default_insulin_columns_are_unchanged(ts_min: int):
    out = create_iob_and_ins_availability_cols(_frame(ts_min), ts_min)
    for column in ("iob", "insulin_availability"):
        _assert_pinned(out[column], *EXPECTED_FEATURES[ts_min][column])


@pytest.mark.parametrize("ts_min", sorted(EXPECTED_FEATURES))
def test_default_carb_columns_are_unchanged(ts_min: int):
    out = create_cob_and_carb_availability_cols(_frame(ts_min), ts_min)
    for column in ("cob", "carb_availability"):
        _assert_pinned(out[column], *EXPECTED_FEATURES[ts_min][column])


@pytest.mark.parametrize("use_aggregation", [False, True])
def test_default_pipeline_output_is_unchanged(use_aggregation: bool):
    out = preprocessing_pipeline("p1", _frame(), use_aggregation=use_aggregation)
    assert list(out.columns) == PIPELINE_COLUMNS
    assert len(out) == 120
    for column, expected in EXPECTED_PIPELINE.items():
        np.testing.assert_allclose(
            out[column].to_numpy()[ROWS], expected, rtol=0, atol=1e-12
        )


def test_default_pipeline_output_with_basal_is_unchanged():
    frame = _frame()
    frame["rate"] = np.nan
    frame.iloc[[0, 50], frame.columns.get_loc("rate")] = [0.8, 1.2]
    out = preprocessing_pipeline(
        "p1", frame, use_aggregation=True, basal_delivery_type="automated"
    )
    for column, expected in EXPECTED_PIPELINE_WITH_BASAL.items():
        np.testing.assert_allclose(
            out[column].to_numpy()[ROWS], expected, rtol=0, atol=1e-12
        )


def test_default_feature_engineering_matches_the_pipeline():
    frame = _frame()
    pd.testing.assert_frame_equal(
        create_physiological_features(frame.copy(), use_aggregation=True),
        preprocessing_pipeline("p1", frame, use_aggregation=True),
    )


# --- Loaders take the default ----------------------------------------------------

LOADERS_DIR = Path(__file__).parents[2] / "src" / "data" / "diabetes_datasets"
#: Function -> number of positional arguments it takes before the activation model.
FEATURE_FUNCTIONS = {
    "preprocessing_pipeline": 5,
    "create_physiological_features": 4,
    "create_iob_and_ins_availability_cols": 2,
    "create_cob_and_carb_availability_cols": 2,
}
#: ``None`` stands for ``**options``, which could hold a model the scan cannot see.
MODEL_KEYWORDS = {"model", "insulin_model", "carb_model", None}


def _feature_calls(tree: ast.AST):
    """Yield (function name, positional args, keyword names) of each feature call.

    Covers a direct call and ``frame.pipe(function, ...)``. An unpacked ``**``
    argument gives the keyword name ``None``.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func, args = node.func, node.args
        if isinstance(func, ast.Attribute) and func.attr == "pipe" and args:
            func, args = args[0], args[1:]
            offset = 1  # the frame is the first positional argument
        else:
            offset = 0
        name = getattr(func, "id", getattr(func, "attr", None))
        if name in FEATURE_FUNCTIONS:
            keywords = {keyword.arg for keyword in node.keywords}
            yield name, len(args) + offset, keywords


def test_feature_call_scan_sees_direct_and_piped_calls():
    tree = ast.parse(
        "a = preprocessing_pipeline(pid, df, insulin_model='walsh')\n"
        "b = df.pipe(create_iob_and_ins_availability_cols, 5, 'bilinear')\n"
        "c = module.create_cob_and_carb_availability_cols(df, 5)\n"
        "d = create_physiological_features(df, **options)\n"
    )
    assert sorted(_feature_calls(tree)) == [
        ("create_cob_and_carb_availability_cols", 2, set()),
        ("create_iob_and_ins_availability_cols", 3, set()),
        ("create_physiological_features", 1, {None}),
        ("preprocessing_pipeline", 2, {"insulin_model"}),
    ]


def test_no_loader_passes_an_activation_model():
    """Every loader takes the default model, so no processed snapshot records one.

    A loader that chooses a model must first make it part of its snapshot (see
    "Activation models and the processed cache" in docs/cache-system.md).
    """
    offenders = []
    calls = 0
    for path in sorted(LOADERS_DIR.rglob("*.py")):
        for name, n_positional, keywords in _feature_calls(ast.parse(path.read_text())):
            calls += 1
            if n_positional > FEATURE_FUNCTIONS[name] or keywords & MODEL_KEYWORDS:
                offenders.append(f"{path.relative_to(LOADERS_DIR)}: {name}")
    assert calls > 0, "found no loader that derives IOB/COB; the scan is broken"
    assert not offenders, (
        "These loaders pass an activation model, which their processed snapshot "
        f"does not record: {offenders}. See docs/cache-system.md."
    )
