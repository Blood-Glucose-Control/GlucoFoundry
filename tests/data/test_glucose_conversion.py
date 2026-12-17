# Copyright (c) 2026 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

from src.data.diabetes_datasets.metabonet.data_cleaner import (
    normalize_metabonet_dataframe,
)
from src.data.diabetes_datasets.tamborlane_2008.data_cleaner import (
    clean_tamborlane_2008_data,
)
from src.data.preprocessing.generic_cleaning import reduce_fp_precision
from src.evaluation.metrics.probabilistic import compute_brier_score
from src.utils.unit import mg_dl_to_mmol_l, mmol_l_to_mg_dl


def test_unrounded_glucose_conversion_and_inverse():
    mg = np.array([54.0, 70.0, 112.3456, np.nan])
    mmol = mg_dl_to_mmol_l(mg)
    np.testing.assert_allclose(
        mmol[:2], [2.997403915165, 3.885523593732], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(mmol_l_to_mg_dl(mmol), mg, atol=1e-12, rtol=0)
    assert mmol_l_to_mg_dl(3.0) == pytest.approx(54.04677)
    assert mmol_l_to_mg_dl(3.9) == pytest.approx(70.260801)


def test_cleaners_and_feature_processing_preserve_reference_values():
    raw = pd.DataFrame(
        {
            "patient_id": 1,
            "source_file": "example.csv",
            "datetime": pd.date_range("2024-01-01", periods=3, freq="5min"),
            "CGM": [54, 70, 100],
        }
    )
    for frame in (
        clean_tamborlane_2008_data(raw),
        normalize_metabonet_dataframe(raw, split_name="train", require_bg=True),
    ):
        glucose = reduce_fp_precision(frame)["bg_mM"]
        np.testing.assert_allclose(
            glucose,
            [2.997403915165, 3.885523593732, 5.550747991046],
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            mmol_l_to_mg_dl(glucose), raw["CGM"], rtol=0, atol=1e-12
        )


def test_tamborlane_validity_range_is_inclusive_in_mg_dl():
    raw = pd.DataFrame(
        {
            "patient_id": 1,
            "datetime": pd.date_range("2024-01-01", periods=4, freq="5min"),
            "CGM": [19, 20, 600, 601],
        }
    )
    kept = mmol_l_to_mg_dl(clean_tamborlane_2008_data(raw)["bg_mM"])
    np.testing.assert_allclose(kept, [20, 600], rtol=0, atol=1e-12)


def test_tamborlane_mixed_units_fill_missing_rows_and_prefer_native():
    raw = pd.DataFrame(
        {
            "patient_id": 1,
            "datetime": pd.date_range("2024-01-01", periods=4, freq="5min"),
            "bg_mM": [5.0, np.nan, 33.3, np.nan],
            "CGM": [999, 100, np.nan, 600],
        }
    )
    glucose = clean_tamborlane_2008_data(raw)["bg_mM"]
    np.testing.assert_allclose(
        glucose, [5.0, mg_dl_to_mmol_l(100.0), 33.3, mg_dl_to_mmol_l(600.0)]
    )


@pytest.mark.parametrize("mg, threshold", [(54.0, 3.0), (70.0, 3.9)])
def test_conventional_pair_is_not_an_exact_brier_boundary(mg, threshold):
    # Constant event probability 0.1: below the cutoff gives 0.81, equality 0.01.
    forecasts = np.array([[5.0], [6.0], [7.0]])
    for actual, expected in [(mg_dl_to_mmol_l(mg), 0.81), (threshold, 0.01)]:
        score = compute_brier_score(
            forecasts, np.array([actual]), [0.1, 0.5, 0.9], threshold
        )
        assert score == pytest.approx(expected)
