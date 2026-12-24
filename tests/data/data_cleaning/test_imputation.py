"""Tests for impute_missing_values: each column gets its own rule, or none."""

import numpy as np
import pandas as pd
import pytest

from src.data.models import ColumnNames
from src.data.preprocessing.imputation import impute_missing_values

BG = ColumnNames.BG.value
HR = ColumnNames.HR_BPM.value
STEPS = ColumnNames.STEPS.value
CALS = ColumnNames.CALS.value
IOB = ColumnNames.IOB.value

ALL_COLUMNS = [BG, HR, STEPS, CALS, IOB]


@pytest.fixture
def frame() -> pd.DataFrame:
    """Five steps, with a gap at the middle step of every column."""
    index = pd.date_range("2024-01-01", periods=5, freq="5min", name="datetime")
    return pd.DataFrame(
        {
            BG: [5.0, 6.0, np.nan, 8.0, 9.0],
            HR: [60.0, 70.0, np.nan, 90.0, 100.0],
            STEPS: [10.0, 20.0, np.nan, 40.0, 50.0],
            CALS: [3.0, 2.0, np.nan, 4.0, 5.0],
            IOB: [1.0, 0.8, np.nan, 0.4, 0.2],
        },
        index=index,
    )


def test_each_canonical_column_gets_its_own_rule(frame):
    result = impute_missing_values(frame, columns=ALL_COLUMNS)

    assert result[BG].iloc[2] == pytest.approx(7.0)  # linear
    assert result[HR].iloc[2] == pytest.approx(80.0)  # linear
    assert result[STEPS].iloc[2] == 0.0  # constant 0
    assert result[CALS].iloc[2] == 2.0  # constant: the column's minimum
    assert np.isnan(result[IOB].iloc[2])  # no rule: left alone


@pytest.mark.parametrize("other", [BG, HR, STEPS, CALS])
@pytest.mark.parametrize("ruleless_first", [True, False])
def test_column_without_a_rule_is_left_alone(frame, other, ruleless_first):
    """A column with no rule must not inherit the rule of the column before it."""
    columns = [IOB, other] if ruleless_first else [other, IOB]

    result = impute_missing_values(frame, columns=columns)

    pd.testing.assert_series_equal(result[IOB], frame[IOB])


@pytest.mark.parametrize("shift", range(1, len(ALL_COLUMNS)))
@pytest.mark.parametrize("reverse", [False, True])
def test_result_does_not_depend_on_column_order(frame, shift, reverse):
    expected = impute_missing_values(frame, columns=ALL_COLUMNS)
    order = ALL_COLUMNS[shift:] + ALL_COLUMNS[:shift]
    if reverse:
        order = order[::-1]

    result = impute_missing_values(frame, columns=order)

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("column", ALL_COLUMNS)
def test_result_for_a_column_does_not_depend_on_the_other_columns(frame, column):
    alone = impute_missing_values(frame, columns=[column])
    together = impute_missing_values(frame, columns=ALL_COLUMNS)

    pd.testing.assert_series_equal(together[column], alone[column])


@pytest.mark.parametrize(
    "name",
    [
        "bg_mM_lag_1",  # contains "bg"
        "chronotype",  # contains "hr"
        "three_hour_mean",  # contains "hr"
        "step_count_7d",  # contains "step_count"
        "calories_burned",  # contains "calories"
        "BG_MM",  # canonical names are matched exactly, case included
    ],
)
def test_rules_match_canonical_names_exactly(frame, name):
    """A column whose name only contains a canonical name gets no rule."""
    data = frame.rename(columns={IOB: name})

    result = impute_missing_values(data, columns=[BG, name])

    pd.testing.assert_series_equal(result[name], data[name])


def test_column_missing_from_the_frame_is_skipped(frame):
    result = impute_missing_values(frame, columns=["not_a_column", BG])

    assert "not_a_column" not in result.columns
    assert result[BG].iloc[2] == pytest.approx(7.0)


def test_input_frame_is_not_modified(frame):
    before = frame.copy()

    impute_missing_values(frame, columns=ALL_COLUMNS)

    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize(
    "covariates",
    [[STEPS, IOB], [HR, IOB], [IOB, STEPS], [IOB, HR]],
)
def test_combining_patients_leaves_a_ruleless_covariate_alone(frame, covariates):
    """TTM's dict input passes every covariate to the imputer in one call."""
    from src.data.preprocessing.split_or_combine_patients import (
        reduce_features_multi_patient,
    )

    # Positional: 5-minute data, covariates, target.
    combined = reduce_features_multi_patient(
        {"p1": frame, "p2": frame}, 5, covariates, [BG]
    )

    for patient_id in ("p1", "p2"):
        rows = combined[combined["id"] == patient_id]
        np.testing.assert_array_equal(rows[IOB].to_numpy(), frame[IOB].to_numpy())
        assert rows[BG].iloc[2] == pytest.approx(7.0)
