# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The one step that turns a participant table into gap-free training series.

Glucose values are step numbers, so a filled value can be checked by hand and a
jump in time shows as a jump in glucose.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing.gap_handling import build_training_data, list_windows

START = "2024-01-01"


def _steps(n: int, missing: list[tuple[int, int]] = ()) -> np.ndarray:
    """0, 1, 2, ... with the given [first, last) ranges missing."""
    values = np.arange(n, dtype=float)
    for first, last in missing:
        values[first:last] = np.nan
    return values


def _table(glucose: dict, freq_mins: int = 5) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": patient_id,
                    "datetime": pd.date_range(
                        START, periods=len(values), freq=f"{freq_mins}min"
                    ),
                    "bg_mM": values,
                }
            )
            for patient_id, values in glucose.items()
        ],
        ignore_index=True,
    )


def _build(table, min_length: int = 5, early_stopping_participants: float = 0, **kw):
    return build_training_data(
        table,
        min_length=min_length,
        early_stopping_participants=early_stopping_participants,
        **kw,
    )


def _glucose(series) -> list[list[float]]:
    return [s.frame["bg_mM"].tolist() for s in series]


# --- The gap rule -----------------------------------------------------------


def test_a_gap_at_the_limit_is_filled() -> None:
    """Nine missing 5-minute steps are 45 minutes."""
    (series,) = _build(_table({"a": _steps(40, [(20, 29)])})).train

    assert series.frame["bg_mM"].tolist() == pytest.approx(list(range(40)))


def test_a_gap_one_step_over_the_limit_splits() -> None:
    series = _build(_table({"a": _steps(40, [(20, 30)])})).train

    assert _glucose(series) == [list(range(20)), list(range(30, 40))]
    assert [s.series_id for s in series] == ["a_seg_0", "a_seg_1"]
    assert {s.patient_id for s in series} == {"a"}


def test_a_limit_of_zero_fills_nothing() -> None:
    series = _build(
        _table({"a": _steps(20, [(10, 11)])}), imputation_threshold_mins=0
    ).train

    assert _glucose(series) == [list(range(10)), list(range(11, 20))]


@pytest.mark.parametrize("missing", [(20, 26), (20, 60)])
def test_removed_rows_and_empty_rows_are_the_same_thing(missing) -> None:
    empty = _table({"a": _steps(100, [missing])})
    removed = empty.dropna(subset=["bg_mM"])

    assert _glucose(_build(removed).train) == _glucose(_build(empty).train)


def test_the_start_and_end_of_a_record_are_not_filled() -> None:
    (series,) = _build(_table({"a": _steps(30, [(0, 3), (27, 30)])})).train

    assert series.frame["bg_mM"].tolist() == list(range(3, 27))


def test_only_glucose_is_filled() -> None:
    table = _table({"a": _steps(20, [(10, 12)])})
    table["iob"] = 1.0
    table.loc[[4, 10], "iob"] = np.nan

    (series,) = _build(table).train

    assert np.flatnonzero(series.frame["iob"].isna()).tolist() == [4, 10]


def test_a_row_put_back_on_the_grid_has_no_other_values() -> None:
    table = _table({"a": _steps(20)}).drop(index=10)
    table["iob"] = 1.0

    (series,) = _build(table).train

    assert series.frame["bg_mM"].iloc[10] == pytest.approx(10)
    assert np.isnan(series.frame["iob"].iloc[10])


@pytest.mark.parametrize("interval_mins", [5, 15])
def test_every_series_is_on_the_grid(interval_mins: int) -> None:
    table = _table(
        {"a": _steps(60, [(20, 40)]), "b": _steps(30)}, freq_mins=interval_mins
    )
    table = table.drop(index=[5, 70])

    data = _build(table, interval_mins=interval_mins)

    assert len(data.train) == 3
    for series in data.train:
        assert isinstance(series.frame.index, pd.DatetimeIndex)
        assert series.frame.index.name == "datetime"
        steps = series.frame.index.to_series().diff().dropna()
        assert set(steps) == {pd.Timedelta(minutes=interval_mins)}


def test_a_participant_on_a_coarser_grid_is_filled_in() -> None:
    """One Lynch participant has a reading every 10 minutes."""
    table = _table({"a": _steps(20)}, freq_mins=10)

    (series,) = _build(table).train

    assert series.frame["bg_mM"].tolist() == pytest.approx(np.arange(0, 19.5, 0.5))


def test_series_shorter_than_the_minimum_are_dropped() -> None:
    table = _table({"a": _steps(35, [(9, 25)])})  # 9 steps, then 10

    assert _glucose(_build(table, min_length=10).train) == [list(range(25, 35))]


# --- What the table may look like -------------------------------------------


def test_the_order_of_the_rows_does_not_matter() -> None:
    table = _table({"a": _steps(30), "b": 100 + _steps(30, [(5, 9)])})
    shuffled = table.sample(frac=1, random_state=0)

    in_order, out_of_order = _build(table).train, _build(shuffled).train

    assert _glucose(out_of_order) == _glucose(in_order)
    assert [s.series_id for s in out_of_order] == [s.series_id for s in in_order]


@pytest.mark.parametrize("kind", [int, float])
def test_participant_ids_may_be_numbers(kind) -> None:
    """Some loaders give 7.0, which is participant 7."""
    series = _build(_table({kind(7): _steps(10), kind(8): _steps(10)})).train

    assert [s.patient_id for s in series] == ["7", "8"]


def test_participant_ids_may_be_categories() -> None:
    table = _table({"a": _steps(10), "b": _steps(10), "gone": _steps(10)})
    table["patient_id"] = table["patient_id"].astype("category")
    table = table[table["patient_id"] != "gone"]

    series = _build(table).train

    assert [s.patient_id for s in series] == ["a", "b"]


@pytest.mark.parametrize("kind", [str, int, "category"])
def test_the_order_of_the_series_does_not_depend_on_the_kind_of_id(kind) -> None:
    """A capped draw of windows goes by it."""
    table = _table({number: _steps(10) for number in (10, 9, 2)})
    table["patient_id"] = table["patient_id"].astype(kind)

    assert [s.patient_id for s in _build(table).train] == ["10", "2", "9"]


def test_two_spellings_of_an_id_are_one_participant() -> None:
    """Not two people whose series have the same id."""
    first, second = _table({"7": _steps(10)}), _table({7.0: _steps(10)})

    with pytest.raises(ValueError, match="'7' has two rows"):
        _build(pd.concat([first, second], ignore_index=True))

    second["datetime"] += pd.Timedelta(days=1)
    series = _build(pd.concat([first, second], ignore_index=True)).train
    assert [s.series_id for s in series] == ["7_seg_0", "7_seg_1"]


def test_time_may_be_the_index() -> None:
    table = _table({"a": _steps(20), "b": _steps(20)}).set_index("datetime")

    assert _glucose(_build(table).train) == [list(range(20))] * 2


def test_a_series_does_not_repeat_the_participant_as_a_column() -> None:
    (series,) = _build(_table({"a": _steps(20)})).train

    assert list(series.frame.columns) == ["bg_mM"]


def test_glucose_may_be_a_nullable_column() -> None:
    table = _table({"a": _steps(20, [(5, 7)])}).astype({"bg_mM": "Float64"})

    (series,) = _build(table).train

    assert series.frame["bg_mM"].to_numpy(dtype=float) == pytest.approx(np.arange(20))


def test_the_table_is_not_changed() -> None:
    table = _table({"a": _steps(40, [(5, 8), (15, 30)]), "b": _steps(20)})
    before = table.copy(deep=True)

    _build(table, early_stopping_participants=0.5)

    pd.testing.assert_frame_equal(table, before)


# --- Errors, not guesses ----------------------------------------------------


def test_anything_but_a_table_is_refused() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        _build({"a": _table({"a": _steps(20)})})


@pytest.mark.parametrize("column", ["patient_id", "datetime", "bg_mM"])
def test_a_missing_column_is_an_error(column: str) -> None:
    with pytest.raises(ValueError, match=column):
        _build(_table({"a": _steps(20)}).drop(columns=column))


@pytest.mark.parametrize("column", ["patient_id", "datetime"])
def test_a_row_without_participant_or_time_is_an_error(column: str) -> None:
    table = _table({"a": _steps(20)})
    table.loc[3, column] = None

    with pytest.raises(ValueError, match=f"without a value in '{column}'"):
        _build(table)


def test_two_rows_at_one_time_are_an_error() -> None:
    table = _table({"a": _steps(20), "b": _steps(20)})
    table = pd.concat([table, table.tail(1)])

    with pytest.raises(ValueError, match="'b'.*two rows"):
        _build(table)


def test_a_time_off_the_grid_is_an_error() -> None:
    table = _table({"a": _steps(20)})
    table.loc[7, "datetime"] += pd.Timedelta(minutes=2)

    with pytest.raises(ValueError, match="'a'.*5-minute grid"):
        _build(table)


def test_infinite_glucose_is_an_error() -> None:
    table = _table({"a": _steps(20)})
    table.loc[[3, 4], "bg_mM"] = [np.inf, -np.inf]

    with pytest.raises(ValueError, match="2 row.*infinite.*'bg_mM'"):
        _build(table)


def test_it_counts_what_was_filled_and_dropped() -> None:
    # a: a filled gap of 3, then 4 steps that are too short. b: 3 steps.
    table = _table({"a": _steps(44, [(10, 13), (30, 40)]), "b": _steps(3)})

    data = _build(table)

    assert (data.filled_steps, data.dropped_steps) == (3, 7)


def test_no_series_long_enough_is_an_error() -> None:
    with pytest.raises(ValueError, match="longest.*20.*needs 21"):
        _build(_table({"a": _steps(20)}), min_length=21)


def test_an_empty_table_is_an_error() -> None:
    with pytest.raises(ValueError, match="no rows"):
        _build(_table({"a": _steps(20)}).iloc[:0])


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("imputation_method", "spline"),
        ("imputation_threshold_mins", -5),
        ("early_stopping_participants", 1.0),
        ("early_stopping_participants", -0.1),
        ("interval_mins", 0),
    ],
)
def test_a_setting_out_of_range_is_an_error(setting: str, value) -> None:
    with pytest.raises(ValueError, match=setting):
        _build(_table({"a": _steps(20)}), **{setting: value})


# --- Participants held out for early stopping -------------------------------


def _people(n: int, length: int = 20) -> dict:
    return {f"p{i:02d}": _steps(length) for i in range(n)}


def test_one_in_ten_participants_is_held_out() -> None:
    data = build_training_data(_table(_people(20)), min_length=5)

    held_out = {s.patient_id for s in data.early_stopping}
    learned_from = {s.patient_id for s in data.train}
    assert len(held_out) == 2
    assert held_out == set(data.early_stopping_participants)
    assert not held_out & learned_from
    assert held_out | learned_from == set(_people(20))


def test_every_series_of_a_held_out_participant_is_held_out() -> None:
    people = {name: _steps(40, [(10, 25)]) for name in _people(4)}

    data = _build(_table(people), early_stopping_participants=0.25)

    assert len(data.early_stopping) == 2
    assert len(data.train) == 6
    assert len({s.patient_id for s in data.early_stopping}) == 1


def test_the_same_participants_whatever_the_model_needs() -> None:
    """A model with a longer context keeps fewer series, not other people."""
    people = _people(30)
    people.update({f"p{i:02d}": _steps(8) for i in range(0, 30, 3)})
    table = _table(people)

    chosen = {
        tuple(
            _build(
                table, min_length=n, early_stopping_participants=0.2
            ).early_stopping_participants
        )
        for n in (5, 15)
    }

    assert len(chosen) == 1


def test_the_choice_depends_on_the_seed_and_not_on_the_row_order() -> None:
    table = _table(_people(30))

    def held_out(rows, seed):
        data = _build(rows, early_stopping_participants=0.2, early_stopping_seed=seed)
        return data.early_stopping_participants

    assert held_out(table, 1) == held_out(table.sample(frac=1, random_state=0), 1)
    assert held_out(table, 1) != held_out(table, 2)


def test_at_least_one_participant_is_held_out() -> None:
    data = _build(_table(_people(2)), early_stopping_participants=0.1)

    assert len(data.early_stopping) == 1
    assert len(data.train) == 1


def test_at_least_one_participant_is_left_to_learn_from() -> None:
    data = _build(_table(_people(3)), early_stopping_participants=0.9)

    assert len(data.train) == 1


@pytest.mark.parametrize(("people", "share"), [(1, 0.1), (20, 0)])
def test_nobody_is_held_out(people: int, share: float) -> None:
    data = _build(_table(_people(people)), early_stopping_participants=share)

    assert data.early_stopping == []
    assert data.early_stopping_participants == []
    assert len(data.train) == people


def _two_with_one_short(short: str) -> pd.DataFrame:
    return _table({name: _steps(8 if name == short else 30) for name in ("a", "b")})


def test_a_held_out_participant_without_a_long_series_is_reported(caplog) -> None:
    whole = _build(_table(_people(2)), early_stopping_participants=0.5)
    held_out = {"p00": "a", "p01": "b"}[whole.early_stopping_participants[0]]

    with caplog.at_level(logging.WARNING):
        data = _build(
            _two_with_one_short(held_out),
            min_length=10,
            early_stopping_participants=0.5,
        )

    assert data.early_stopping == []
    assert data.early_stopping_participants == [held_out]
    assert len(data.train) == 1
    assert "early stopping" in caplog.text


def test_holding_out_the_only_long_series_is_an_error() -> None:
    whole = _build(_table(_people(2)), early_stopping_participants=0.5)
    left = {"p00": "b", "p01": "a"}[whole.early_stopping_participants[0]]

    with pytest.raises(ValueError, match="early_stopping_participants"):
        _build(
            _two_with_one_short(left), min_length=10, early_stopping_participants=0.5
        )


# --- Windows at a fixed stride ----------------------------------------------


def test_list_windows() -> None:
    assert list_windows([10, 4, 7], window=5, stride=2) == [
        (0, 0),
        (0, 2),
        (0, 4),
        (2, 0),
        (2, 2),
    ]


def test_a_cap_draws_windows_from_all_series() -> None:
    lengths = [50] * 100

    capped = list_windows(lengths, window=5, stride=5, max_windows=60)

    assert len(capped) == 60
    assert len({series for series, _ in capped}) > 30
    assert capped == sorted(set(capped))
    assert set(capped) <= set(list_windows(lengths, window=5, stride=5))


def test_a_cap_is_repeatable() -> None:
    draws = [
        list_windows([500], window=5, stride=5, max_windows=10, seed=seed)
        for seed in (1, 1, 2)
    ]

    assert draws[0] == draws[1] != draws[2]


def test_a_cap_above_the_number_of_windows_changes_nothing() -> None:
    assert list_windows([10], 5, 5, max_windows=9) == list_windows([10], 5, 5)
