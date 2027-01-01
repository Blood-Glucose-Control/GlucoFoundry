"""Tests for ``regular_grid_interval``.

Run:
pytest tests/data/data_cleaning/test_sampling.py -v
"""

import pandas as pd
import pytest

from src.data.preprocessing.sampling import regular_grid_interval


def _frame(times) -> pd.DataFrame:
    index = pd.DatetimeIndex(times, name="datetime")
    return pd.DataFrame({"patient_id": "p1", "bg_mM": 5.0}, index=index)


@pytest.mark.parametrize("minutes", [1, 5, 10, 15])
def test_returns_the_interval_of_a_regular_grid(minutes: int):
    times = pd.date_range("2024-01-01", periods=12, freq=f"{minutes}min")
    assert regular_grid_interval(_frame(times)) == minutes


def test_the_grid_need_not_start_on_a_multiple_of_the_interval():
    times = pd.date_range("2024-01-01 00:02:30", periods=12, freq="5min")
    assert regular_grid_interval(_frame(times)) == 5


@pytest.mark.parametrize(
    "times",
    [
        pytest.param(["00:00", "00:05", "00:15", "00:20"], id="missing step"),
        pytest.param(["00:00", "00:05", "00:07", "00:10", "00:15"], id="extra row"),
        pytest.param(["00:00", "00:05", "00:05", "00:10", "00:15"], id="repeated time"),
        pytest.param(["00:00", "00:00", "00:00"], id="one time only"),
        pytest.param(["00:00", "00:05", "00:15", "00:10", "00:20"], id="out of order"),
        pytest.param(["00:00", "00:05", "00:10:20", "00:15:20"], id="jitter"),
    ],
)
def test_rejects_rows_that_are_not_on_a_regular_grid(times: list[str]):
    frame = _frame([f"2024-01-01 {t}" for t in times])
    with pytest.raises(ValueError, match="not on a regular time grid") as excinfo:
        regular_grid_interval(frame)
    assert "use_aggregation=True" in str(excinfo.value)


def test_names_the_first_irregular_step():
    times = ["2024-01-01 00:00", "2024-01-01 00:05", "2024-01-01 00:15"]
    with pytest.raises(ValueError, match="2024-01-01 00:15:00"):
        regular_grid_interval(_frame([*times, "2024-01-01 00:20"]))


def test_rejects_an_interval_that_is_not_whole_minutes():
    times = pd.date_range("2024-01-01", periods=6, freq="30s")
    with pytest.raises(ValueError, match="whole number of minutes"):
        regular_grid_interval(_frame(times))


def test_rejects_a_single_row():
    with pytest.raises(ValueError, match="more than 1 row"):
        regular_grid_interval(_frame(["2024-01-01"]))


@pytest.mark.parametrize(
    "index", [pd.RangeIndex(2), pd.DatetimeIndex(["2024-01-01", None])]
)
def test_rejects_an_index_without_times(index: pd.Index):
    with pytest.raises(ValueError, match="datetime index"):
        regular_grid_interval(pd.DataFrame({"patient_id": "p1"}, index=index))


def test_an_empty_frame_has_no_interval():
    assert regular_grid_interval(_frame([])) == 0
