"""Score-versus-compute Pareto front (#175)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.evaluation.compute import pareto_front, plot_score_vs_compute  # noqa: E402

FRAME = pd.DataFrame(
    {
        "model": ["tiny", "small", "mid_bad", "big", "huge_same", "no_cost"],
        "wql": [0.9, 0.7, 0.8, 0.6, 0.6, 0.1],
        "flops": [1e6, 1e7, 2e7, 1e9, 1e10, np.nan],
    }
)


def test_front_for_error_metric():
    table = pareto_front(FRAME, score="wql", cost="flops")
    assert list(table["model"]) == ["tiny", "small", "mid_bad", "big", "huge_same"]
    front = dict(zip(table["model"], table["pareto_optimal"]))
    assert front == {
        "tiny": True,
        "small": True,
        "mid_bad": False,  # small is cheaper and better
        "big": True,
        "huge_same": False,  # same score as big, costs more
    }


def test_higher_is_better():
    frame = FRAME.assign(acc=1 - FRAME["wql"])
    table = pareto_front(frame, score="acc", cost="flops", higher_is_better=True)
    assert table.loc[table["model"] == "mid_bad", "pareto_optimal"].item() is False
    assert table.loc[table["model"] == "big", "pareto_optimal"].item() is True


def test_ties_are_all_optimal():
    frame = pd.DataFrame({"model": ["a", "b"], "s": [1.0, 1.0], "c": [5.0, 5.0]})
    assert pareto_front(frame, score="s", cost="c")["pareto_optimal"].all()


def test_missing_column():
    with pytest.raises(KeyError, match="cost"):
        pareto_front(FRAME, score="wql", cost="cost")


def test_plot():
    ax = plot_score_vs_compute(FRAME, score="wql", cost="flops")
    assert ax.get_xscale() == "log"
    assert len(ax.texts) == 5


def test_plot_keeps_zero_cost_rows_on_a_symlog_axis(recwarn):
    frame = pd.DataFrame(
        {
            "model": ["persistence", "tiny", "big"],
            "wql": [0.9, 0.7, 0.6],
            "n_parameters": [0, 1_000, 1_000_000],
        }
    )
    ax = plot_score_vs_compute(frame, score="wql", cost="n_parameters")
    assert ax.get_xscale() == "symlog"
    assert ax.xaxis.get_transform().linthresh == 1_000
    assert len(ax.texts) == 3
    assert ax.get_xlim()[0] <= 0  # the zero-cost baseline is inside the axis
    assert not [w for w in recwarn if "log" in str(w.message).lower()]


def test_plot_linear_axis_when_requested():
    ax = plot_score_vs_compute(FRAME, score="wql", cost="flops", log_cost=False)
    assert ax.get_xscale() == "linear"
