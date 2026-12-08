# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for rank aggregation / critical-difference analysis (stats module)."""

from __future__ import annotations

import sys

import matplotlib
import numpy as np
import pytest

# Force a headless backend for the plot smoke test, but only if pyplot has not
# been imported yet: switching the backend after matplotlib.pyplot is loaded can
# raise and would make this test order-dependent.
if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")

from src.evaluation.stats import (  # noqa: E402
    CriticalDifferenceResult,
    critical_difference,
    plot_critical_difference,
    spearman_rank_corr,
)


def test_critical_difference_ranks_and_significance() -> None:
    # Method A is best on every dataset, C is worst on every dataset.
    scores = {
        "A": [1.0, 1.1, 0.9, 1.2, 1.0, 1.05],
        "B": [2.0, 2.1, 1.9, 2.2, 2.0, 2.05],
        "C": [3.0, 3.1, 2.9, 3.2, 3.0, 3.05],
    }
    res = critical_difference(scores)

    assert isinstance(res, CriticalDifferenceResult)
    assert res.methods == ("A", "B", "C")
    assert res.average_ranks["A"] == pytest.approx(1.0)
    assert res.average_ranks["C"] == pytest.approx(3.0)
    assert res.n_datasets == 6
    assert res.friedman_p_value < 0.05
    assert ("A", "C") in res.significant_pairs
    assert res.are_different("A", "C")


def test_critical_difference_higher_is_better_flips_ranks() -> None:
    scores = np.array([[0.9, 0.5, 0.1]] * 5)  # A best when higher is better
    res = critical_difference(scores, ["A", "B", "C"], higher_is_better=True)
    assert res.average_ranks["A"] == pytest.approx(1.0)
    assert res.average_ranks["C"] == pytest.approx(3.0)


def test_critical_difference_no_difference_for_tied_methods() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (8, 3))
    res = critical_difference(base, ["A", "B", "C"])
    # Random, exchangeable methods: no pair should clear the CD.
    assert res.significant_pairs == ()


def test_critical_difference_validation() -> None:
    with pytest.raises(ValueError):
        critical_difference(np.zeros((5, 2)), ["A", "B"])  # < 3 methods
    with pytest.raises(ValueError):
        critical_difference(np.zeros((1, 3)), ["A", "B", "C"])  # < 2 datasets
    with pytest.raises(ValueError):
        critical_difference([[1.0, np.nan, 3.0]] * 3, ["A", "B", "C"])  # non-finite
    with pytest.raises(ValueError):
        critical_difference(np.zeros((3, 3)), ["A", "B"])  # name/column mismatch


def test_spearman_rank_corr() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert spearman_rank_corr(a, a) == pytest.approx(1.0)
    assert spearman_rank_corr(a, list(reversed(a))) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        spearman_rank_corr([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        spearman_rank_corr([1.0], [2.0])


def test_plot_critical_difference_smoke() -> None:
    scores = {
        "A": [1.0, 1.1, 0.9, 1.2],
        "B": [2.0, 2.1, 1.9, 2.2],
        "C": [3.0, 3.1, 2.9, 3.2],
        "D": [2.5, 2.4, 2.6, 2.5],
    }
    res = critical_difference(scores)
    ax = plot_critical_difference(res)
    assert ax is not None
    assert "Critical-difference" in ax.get_title()
    import matplotlib.pyplot as plt

    plt.close("all")


def test_critical_difference_validates_alpha() -> None:
    scores = {"A": [1.0, 1.1], "B": [2.0, 2.1], "C": [3.0, 3.1]}
    with pytest.raises(ValueError, match="alpha"):
        critical_difference(scores, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        critical_difference(scores, alpha=1.0)


def test_spearman_rank_corr_raises_on_constant_input() -> None:
    with pytest.raises(ValueError, match="constant"):
        spearman_rank_corr([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])


def test_critical_difference_rejects_duplicate_method_names() -> None:
    with pytest.raises(ValueError, match="unique"):
        critical_difference(np.zeros((5, 3)), ["A", "B", "A"])


def test_critical_difference_mapping_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same number of datasets"):
        critical_difference(
            {"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0], "C": [1.0, 2.0, 3.0]}
        )


def test_critical_difference_mapping_rejects_non_1d() -> None:
    with pytest.raises(ValueError, match="1-D"):
        critical_difference({"A": [[1.0], [2.0]], "B": [1.0, 2.0], "C": [1.0, 2.0]})


def test_critical_difference_rejects_empty_mapping() -> None:
    with pytest.raises(ValueError, match="at least one method"):
        critical_difference({})


def test_critical_difference_mapping_keeps_names_aligned_with_columns() -> None:
    from collections.abc import Mapping as ABCMapping

    class ReversedIterMapping(ABCMapping):
        """A Mapping whose __iter__ order differs from items() insertion order."""

        def __init__(self, data: dict[str, list[float]]) -> None:
            self._data = data

        def __getitem__(self, key: str) -> list[float]:
            return self._data[key]

        def __len__(self) -> int:
            return len(self._data)

        def __iter__(self):
            return reversed(list(self._data))

    # A is best everywhere, C is worst; names must track their own columns.
    data = {
        "A": [1.0, 1.1, 0.9, 1.2],
        "B": [2.0, 2.1, 1.9, 2.2],
        "C": [3.0, 3.1, 2.9, 3.2],
    }
    res = critical_difference(ReversedIterMapping(data))
    assert res.average_ranks["A"] == pytest.approx(1.0)
    assert res.average_ranks["C"] == pytest.approx(3.0)
