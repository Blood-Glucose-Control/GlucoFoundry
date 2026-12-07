# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Rank aggregation and critical-difference analysis across datasets.

Comparing many methods over many benchmarks (datasets) is standard practice:
rank the methods within each dataset, average the ranks, run a Friedman omnibus
test, and use the Nemenyi post-hoc *critical difference* (CD) to say which
method pairs differ. This also exposes :func:`spearman_rank_corr` to compare two
rankings (e.g. an RMSE ranking vs a shape/detection ranking).

Generic: ``scores`` is any numeric table (datasets x methods); "lower is better"
(error metrics) by default. scipy backs the statistical tests; matplotlib (a
core dependency) is imported lazily only when plotting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class CriticalDifferenceResult:
    """Average ranks + Nemenyi critical difference across datasets.

    Attributes:
        methods: Method names, in input column order.
        average_ranks: Mean rank per method (1 = best).
        critical_difference: The Nemenyi CD; rank gaps above this are significant.
        friedman_statistic: Friedman omnibus test statistic.
        friedman_p_value: Friedman omnibus p-value (small -> methods differ).
        n_datasets: Number of datasets (blocks).
        alpha: Significance level used for the CD.
        significant_pairs: Method-name pairs whose average-rank gap exceeds the CD.
    """

    methods: tuple[str, ...]
    average_ranks: dict[str, float]
    critical_difference: float
    friedman_statistic: float
    friedman_p_value: float
    n_datasets: int
    alpha: float
    significant_pairs: tuple[tuple[str, str], ...]

    def are_different(self, method_a: str, method_b: str) -> bool:
        """``True`` when two methods' average ranks differ by more than the CD."""
        gap = abs(self.average_ranks[method_a] - self.average_ranks[method_b])
        return gap > self.critical_difference


def _as_score_matrix(
    scores: Any, method_names: Sequence[str] | None
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Coerce a scores table to ``(matrix[datasets, methods], method_names)``."""
    try:
        import pandas as pd

        if isinstance(scores, pd.DataFrame):
            return (
                np.asarray(scores.to_numpy(), dtype=np.float64),
                tuple(str(c) for c in scores.columns),
            )
    except ImportError:  # pragma: no cover - pandas is a core dependency
        pass

    if isinstance(scores, Mapping):
        if not scores:
            raise ValueError("scores mapping must contain at least one method")
        # Build names and columns in one pass so they stay aligned even for
        # Mapping implementations whose __iter__ and items() orders differ.
        name_list: list[str] = []
        cols: list[np.ndarray] = []
        for key, value in scores.items():
            name_list.append(str(key))
            col = np.asarray(value, dtype=np.float64)
            if col.ndim != 1:
                raise ValueError(f"scores[{key!r}] must be 1-D, got shape {col.shape}")
            cols.append(col)
        names = tuple(name_list)
        lengths = {col.size for col in cols}
        if len(lengths) > 1:
            raise ValueError(
                "all methods must have the same number of datasets; got lengths "
                f"{ {name: col.size for name, col in zip(names, cols)} }"
            )
        return np.column_stack(cols), names

    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(
            f"scores must be 2-D (datasets x methods), got shape {matrix.shape}"
        )
    if method_names is not None:
        names = tuple(str(n) for n in method_names)
        if len(names) != matrix.shape[1]:
            raise ValueError(
                "method_names length must match the number of score columns"
            )
    else:
        names = tuple(f"method_{i}" for i in range(matrix.shape[1]))
    return matrix, names


def critical_difference(
    scores: Any,
    method_names: Sequence[str] | None = None,
    *,
    higher_is_better: bool = False,
    alpha: float = 0.05,
) -> CriticalDifferenceResult:
    """Friedman test + Nemenyi critical difference across datasets.

    Args:
        scores: A datasets-by-methods table — a 2-D array, a pandas DataFrame
            (columns = methods), or a mapping ``method -> per-dataset scores``.
        method_names: Names for array input (ignored for DataFrame/mapping).
        higher_is_better: Flip ranking for metrics where larger is better.
        alpha: Significance level for the Nemenyi CD.

    Returns:
        A :class:`CriticalDifferenceResult`. Requires >= 3 methods (use
        :func:`~src.evaluation.stats.paired_cluster_bootstrap` for two) and
        >= 2 datasets.
    """
    from scipy import stats

    matrix, names = _as_score_matrix(scores, method_names)
    if len(set(names)) != len(names):
        raise ValueError(f"method names must be unique, got {names}")
    n_datasets, k = matrix.shape
    if k < 3:
        raise ValueError(
            "critical_difference needs >= 3 methods; use paired_cluster_bootstrap "
            "for a two-method comparison"
        )
    if n_datasets < 2:
        raise ValueError("critical_difference needs >= 2 datasets")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("scores must be finite (no NaN/Inf)")

    sign = -1.0 if higher_is_better else 1.0
    ranks = np.vstack([stats.rankdata(sign * matrix[i]) for i in range(n_datasets)])
    avg_ranks = ranks.mean(axis=0)

    friedman = stats.friedmanchisquare(*(matrix[:, j] for j in range(k)))
    q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf)) / np.sqrt(2.0)
    cd = q_alpha * float(np.sqrt(k * (k + 1) / (6.0 * n_datasets)))

    pairs = tuple(
        (names[a], names[b])
        for a in range(k)
        for b in range(a + 1, k)
        if abs(avg_ranks[a] - avg_ranks[b]) > cd
    )
    return CriticalDifferenceResult(
        methods=names,
        average_ranks={names[i]: float(avg_ranks[i]) for i in range(k)},
        critical_difference=cd,
        friedman_statistic=float(friedman.statistic),
        friedman_p_value=float(friedman.pvalue),
        n_datasets=int(n_datasets),
        alpha=alpha,
        significant_pairs=pairs,
    )


def spearman_rank_corr(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> float:
    """Spearman rank correlation between two score/ranking vectors.

    Accepts raw scores or ranks (Spearman ranks internally). Useful to show how
    much two rankings agree — e.g. an RMSE ranking vs a shape-metric ranking.
    """
    from scipy import stats

    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError("a and b must be 1-D")
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"a and b must have the same length: {arr_a.size} != {arr_b.size}"
        )
    if arr_a.size < 2:
        raise ValueError("need at least two elements")
    # Spearman rho is the Pearson correlation of the (average-tie) ranks.
    rank_a = stats.rankdata(arr_a)
    rank_b = stats.rankdata(arr_b)
    if rank_a.std() == 0.0 or rank_b.std() == 0.0:
        raise ValueError(
            "spearman_rank_corr is undefined when an input is constant "
            "(zero variance after ranking)"
        )
    return float(np.corrcoef(rank_a, rank_b)[0, 1])


def plot_critical_difference(
    result: CriticalDifferenceResult, *, ax: Any | None = None
) -> Any:
    """Draw a critical-difference diagram for a :func:`critical_difference` result.

    Methods are placed at their average rank (lower = better, to the left); a CD
    scale bar is shown, and horizontal bars connect groups of methods whose
    average ranks are within the CD of each other (i.e. not significantly
    different). Lazy-imports matplotlib; returns the Axes it drew on.
    """
    import matplotlib.pyplot as plt

    methods = list(result.methods)
    avg = np.array([result.average_ranks[m] for m in methods], dtype=np.float64)
    order = np.argsort(avg)
    methods = [methods[i] for i in order]
    ranks = avg[order]
    k = len(methods)
    cd = result.critical_difference

    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 0.5 * k + 1.5))

    rows = np.arange(k)[::-1]
    ax.scatter(ranks, rows, color="black", zorder=3)
    for rank_value, row, name in zip(ranks, rows, methods):
        ax.text(rank_value, row + 0.18, name, ha="center", va="bottom", fontsize=9)
        ax.text(
            rank_value,
            row - 0.18,
            f"{rank_value:.2f}",
            ha="center",
            va="top",
            fontsize=8,
            color="gray",
        )

    # Maximal groups of consecutive (by rank) methods within the CD.
    groups: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) <= cd:
            j += 1
        if j > i:
            groups.append((i, j))
    groups = [
        g
        for g in groups
        if not any(h != g and h[0] <= g[0] and g[1] <= h[1] for h in groups)
    ]
    for level, (i, j) in enumerate(groups):
        y = k + 0.2 + 0.25 * level
        ax.plot(
            [ranks[i], ranks[j]], [y, y], color="crimson", lw=3, solid_capstyle="round"
        )

    bar_y = k + 0.2 + 0.25 * (len(groups) + 1)
    x0 = float(ranks.min())
    ax.plot([x0, x0 + cd], [bar_y, bar_y], color="black", lw=2)
    ax.text(
        x0 + cd / 2,
        bar_y + 0.08,
        f"CD = {cd:.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

    ax.set_yticks([])
    ax.set_xlabel("Average rank (lower is better)")
    ax.set_title(
        f"Critical-difference diagram (Friedman p = {result.friedman_p_value:.3g})"
    )
    ax.set_ylim(-0.8, bar_y + 0.6)
    ax.margins(x=0.1)
    return ax
