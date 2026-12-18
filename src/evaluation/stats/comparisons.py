# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Paired model comparisons with clustered resampling.

Compares two models measured on the **same observations** (e.g. the same
episodes), resampling whole clusters so the paired, within-cluster correlation
is respected. Returns the difference of a statistic with a bootstrap confidence
interval and a two-sided bootstrap p-value.

Generic by design: ``a`` and ``b`` are aligned per-observation values for the
two models, a "cluster" is any grouping id, and the "statistic" is any callable
over a 1-D array. Which models, metric, and cluster column are recipe policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .resampling import (
    Statistic,
    _as_1d_float,
    _check_confidence_level,
    _check_ratio_inputs,
    _cluster_sums,
    _finite_percentile_ci,
    _percentile_ci,
    _ratio,
    _resampled_cluster_sums,
    _validate_pair,
)


@dataclass(frozen=True)
class ComparisonResult:
    """Paired difference ``statistic(a) - statistic(b)`` with uncertainty.

    Attributes:
        delta: The observed difference of statistics (``a`` minus ``b``).
        ci_low: Lower confidence bound on the difference.
        ci_high: Upper confidence bound on the difference.
        p_value: Two-sided bootstrap p-value for ``H0: delta == 0``.
        confidence_level: The two-sided confidence level.
        n_boot: Number of bootstrap replicates.
        distribution: The bootstrap replicate differences (length ``n_boot``).
    """

    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    confidence_level: float
    n_boot: int
    distribution: np.ndarray

    @property
    def significant(self) -> bool:
        """``True`` when the confidence interval is defined and excludes zero."""
        if not (np.isfinite(self.ci_low) and np.isfinite(self.ci_high)):
            return False
        return not (self.ci_low <= 0.0 <= self.ci_high)


def paired_cluster_bootstrap(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[Any] | np.ndarray,
    *,
    statistic: Statistic = np.mean,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> ComparisonResult:
    """Compare two models' per-observation values with clustered resampling.

    ``a`` and ``b`` must be aligned (same length, same observation order) and
    share the ``cluster_ids`` grouping. Each replicate draws the **same** set of
    resampled clusters for both models (so the comparison stays paired) and
    records ``statistic(a_resample) - statistic(b_resample)``.

    The confidence interval uses the percentile method. The two-sided p-value is
    the bootstrap proportion of replicate differences on the opposite side of
    zero from ``delta`` (with a ``+1`` smoothing so it is never exactly zero).

    Args:
        a: Per-observation values for model A (e.g. per-episode RMSE).
        b: Per-observation values for model B, aligned with ``a``.
        cluster_ids: Cluster label per observation (e.g. patient id).
        statistic: Callable over a 1-D array returning a scalar (default mean).
        n_boot: Number of bootstrap replicates.
        confidence_level: Two-sided confidence level in ``(0, 1)``.
        random_state: Seed or NumPy ``Generator`` for reproducibility.

    Returns:
        A :class:`ComparisonResult`.
    """
    arr_a = _as_1d_float(a, name="a")
    arr_b = _as_1d_float(b, name="b")
    if arr_a.size != arr_b.size:
        raise ValueError(
            f"a and b must have the same length: {arr_a.size} != {arr_b.size}"
        )
    groups = _validate_pair(arr_a, cluster_ids)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    _check_confidence_level(confidence_level)
    if len(groups) < 2:
        raise ValueError(
            "paired_cluster_bootstrap needs >= 2 distinct clusters; with one "
            "cluster every replicate is identical and the CI collapses to zero"
        )
    rng = np.random.default_rng(random_state)

    k = len(groups)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.integers(0, k, size=k)
        idx = np.concatenate([groups[c] for c in chosen])
        deltas[i] = float(statistic(arr_a[idx])) - float(statistic(arr_b[idx]))

    delta = float(statistic(arr_a)) - float(statistic(arr_b))
    ci_low, ci_high = _percentile_ci(deltas, confidence_level)

    return ComparisonResult(
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=_bootstrap_p_value(deltas),
        confidence_level=confidence_level,
        n_boot=n_boot,
        distribution=deltas,
    )


def _bootstrap_p_value(deltas: np.ndarray) -> float:
    """Two-sided smoothed bootstrap p-value for ``H0: delta == 0``."""
    n = deltas.size
    prop_le = (float(np.sum(deltas <= 0.0)) + 1.0) / (n + 1.0)
    prop_ge = (float(np.sum(deltas >= 0.0)) + 1.0) / (n + 1.0)
    return min(1.0, 2.0 * min(prop_le, prop_ge))


def paired_cluster_ratio_bootstrap(
    numerator_a: Sequence[float] | np.ndarray,
    denominator_a: Sequence[float] | np.ndarray,
    numerator_b: Sequence[float] | np.ndarray,
    denominator_b: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[Any] | np.ndarray,
    *,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> ComparisonResult:
    """Compare two ratios of sums that share clusters.

    Estimates ``f(sum(num_a) / sum(den_a)) - f(sum(num_b) / sum(den_b))``, where
    ``f`` is ``transform`` (identity by default). Each replicate resamples the
    **same** clusters for both ratios, so the comparison stays paired when the
    two quantities come from the same clusters (for example, one patient's
    errors in two glucose ranges). A row may contribute to either side or both;
    pass zeros for the side it does not contribute to.

    The CI and the smoothed two-sided p-value (as in
    :func:`paired_cluster_bootstrap`) are computed over finite replicate
    differences. Replicates where either resampled denominator sums to zero are
    ``NaN``. The CI and p-value are ``NaN`` when either side has fewer than two
    clusters with a non-zero denominator.

    Raises:
        ValueError: On mismatched lengths, non-finite values, fewer than two
            clusters, or either denominator summing to zero.
    """
    num_a, den_a, num_b, den_b = _check_ratio_inputs(
        {
            "numerator_a": numerator_a,
            "denominator_a": denominator_a,
            "numerator_b": numerator_b,
            "denominator_b": denominator_b,
        },
        n_boot,
        confidence_level,
    )
    sums = _cluster_sums([num_a, den_a, num_b, den_b], cluster_ids)
    if sums[0].size < 2:
        raise ValueError("paired_cluster_ratio_bootstrap needs >= 2 distinct clusters")
    if float(sums[1].sum()) == 0.0 or float(sums[3].sum()) == 0.0:
        raise ValueError("denominator_a and denominator_b must not sum to zero")
    rng = np.random.default_rng(random_state)
    rep = _resampled_cluster_sums(sums, n_boot=n_boot, rng=rng)
    deltas = _ratio(rep[0], rep[1], transform) - _ratio(rep[2], rep[3], transform)
    totals = [np.array([s.sum()]) for s in sums]
    delta = float(
        (
            _ratio(totals[0], totals[1], transform)
            - _ratio(totals[2], totals[3], transform)
        )[0]
    )
    ci_low, ci_high = _finite_percentile_ci(
        deltas, confidence_level, [sums[1], sums[3]]
    )
    finite = deltas[np.isfinite(deltas)]
    p_value = (
        _bootstrap_p_value(finite)
        if np.isfinite(ci_low) and np.isfinite(ci_high)
        else float("nan")
    )
    return ComparisonResult(
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        confidence_level=confidence_level,
        n_boot=n_boot,
        distribution=deltas,
    )
