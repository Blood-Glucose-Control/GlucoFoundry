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
from typing import Any, Sequence

import numpy as np

from .resampling import (
    Statistic,
    _as_1d_float,
    _check_confidence_level,
    _percentile_ci,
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
        """``True`` when the confidence interval excludes zero."""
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

    prop_le = (float(np.sum(deltas <= 0.0)) + 1.0) / (n_boot + 1.0)
    prop_ge = (float(np.sum(deltas >= 0.0)) + 1.0) / (n_boot + 1.0)
    p_value = min(1.0, 2.0 * min(prop_le, prop_ge))

    return ComparisonResult(
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        confidence_level=confidence_level,
        n_boot=n_boot,
        distribution=deltas,
    )
