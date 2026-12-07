# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Clustered (grouped) resampling for uncertainty estimation.

Observations in glucose research are typically **nested within clusters** — for
example, many episodes per patient. A naive i.i.d. bootstrap treats those
correlated observations as independent and therefore *understates* uncertainty.
The helpers here resample whole clusters with replacement, which respects that
correlation structure.

These primitives are **generic**: a "cluster" is any grouping id and a
"statistic" is any callable over a 1-D array. The domain policy (cluster =
patient, which metric, how many bootstrap resamples) lives in the experiment
recipe, not here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

#: A statistic maps a 1-D array of values to a single scalar (e.g. ``np.mean``).
Statistic = Callable[[np.ndarray], float]


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate plus a bootstrap confidence interval.

    Attributes:
        estimate: The statistic evaluated on the observed data.
        ci_low: Lower confidence bound (percentile method).
        ci_high: Upper confidence bound (percentile method).
        confidence_level: The two-sided confidence level (e.g. ``0.95``).
        distribution: The bootstrap replicates (length ``n_boot``).
    """

    estimate: float
    ci_low: float
    ci_high: float
    confidence_level: float
    distribution: np.ndarray


def _as_1d_float(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite (no NaN/Inf)")
    return array


def _is_nan_scalar(value: Any) -> bool:
    """``True`` for any NaN scalar (Python/NumPy float of any width, Decimal).

    ``math.isnan`` accepts any real scalar and raises for non-numeric objects
    (strings, ``None``, ``pd.NA``), so it catches ``np.float32('nan')`` and
    ``Decimal('nan')`` that an ``isinstance(x, float)`` check would miss.
    """
    try:
        return math.isnan(value)
    except (TypeError, ValueError):
        return False


def _grouped_indices(cluster_ids: Sequence[Any] | np.ndarray) -> list[np.ndarray]:
    """Return, for each distinct cluster, the array of row indices it owns.

    Cluster order follows first appearance so results are deterministic.
    """
    labels = np.asarray(cluster_ids)
    if labels.ndim != 1:
        raise ValueError(f"cluster_ids must be 1-D, got shape {labels.shape}")
    if labels.dtype.kind in "fc":
        has_nan = bool(np.isnan(labels).any())
    elif labels.dtype.kind == "O":
        # Object columns (e.g. from pandas) can hold NaN ids of any numeric
        # type (float32, Decimal, ...), not just Python float.
        has_nan = any(_is_nan_scalar(x) for x in labels.tolist())
    else:
        has_nan = False
    if has_nan:
        raise ValueError(
            "cluster_ids must not contain NaN (each NaN would form its own "
            "single-row cluster and corrupt the resampling)"
        )
    order: dict[Any, int] = {}
    buckets: list[list[int]] = []
    for row, label in enumerate(labels.tolist()):
        bucket = order.get(label)
        if bucket is None:
            order[label] = len(buckets)
            buckets.append([row])
        else:
            buckets[bucket].append(row)
    return [np.asarray(rows, dtype=np.intp) for rows in buckets]


def _validate_pair(
    values: np.ndarray, cluster_ids: Sequence[Any] | np.ndarray
) -> list[np.ndarray]:
    labels = np.asarray(cluster_ids)
    if labels.ndim != 1:
        raise ValueError(f"cluster_ids must be 1-D, got shape {labels.shape}")
    if values.size != labels.size:
        raise ValueError(
            "values and cluster_ids must have the same length: "
            f"{values.size} != {labels.size}"
        )
    if values.size == 0:
        raise ValueError("values must be non-empty")
    return _grouped_indices(labels)


def _check_confidence_level(confidence_level: float) -> None:
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")


def _percentile_ci(
    distribution: np.ndarray, confidence_level: float
) -> tuple[float, float]:
    _check_confidence_level(confidence_level)
    alpha = 1.0 - confidence_level
    low, high = np.percentile(distribution, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def cluster_bootstrap(
    values: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[Any] | np.ndarray,
    *,
    statistic: Statistic = np.mean,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> BootstrapResult:
    """Bootstrap a statistic by resampling whole clusters with replacement.

    Each replicate draws ``k`` clusters (with replacement, ``k`` = number of
    observed clusters), pools their member values, and evaluates ``statistic``.
    The confidence interval uses the percentile method.

    Args:
        values: Per-observation values (e.g. a per-episode metric).
        cluster_ids: Cluster label per observation (e.g. patient id).
        statistic: Callable over a 1-D array returning a scalar. Defaults to the
            mean. For RMSE, pass squared errors as ``values`` with
            ``statistic=lambda v: float(np.sqrt(np.mean(v)))``.
        n_boot: Number of bootstrap replicates.
        confidence_level: Two-sided confidence level in ``(0, 1)``.
        random_state: Seed or NumPy ``Generator`` for reproducibility.

    Returns:
        A :class:`BootstrapResult`.
    """
    array = _as_1d_float(values, name="values")
    groups = _validate_pair(array, cluster_ids)
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    _check_confidence_level(confidence_level)
    if len(groups) < 2:
        raise ValueError(
            "cluster_bootstrap needs >= 2 distinct clusters; with one cluster "
            "every replicate is identical and the CI collapses to zero width"
        )
    rng = np.random.default_rng(random_state)

    k = len(groups)
    replicates = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.integers(0, k, size=k)
        idx = np.concatenate([groups[c] for c in chosen])
        replicates[i] = float(statistic(array[idx]))

    ci_low, ci_high = _percentile_ci(replicates, confidence_level)
    return BootstrapResult(
        estimate=float(statistic(array)),
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        distribution=replicates,
    )


def intraclass_correlation(
    values: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[Any] | np.ndarray,
) -> float:
    """One-way random-effects intraclass correlation, ICC(1).

    Estimates the fraction of total variance attributable to between-cluster
    differences via a one-way ANOVA (supports unequal cluster sizes). Returns a
    value in ``[0, 1]`` (negative estimates, which indicate no clustering, are
    clamped to ``0``). Requires at least two clusters.
    """
    array = _as_1d_float(values, name="values")
    groups = _validate_pair(array, cluster_ids)
    k = len(groups)
    if k < 2:
        raise ValueError("intraclass_correlation requires at least two clusters")

    n_total = array.size
    grand_mean = float(array.mean())
    sizes = np.array([g.size for g in groups], dtype=np.float64)
    group_means = np.array([float(array[g].mean()) for g in groups])

    ss_between = float(np.sum(sizes * (group_means - grand_mean) ** 2))
    ss_within = float(
        np.sum([np.sum((array[g] - group_means[i]) ** 2) for i, g in enumerate(groups)])
    )

    df_between = k - 1
    df_within = n_total - k
    if df_within <= 0:
        raise ValueError(
            "intraclass_correlation requires more observations than clusters"
        )

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    # Size correction for unequal clusters (Snedecor & Cochran).
    n0 = (n_total - float(np.sum(sizes**2)) / n_total) / df_between
    denom = ms_between + (n0 - 1.0) * ms_within
    if denom <= 0:
        return 0.0
    icc = (ms_between - ms_within) / denom
    return float(max(0.0, icc))


def design_effect(
    values: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[Any] | np.ndarray,
) -> float:
    """Clustering design effect ``DEFF = 1 + (m - 1) * ICC``.

    ``m`` is the mean cluster size and ICC is :func:`intraclass_correlation`.
    A value near ``1`` means clustering barely inflates variance; larger values
    mean the effective sample size is much smaller than the raw count.
    """
    groups = _validate_pair(_as_1d_float(values, name="values"), cluster_ids)
    mean_size = float(np.mean([g.size for g in groups]))
    icc = intraclass_correlation(values, cluster_ids)
    return 1.0 + (mean_size - 1.0) * icc
