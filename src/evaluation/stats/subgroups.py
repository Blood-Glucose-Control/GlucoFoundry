# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Subgroup / stratified metric analysis.

Clinical utility hinges on performance *within* subgroups (e.g. by age, sex, or
treatment regimen), not just in aggregate. These helpers compute a metric per
subgroup (optionally with clustered confidence intervals) and compare each
subgroup to a reference subgroup with an **unpaired** clustered bootstrap —
different subgroups are different observations/patients, so the comparison is
two-sample rather than paired.

Generic: a "subgroup" is any value of a grouping column, a "cluster" is any
grouping id (e.g. patient), and the metric column and subgroup definitions are
recipe policy. Inputs are tidy per-observation DataFrames (one row per episode).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .resampling import (
    Statistic,
    _check_confidence_level,
    _grouped_indices,
    _percentile_ci,
    cluster_bootstrap,
)


@dataclass(frozen=True)
class SubgroupComparison:
    """Difference of a subgroup's metric versus a reference subgroup.

    Attributes:
        group: The subgroup being compared.
        reference: The reference subgroup.
        delta: ``statistic(group) - statistic(reference)``.
        ci_low: Lower confidence bound on the difference.
        ci_high: Upper confidence bound on the difference.
        p_value: Two-sided bootstrap p-value for ``H0: delta == 0``.
        n_group: Observation count in the subgroup.
        n_reference: Observation count in the reference subgroup.
    """

    group: Any
    reference: Any
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_group: int
    n_reference: int

    @property
    def significant(self) -> bool:
        """``True`` when the confidence interval excludes zero."""
        return not (self.ci_low <= 0.0 <= self.ci_high)


def _finite_values_and_clusters(
    frame: Any, metric: str, cluster_col: str | None
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(frame[metric].to_numpy(), dtype=np.float64)
    mask = np.isfinite(values)
    values = values[mask]
    if cluster_col is not None:
        clusters = np.asarray(frame[cluster_col].to_numpy())[mask]
    else:
        clusters = np.arange(values.size)  # each observation is its own cluster
    return values, clusters


def stratified_metrics(
    df: Any,
    *,
    metric_cols: Sequence[str],
    group_col: str,
    statistic: Statistic = np.mean,
    cluster_col: str | None = None,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> Any:
    """Compute each metric per subgroup, optionally with clustered CIs.

    Args:
        df: Tidy per-observation DataFrame.
        metric_cols: Metric columns to summarize.
        group_col: Column whose distinct values define the subgroups.
        statistic: Callable over a 1-D array (default mean).
        cluster_col: When given, add a clustered bootstrap CI per subgroup/metric.
        n_boot, confidence_level, random_state: Bootstrap controls (used only
            when ``cluster_col`` is set).

    Returns:
        A tidy DataFrame with columns ``group``, ``metric``, ``n``, ``estimate``
        and (when ``cluster_col`` is set) ``ci_low`` / ``ci_high``.
    """
    import pandas as pd

    if cluster_col is not None:
        # Validate the global bootstrap controls up front so a real
        # misconfiguration fails loudly instead of being silently turned into
        # NaN CIs for every subgroup below.
        if n_boot < 1:
            raise ValueError(f"n_boot must be >= 1, got {n_boot}")
        _check_confidence_level(confidence_level)

    rows: list[dict[str, Any]] = []
    for group_value, sub in df.groupby(group_col, sort=True):
        for metric in metric_cols:
            values, clusters = _finite_values_and_clusters(sub, metric, cluster_col)
            row: dict[str, Any] = {
                "group": group_value,
                "metric": metric,
                "n": int(values.size),
                "estimate": float(statistic(values)) if values.size else float("nan"),
            }
            if cluster_col is not None and values.size:
                if len(_grouped_indices(clusters)) < 2:
                    # A subgroup with fewer than two clusters can't support a
                    # clustered CI; report NaN for that subgroup rather than
                    # failing the whole table. (Invalid cluster ids still raise.)
                    row["ci_low"] = float("nan")
                    row["ci_high"] = float("nan")
                else:
                    res = cluster_bootstrap(
                        values,
                        clusters,
                        statistic=statistic,
                        n_boot=n_boot,
                        confidence_level=confidence_level,
                        random_state=random_state,
                    )
                    row["ci_low"] = res.ci_low
                    row["ci_high"] = res.ci_high
            rows.append(row)
    return pd.DataFrame(rows)


def _two_sample_cluster_bootstrap(
    a: np.ndarray,
    clusters_a: np.ndarray,
    b: np.ndarray,
    clusters_b: np.ndarray,
    *,
    statistic: Statistic,
    n_boot: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Unpaired clustered bootstrap of ``statistic(a) - statistic(b)``."""
    groups_a = _grouped_indices(clusters_a)
    groups_b = _grouped_indices(clusters_b)
    ka, kb = len(groups_a), len(groups_b)
    if ka < 2 or kb < 2:
        raise ValueError(
            "subgroup_comparison needs >= 2 distinct clusters per subgroup; "
            "with one cluster every replicate is identical and the CI/p-value "
            "would be misleading"
        )

    # When every observation is its own cluster (e.g. cluster_col=None), resampling
    # clusters is identical to i.i.d. resampling of observations, so resample indices
    # directly instead of concatenating many single-element arrays per replicate.
    singleton_a = ka == a.size
    singleton_b = kb == b.size

    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        if singleton_a:
            sample_a = a[rng.integers(0, a.size, a.size)]
        else:
            sample_a = a[np.concatenate([groups_a[c] for c in rng.integers(0, ka, ka)])]
        if singleton_b:
            sample_b = b[rng.integers(0, b.size, b.size)]
        else:
            sample_b = b[np.concatenate([groups_b[c] for c in rng.integers(0, kb, kb)])]
        deltas[i] = float(statistic(sample_a)) - float(statistic(sample_b))

    delta = float(statistic(a)) - float(statistic(b))
    ci_low, ci_high = _percentile_ci(deltas, confidence_level)
    prop_le = (float(np.sum(deltas <= 0.0)) + 1.0) / (n_boot + 1.0)
    prop_ge = (float(np.sum(deltas >= 0.0)) + 1.0) / (n_boot + 1.0)
    p_value = min(1.0, 2.0 * min(prop_le, prop_ge))
    return delta, ci_low, ci_high, p_value


def subgroup_comparison(
    df: Any,
    *,
    metric: str,
    group_col: str,
    reference: Any,
    cluster_col: str | None = None,
    statistic: Statistic = np.mean,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> list[SubgroupComparison]:
    """Compare every subgroup's metric to a ``reference`` subgroup.

    Subgroups are independent samples, so this uses an **unpaired** clustered
    bootstrap (clusters are resampled within each subgroup independently). When
    ``cluster_col`` is ``None`` each observation is treated as its own cluster
    (an ordinary bootstrap).

    Returns one :class:`SubgroupComparison` per non-reference subgroup, ordered
    by subgroup value. Raises ``ValueError`` if ``reference`` is not present.
    """
    groups = {value: sub for value, sub in df.groupby(group_col, sort=True)}
    if reference not in groups:
        raise ValueError(f"reference subgroup {reference!r} not found in {group_col!r}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    _check_confidence_level(confidence_level)

    rng = np.random.default_rng(random_state)
    ref_values, ref_clusters = _finite_values_and_clusters(
        groups[reference], metric, cluster_col
    )
    if ref_values.size == 0:
        raise ValueError(f"reference subgroup {reference!r} has no finite {metric!r}")

    results: list[SubgroupComparison] = []
    for group_value, sub in groups.items():
        if group_value == reference:
            continue
        values, clusters = _finite_values_and_clusters(sub, metric, cluster_col)
        if values.size == 0:
            continue
        delta, ci_low, ci_high, p_value = _two_sample_cluster_bootstrap(
            values,
            clusters,
            ref_values,
            ref_clusters,
            statistic=statistic,
            n_boot=n_boot,
            confidence_level=confidence_level,
            rng=rng,
        )
        results.append(
            SubgroupComparison(
                group=group_value,
                reference=reference,
                delta=delta,
                ci_low=ci_low,
                ci_high=ci_high,
                p_value=p_value,
                n_group=int(values.size),
                n_reference=int(ref_values.size),
            )
        )
    return results
