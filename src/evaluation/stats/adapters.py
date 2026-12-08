# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Adapters that shape tidy stats inputs from the generic run manifest.

The only **toolkit-wide** results artifact is the run manifest (schema v2.0,
written by every workflow run and read via
:mod:`src.workflows.runtime.manifest_reader`). This module bridges its
*run-level* metrics into the datasets-by-methods score table that
:func:`~src.evaluation.stats.critical_difference` consumes.

**Scope (mechanism vs policy).** This is a thin, generic pivot: the caller
supplies *how* to label each run's method and dataset (callables), so no
manifest-layout or glucose assumptions live here. *Per-observation*
(episode-level) inputs for the clustered/subgroup functions are recipe-specific
artifacts (e.g. nocturnal's ``episodes.parquet``) and are shaped by the
experiment recipe, not by core.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

if (
    TYPE_CHECKING
):  # pragma: no cover - typing only, avoids an evaluation->workflows import
    from src.workflows.runtime.manifest_reader import RunRecord

#: A run record is anything exposing a numeric ``key_metrics`` mapping, e.g.
#: :class:`src.workflows.runtime.manifest_reader.RunRecord`.
Run = Any


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values))


def score_matrix_from_runs(
    records: Sequence["RunRecord"],
    *,
    method: Callable[[Any], str],
    dataset: Callable[[Any], str],
    metric: str,
    aggregate: Callable[[Sequence[float]], float] = _mean,
) -> Any:
    """Pivot run-level manifests into a datasets-by-methods score table.

    For each run, reads ``metric`` from its numeric ``key_metrics`` and places it
    at cell ``(dataset(run), method(run))``. Runs missing ``metric`` are skipped;
    duplicate ``(dataset, method)`` cells are combined with ``aggregate`` (mean by
    default). Row/column order follows first appearance so the result is
    deterministic.

    Args:
        records: Run records exposing a numeric ``key_metrics`` mapping (e.g.
            :class:`~src.workflows.runtime.manifest_reader.RunRecord` from
            :func:`~src.workflows.runtime.manifest_reader.load_runs`).
        method: Callable mapping a run to its method/model label (the matrix
            columns). The manifest has no first-class ``model`` field, so the
            caller derives this (e.g. from ``model_config_path`` or
            ``workflow_name``).
        dataset: Callable mapping a run to its dataset label (the matrix rows).
        metric: Key into each run's ``key_metrics``.
        aggregate: How to combine multiple runs that share a ``(dataset, method)``
            cell (e.g. repeats/seeds). Defaults to the mean.

    Returns:
        A pandas ``DataFrame`` indexed by dataset with one column per method,
        directly consumable by
        :func:`~src.evaluation.stats.critical_difference`.

    Raises:
        ValueError: If no run reports ``metric``, or the resulting grid is
            incomplete (some ``(dataset, method)`` cell has no run) — a complete,
            finite table is required by ``critical_difference``.
    """
    import pandas as pd

    cells: dict[tuple[str, str], list[float]] = {}
    datasets: list[str] = []
    methods: list[str] = []
    for run in records:
        metrics = run.key_metrics
        if metric not in metrics:
            continue
        d, m = str(dataset(run)), str(method(run))
        cells.setdefault((d, m), []).append(float(metrics[metric]))
        if d not in datasets:
            datasets.append(d)
        if m not in methods:
            methods.append(m)

    if not cells:
        raise ValueError(f"no runs report metric {metric!r}")

    missing = [(d, m) for d in datasets for m in methods if (d, m) not in cells]
    if missing:
        raise ValueError(
            "incomplete score grid; every (dataset, method) pair needs a run. "
            f"Missing cells: {missing}"
        )

    data = {m: [aggregate(cells[(d, m)]) for d in datasets] for m in methods}
    return pd.DataFrame(data, index=pd.Index(datasets, name="dataset"))
