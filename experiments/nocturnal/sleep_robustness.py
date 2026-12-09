# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Sleep-misalignment robustness analysis for the nocturnal recipe.

Phase B of the sleep-misalignment / label-noise work: given evaluation runs whose
``episodes.parquet`` carries the per-episode ``quiet_night`` flag (Phase A, written
by ``run_evaluation.py``), assess whether model scores and **rankings** are stable
when the cohort is restricted to "quiet" (likely-sleep) nights, or whether
conclusions are driven by episodes that show awake behaviour (an insulin bolus in
the horizon) and are therefore mislabelled as pure overnight-forecasting cases.

A quiet night has no insulin bolus in the forecast horizon (meals/corrections are
bolused; hypo rescue carbs are not, so a rescue night stays quiet). The two
non-trivial subsets are ``quiet`` (``quiet_night`` True) and ``awake``
(``quiet_night`` False); ``all`` is the full cohort used as the ranking baseline.

Policy layer over :mod:`src.evaluation.stats` and
:mod:`experiments.nocturnal.significance`. Functions return tidy DataFrames;
persistence is the caller's job.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.evaluation.stats import spearman_rank_corr

from .significance import clustered_metric_cis

log = logging.getLogger(__name__)

_SUMMARY_FILENAME = "results_summary.json"
_EPISODES_FILENAME = "episodes.parquet"
_QUIET_COLUMN = "quiet_night"

#: Cohort baseline plus the two sleep-evidence strata, in report order.
_ALL_SUBSET = "all"
_SUBSET_ORDER = (_ALL_SUBSET, "quiet", "awake")

_SLEEP_CI_COLUMNS = (
    "subset",
    "model",
    "dataset",
    "n",
    "n_patients",
    "estimate",
    "ci_low",
    "ci_high",
)
_RANK_STABILITY_COLUMNS = ("dataset", "subset", "n_models", "spearman")
_STABILITY_SUMMARY_COLUMNS = (
    "dataset",
    "n_subsets",
    "min_spearman",
    "worst_subset",
    "stable",
)


def _require_columns(
    frame: Any, columns: Sequence[str], *, name: str = "episodes"
) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_sleep_metrics(run_dirs: Sequence[str | Path], *, metric: str = "rmse") -> Any:
    """Load a tidy per-episode table (with sleep evidence) across run directories.

    Each run directory must hold ``results_summary.json`` (providing the ``model``
    and ``dataset`` labels) and ``episodes.parquet`` with ``patient_id``, the
    ``quiet_night`` flag and the metric. Runs missing files/labels, the metric, or
    — crucially — the ``quiet_night`` column (runs that predate the Phase A sleep
    signal) are skipped with a warning so one old run never breaks the analysis.

    Returns:
        A pandas DataFrame with columns ``model``, ``dataset``, ``patient_id``,
        ``quiet_night`` (bool) and the metric column.
    """
    import pandas as pd

    frames: list[Any] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        summary_path = run_dir / _SUMMARY_FILENAME
        episodes_path = run_dir / _EPISODES_FILENAME
        if not summary_path.is_file() or not episodes_path.is_file():
            log.warning(
                "skipping %s: missing %s or %s",
                run_dir,
                _SUMMARY_FILENAME,
                _EPISODES_FILENAME,
            )
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            episodes = pd.read_parquet(episodes_path)
        except (OSError, ValueError) as exc:
            log.warning("skipping %s: could not read artifacts (%s)", run_dir, exc)
            continue
        if not isinstance(summary, dict):
            log.warning(
                "skipping %s: results_summary.json is not a JSON object", run_dir
            )
            continue
        model, dataset = summary.get("model"), summary.get("dataset")
        if model is None or dataset is None:
            log.warning(
                "skipping %s: results_summary.json lacks model/dataset", run_dir
            )
            continue
        required = {"patient_id", _QUIET_COLUMN, metric}
        if not required.issubset(episodes.columns):
            log.warning(
                "skipping %s: episodes.parquet missing columns %s",
                run_dir,
                sorted(required - set(episodes.columns)),
            )
            continue
        frame = episodes[["patient_id", _QUIET_COLUMN, metric]].copy()
        frame[_QUIET_COLUMN] = frame[_QUIET_COLUMN].astype(bool)
        frame.insert(0, "dataset", str(dataset))
        frame.insert(0, "model", str(model))
        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=pd.Index(["model", "dataset", "patient_id", _QUIET_COLUMN, metric])
        )
    return pd.concat(frames, ignore_index=True)


def _with_subsets(episodes: Any) -> Any:
    """Stack ``all``/``quiet``/``awake`` views into one frame with a ``subset`` column.

    Every episode appears once under ``all`` and once under its stratum (``quiet``
    or ``awake``), so grouping by ``subset`` yields the full cohort and each
    sleep-evidence subset from a single pass.
    """
    import pandas as pd

    _require_columns(episodes, (_QUIET_COLUMN,))
    quiet_flag = episodes[_QUIET_COLUMN].astype(bool)
    all_view = episodes.copy()
    all_view.insert(0, "subset", _ALL_SUBSET)
    quiet_view = episodes[quiet_flag].copy()
    quiet_view.insert(0, "subset", "quiet")
    awake_view = episodes[~quiet_flag].copy()
    awake_view.insert(0, "subset", "awake")
    return pd.concat([all_view, quiet_view, awake_view], ignore_index=True)


def metric_by_sleep_subset(
    episodes: Any,
    *,
    metric: str = "rmse",
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> Any:
    """Per-(subset, model, dataset) estimate + clustered CI (cluster = patient).

    Computes the metric on the full cohort (``all``) and on the ``quiet`` and
    ``awake`` strata, so you can see how each model's error moves — and whether the
    CIs overlap — when awake-behaviour nights are removed. Returns a DataFrame with
    a ``subset`` column plus the columns of
    :func:`~experiments.nocturnal.significance.clustered_metric_cis`.
    """
    import pandas as pd

    _require_columns(episodes, (_QUIET_COLUMN, metric))
    stacked = _with_subsets(episodes)
    frames: list[Any] = []
    for subset in _SUBSET_ORDER:
        sub = stacked[stacked["subset"] == subset]
        if sub.empty:
            continue
        res = clustered_metric_cis(
            sub,
            metric=metric,
            n_boot=n_boot,
            confidence_level=confidence_level,
            random_state=random_state,
        )
        res.insert(0, "subset", subset)
        frames.append(res)
    if not frames:
        return pd.DataFrame(columns=pd.Index(_SLEEP_CI_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def ranking_stability(episodes: Any, *, metric: str = "rmse") -> Any:
    """Spearman rank-correlation of each stratum's model ranking vs the full cohort.

    For each dataset, models are scored by their mean ``metric`` on the full cohort
    (``all``) and on each stratum; the Spearman correlation of a stratum's scores
    against the full-cohort scores (over the models present in both) measures
    whether the **ranking** survives restricting to that stratum. ``1.0`` means the
    ordering is unchanged; low or negative values flag a stratum that reorders the
    models. ``all`` vs itself is ``1.0`` when it has at least two models with
    distinct scores; fewer than two shared models (or all-tied scores) is undefined
    and reported as ``NaN``.

    Returns a DataFrame with ``dataset``, ``subset``, ``n_models`` and ``spearman``.
    """
    import pandas as pd

    _require_columns(episodes, (_QUIET_COLUMN, "dataset", "model", metric))
    stacked = _with_subsets(episodes)
    means = (
        stacked.groupby(["dataset", "subset", "model"], sort=True)[metric]
        .mean()
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    for dataset, dsub in means.groupby("dataset", sort=True):
        base = dsub[dsub["subset"] == _ALL_SUBSET]
        if base.empty:
            log.warning("dataset %r has no %r cohort; skipping", dataset, _ALL_SUBSET)
            continue
        base_scores = base.set_index("model")[metric]
        for subset in _SUBSET_ORDER:
            ssub = dsub[dsub["subset"] == subset]
            if ssub.empty:
                continue
            s_scores = ssub.set_index("model")[metric]
            shared = [m for m in base_scores.index if m in s_scores.index]
            spearman = float("nan")
            if len(shared) >= 2:
                try:
                    spearman = spearman_rank_corr(
                        base_scores[shared].to_numpy(),
                        s_scores[shared].to_numpy(),
                    )
                except ValueError:
                    spearman = float("nan")  # constant scores -> undefined ordering
            rows.append(
                {
                    "dataset": dataset,
                    "subset": subset,
                    "n_models": len(shared),
                    "spearman": spearman,
                }
            )
    return pd.DataFrame(rows, columns=pd.Index(_RANK_STABILITY_COLUMNS))


def sleep_stability_summary(
    rank_stability: Any,
    *,
    threshold: float = 0.9,
) -> Any:
    """Roll up :func:`ranking_stability` into a one-line-per-dataset verdict.

    For each dataset, reports the **worst (minimum) Spearman** rank-correlation
    across the non-baseline strata (``quiet``/``awake`` vs the full cohort), the
    stratum that achieves it, and ``stable`` = ``min_spearman >= threshold``.
    Undefined (``NaN``) correlations are ignored; a dataset with no comparable
    stratum reports ``n_subsets=0`` and ``stable=False``.

    This is the short "do conclusions hold on clean sleep nights, or are they
    driven by awake-behaviour episodes?" summary: a high ``min_spearman`` means the
    model ranking is unchanged by the stratification, while a low/negative value
    flags a stratum that reorders the models.

    Args:
        rank_stability: The output of :func:`ranking_stability`.
        threshold: Minimum worst-case Spearman for a dataset to count as stable.

    Returns:
        A DataFrame with ``dataset``, ``n_subsets``, ``min_spearman``,
        ``worst_subset`` and ``stable``.
    """
    import pandas as pd

    _require_columns(
        rank_stability, ("dataset", "subset", "spearman"), name="rank_stability"
    )
    rows: list[dict[str, Any]] = []
    for dataset, dsub in rank_stability.groupby("dataset", sort=True):
        others = dsub[(dsub["subset"] != _ALL_SUBSET) & dsub["spearman"].notna()]
        if others.empty:
            rows.append(
                {
                    "dataset": dataset,
                    "n_subsets": 0,
                    "min_spearman": float("nan"),
                    "worst_subset": None,
                    "stable": False,
                }
            )
            continue
        worst = others.loc[others["spearman"].idxmin()]
        min_spearman = float(worst["spearman"])
        rows.append(
            {
                "dataset": dataset,
                "n_subsets": int(len(others)),
                "min_spearman": min_spearman,
                "worst_subset": str(worst["subset"]),
                "stable": bool(min_spearman >= threshold),
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(_STABILITY_SUMMARY_COLUMNS))
