# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Cross-anchor robustness analysis for the nocturnal recipe.

Phase 2 of the episode-anchor sensitivity work: given per-anchor evaluation runs
(produced by ``run_evaluation.py --anchor ...`` / ``run_anchor_sweep.sh``), assess
whether model scores and **rankings** are stable across the overnight wall-clock
anchors and the meal-relative anchor, or whether conclusions are anchor-dependent.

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

from experiments.nocturnal._old_runs import refuse_old_run
from experiments.nocturnal.covariates import run_model_label
from src.evaluation.stats import spearman_rank_corr

from .significance import clustered_metric_cis

log = logging.getLogger(__name__)

_SUMMARY_FILENAME = "results_summary.json"
_EPISODES_FILENAME = "episodes.parquet"

_RANK_STABILITY_COLUMNS = ("dataset", "anchor", "n_models", "spearman")
_STABILITY_SUMMARY_COLUMNS = (
    "dataset",
    "n_anchors",
    "min_spearman",
    "worst_anchor",
    "stable",
)


def _require_columns(
    frame: Any, columns: Sequence[str], *, name: str = "episodes"
) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_anchor_metrics(run_dirs: Sequence[str | Path], *, metric: str = "rmse") -> Any:
    """Load a tidy per-episode table across per-anchor runs.

    Each run directory must hold ``results_summary.json`` (providing ``model``,
    ``dataset`` and the sweep ``anchor`` label, e.g. ``"2230"``/``"meal"``) and
    ``episodes.parquet`` (``patient_id`` + the metric). Runs missing files, the
    model or dataset label, the metric, or with unreadable artifacts are skipped
    with a warning. A run whose summary has no ``anchor`` or no ``input_set``
    was written before the evaluation recorded them. It is not skipped and the
    anchor is not guessed from the run directory's name: it stops the load.

    Returns:
        A pandas DataFrame with columns ``model``, ``dataset``, ``anchor``,
        ``patient_id`` and the metric column.

    Raises:
        OldRunError: When a run directory is in an old format.
    """
    import pandas as pd

    frames: list[Any] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        refuse_old_run(run_dir, fields=("input_set", "anchor"))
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
        model, dataset, anchor = (
            run_model_label(summary),
            summary.get("dataset"),
            summary.get("anchor"),
        )
        if model is None or dataset is None or anchor is None:
            log.warning(
                "skipping %s: results_summary.json lacks model or dataset", run_dir
            )
            continue
        if "patient_id" not in episodes.columns or metric not in episodes.columns:
            log.warning(
                "skipping %s: episodes.parquet missing patient_id/%r", run_dir, metric
            )
            continue
        frame = episodes[["patient_id", metric]].copy()
        frame.insert(0, "anchor", str(anchor))
        frame.insert(0, "dataset", str(dataset))
        frame.insert(0, "model", str(model))
        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=pd.Index(["model", "dataset", "anchor", "patient_id", metric])
        )
    return pd.concat(frames, ignore_index=True)


def metric_by_anchor(
    episodes: Any,
    *,
    metric: str = "rmse",
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> Any:
    """Per-(anchor, model, dataset) estimate + clustered CI (cluster = patient).

    Shows how each model's metric moves across anchors. Returns a DataFrame with
    an ``anchor`` column plus the columns of
    :func:`~experiments.nocturnal.significance.clustered_metric_cis`.
    """
    import pandas as pd

    _require_columns(episodes, ("anchor", metric))
    frames: list[Any] = []
    for anchor, sub in episodes.groupby("anchor", sort=True):
        res = clustered_metric_cis(
            sub,
            metric=metric,
            n_boot=n_boot,
            confidence_level=confidence_level,
            random_state=random_state,
        )
        res.insert(0, "anchor", anchor)
        frames.append(res)
    if not frames:
        return pd.DataFrame(
            columns=pd.Index(
                [
                    "anchor",
                    "model",
                    "dataset",
                    "n",
                    "n_patients",
                    "estimate",
                    "ci_low",
                    "ci_high",
                ]
            )
        )
    return pd.concat(frames, ignore_index=True)


def ranking_stability(
    episodes: Any,
    *,
    metric: str = "rmse",
    baseline_anchor: str = "0000",
) -> Any:
    """Spearman rank-correlation of per-anchor model rankings vs a baseline anchor.

    For each dataset, models are scored by their mean ``metric`` at each anchor;
    the Spearman correlation of an anchor's scores against the baseline anchor's
    scores (over the models present in both) measures whether the **ranking** is
    stable. ``1.0`` means identical ordering; low or negative values flag
    anchor-dependent rankings. The baseline vs itself is ``1.0`` **when it has at
    least two models with distinct scores**; a ranking of fewer than two models
    (or all-tied scores) is undefined and reported as ``NaN``.

    Returns a DataFrame with ``dataset``, ``anchor``, ``n_models`` and
    ``spearman``.
    """
    import pandas as pd

    _require_columns(episodes, ("dataset", "anchor", "model", metric))
    means = (
        episodes.groupby(["dataset", "anchor", "model"], sort=True)[metric]
        .mean()
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    for dataset, dsub in means.groupby("dataset", sort=True):
        base = dsub[dsub["anchor"] == baseline_anchor]
        if base.empty:
            log.warning(
                "dataset %r has no baseline anchor %r; skipping",
                dataset,
                baseline_anchor,
            )
            continue
        base_scores = base.set_index("model")[metric]
        for anchor, asub in dsub.groupby("anchor", sort=True):
            a_scores = asub.set_index("model")[metric]
            shared = [m for m in base_scores.index if m in a_scores.index]
            spearman = float("nan")
            if len(shared) >= 2:
                try:
                    spearman = spearman_rank_corr(
                        base_scores[shared].to_numpy(),
                        a_scores[shared].to_numpy(),
                    )
                except ValueError:
                    spearman = float("nan")  # constant scores -> undefined ordering
            rows.append(
                {
                    "dataset": dataset,
                    "anchor": anchor,
                    "n_models": len(shared),
                    "spearman": spearman,
                }
            )
    return pd.DataFrame(rows, columns=pd.Index(_RANK_STABILITY_COLUMNS))


def anchor_stability_summary(
    rank_stability: Any,
    *,
    baseline_anchor: str = "0000",
    threshold: float = 0.9,
) -> Any:
    """Roll up :func:`ranking_stability` into a one-line-per-dataset verdict.

    For each dataset, reports the **worst (minimum) Spearman** rank-correlation
    across the non-baseline anchors (the worst-case ranking agreement vs the
    baseline), the anchor that achieves it, and ``stable`` = ``min_spearman >=
    threshold``. Undefined (``NaN``) correlations are ignored; a dataset with no
    comparable non-baseline anchor reports ``n_anchors=0`` and ``stable=False``.

    This is the short "are conclusions stable or anchor-dependent?" summary: a
    high ``min_spearman`` means model rankings hold across all anchors, while a
    low/negative value flags an anchor that reorders the models.

    Args:
        rank_stability: The output of :func:`ranking_stability`.
        baseline_anchor: The anchor used as the ranking baseline (excluded).
        threshold: Minimum worst-case Spearman for a dataset to count as stable.

    Returns:
        A DataFrame with ``dataset``, ``n_anchors``, ``min_spearman``,
        ``worst_anchor`` and ``stable``.
    """
    import pandas as pd

    _require_columns(
        rank_stability, ("dataset", "anchor", "spearman"), name="rank_stability"
    )
    rows: list[dict[str, Any]] = []
    for dataset, dsub in rank_stability.groupby("dataset", sort=True):
        others = dsub[(dsub["anchor"] != baseline_anchor) & dsub["spearman"].notna()]
        if others.empty:
            rows.append(
                {
                    "dataset": dataset,
                    "n_anchors": 0,
                    "min_spearman": float("nan"),
                    "worst_anchor": None,
                    "stable": False,
                }
            )
            continue
        worst = others.loc[others["spearman"].idxmin()]
        min_spearman = float(worst["spearman"])
        rows.append(
            {
                "dataset": dataset,
                "n_anchors": int(len(others)),
                "min_spearman": min_spearman,
                "worst_anchor": str(worst["anchor"]),
                "stable": bool(min_spearman >= threshold),
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(_STABILITY_SUMMARY_COLUMNS))
