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
disjoint strata are ``quiet`` (``quiet_night`` True) and ``awake``
(``quiet_night`` False). Ranking stability is assessed as **quiet vs awake** — a
disjoint contrast, so the correlation is not biased toward agreement the way a
subset-vs-full-cohort comparison would be (the full cohort contains the subset).
The ``all`` cohort is still reported by :func:`metric_by_sleep_subset` as a
descriptive reference estimate.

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

from experiments.nocturnal._old_runs import refuse_old_episodes, refuse_old_run
from experiments.nocturnal.covariates import run_model_label
from src.evaluation.stats import spearman_rank_corr

from .significance import clustered_metric_cis

log = logging.getLogger(__name__)

_SUMMARY_FILENAME = "results_summary.json"
_EPISODES_FILENAME = "episodes.parquet"
_QUIET_COLUMN = "quiet_night"

#: Full cohort plus the two sleep-evidence strata, in report order.
_ALL_SUBSET = "all"
_QUIET_SUBSET = "quiet"
_AWAKE_SUBSET = "awake"
_SUBSET_ORDER = (_ALL_SUBSET, _QUIET_SUBSET, _AWAKE_SUBSET)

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
_RANK_STABILITY_COLUMNS = ("dataset", "n_models", "spearman")
_STABILITY_SUMMARY_COLUMNS = ("dataset", "n_models", "spearman", "stable")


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
    ``quiet_night`` flag and the metric. A run missing files, labels or the
    metric (``wql`` on a deterministic run), or one that scored no episode, is
    skipped with a warning.

    A run in an old format is not skipped: it stops the load. That is a run
    without ``input_set``, one that holds only ``nocturnal_results.json``, or
    one whose ``episodes.parquet`` has no ``quiet_night`` column. The
    evaluation always writes the column; it is empty where the data has no
    insulin to tell a quiet night from an awake one, or the evaluation was not
    given ``sleep_evidence``.

    Returns:
        A pandas DataFrame with columns ``model``, ``dataset``, ``patient_id``,
        ``quiet_night`` (bool) and the metric column.

    Raises:
        OldRunError: When a run directory is in an old format.
    """
    import pandas as pd

    frames: list[Any] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        refuse_old_run(run_dir)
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
        model, dataset = run_model_label(summary), summary.get("dataset")
        if model is None or dataset is None:
            log.warning(
                "skipping %s: results_summary.json lacks model or dataset",
                run_dir,
            )
            continue
        refuse_old_episodes(run_dir, episodes.columns, required=(_QUIET_COLUMN,))
        required = {"patient_id", _QUIET_COLUMN, metric}
        if not required.issubset(episodes.columns):
            log.warning(
                "skipping %s: episodes.parquet missing columns %s",
                run_dir,
                sorted(required - set(episodes.columns)),
            )
            continue
        frame = episodes[["patient_id", _QUIET_COLUMN, metric]].copy()
        # Do NOT blanket-cast quiet_night to bool here: bool(NaN) is True, so an
        # astype(bool) would silently turn an unknown night into a quiet one before
        # _with_subsets' notna() filter could drop it. Preserve missing values and
        # let the stratification helper exclude them.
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
    sleep-evidence subset from a single pass. Episodes whose ``quiet_night`` is
    missing (NaN: the data had no insulin to classify the night, or the sleep
    signal was not requested) are dropped with a warning rather than being silently
    coerced to "quiet", so they never bias a stratum.
    """
    import pandas as pd

    _require_columns(episodes, (_QUIET_COLUMN,))
    valid = episodes[_QUIET_COLUMN].notna()
    if not bool(valid.all()):
        log.warning(
            "dropping %d episode(s) with missing %s before stratifying",
            int((~valid).sum()),
            _QUIET_COLUMN,
        )
        episodes = episodes[valid]
    quiet_flag = episodes[_QUIET_COLUMN].astype(bool)
    all_view = episodes.copy()
    all_view.insert(0, "subset", _ALL_SUBSET)
    quiet_view = episodes[quiet_flag].copy()
    quiet_view.insert(0, "subset", _QUIET_SUBSET)
    awake_view = episodes[~quiet_flag].copy()
    awake_view.insert(0, "subset", _AWAKE_SUBSET)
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
    CIs overlap — when awake-behaviour nights are removed. Note the ``all`` row is
    not independent of the strata (``all`` contains both), so treat it as a
    reference, not as a third independent sample. Returns a DataFrame with a
    ``subset`` column plus the columns of
    :func:`~experiments.nocturnal.significance.clustered_metric_cis`.
    """
    import pandas as pd

    # clustered_metric_cis groups by model/dataset and clusters on patient_id, so
    # validate those here for a clear error instead of a later KeyError.
    _require_columns(
        episodes, (_QUIET_COLUMN, "model", "dataset", "patient_id", metric)
    )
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
    """Spearman rank-correlation of the quiet-night ranking vs the awake-night ranking.

    The two strata are **disjoint** (``quiet`` = no horizon bolus, ``awake`` = a
    horizon bolus), so — unlike comparing a subset to the full cohort that contains
    it — this correlation is not biased toward agreement by shared episodes. For
    each dataset, models are scored by their mean ``metric`` on the quiet episodes
    and on the awake episodes; the Spearman correlation over the models present in
    **both** strata measures whether restricting to clean sleep nights preserves
    the model ordering. ``1.0`` means the ranking is unchanged; low or negative
    values flag a ranking driven by awake-behaviour episodes. Fewer than two shared
    models (or all-tied scores) is undefined and reported as ``NaN``.

    Returns a DataFrame with ``dataset``, ``n_models`` and ``spearman``.
    """
    import pandas as pd

    _require_columns(episodes, (_QUIET_COLUMN, "dataset", "model", metric))
    stacked = _with_subsets(episodes)
    strata = stacked[stacked["subset"].isin((_QUIET_SUBSET, _AWAKE_SUBSET))]
    means = (
        strata.groupby(["dataset", "subset", "model"], sort=True)[metric]
        .mean()
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    for dataset, dsub in means.groupby("dataset", sort=True):
        quiet_scores = dsub[dsub["subset"] == _QUIET_SUBSET].set_index("model")[metric]
        awake_scores = dsub[dsub["subset"] == _AWAKE_SUBSET].set_index("model")[metric]
        shared = [m for m in quiet_scores.index if m in awake_scores.index]
        spearman = float("nan")
        if len(shared) >= 2:
            try:
                spearman = spearman_rank_corr(
                    quiet_scores[shared].to_numpy(),
                    awake_scores[shared].to_numpy(),
                )
            except ValueError:
                spearman = float("nan")  # constant scores -> undefined ordering
        rows.append({"dataset": dataset, "n_models": len(shared), "spearman": spearman})
    return pd.DataFrame(rows, columns=pd.Index(_RANK_STABILITY_COLUMNS))


def sleep_stability_summary(
    rank_stability: Any,
    *,
    threshold: float = 0.9,
) -> Any:
    """Add a stable/flipped verdict to :func:`ranking_stability`.

    For each dataset, ``stable`` = ``spearman >= threshold``. An undefined
    (``NaN``) correlation — too few shared models, all-tied scores, or a dataset
    with no awake (or no quiet) episodes to compare — cannot be certified and is
    reported as ``stable=False``.

    This is the short "do conclusions hold on clean sleep nights, or are they
    driven by awake-behaviour episodes?" verdict: a high ``spearman`` means the
    quiet and awake nights rank the models the same way, while a low/negative value
    flags a ranking that flips between the strata.

    Args:
        rank_stability: The output of :func:`ranking_stability`.
        threshold: Minimum Spearman for a dataset to count as stable.

    Returns:
        A DataFrame with ``dataset``, ``n_models``, ``spearman`` and ``stable``.
    """

    _require_columns(rank_stability, ("dataset", "spearman"), name="rank_stability")
    out = rank_stability.copy()
    if "n_models" not in out.columns:
        out["n_models"] = 0
    # NaN >= threshold is False, so undefined rankings are reported as not stable.
    out["stable"] = out["spearman"].ge(threshold).astype(bool)
    return out[list(_STABILITY_SUMMARY_COLUMNS)].reset_index(drop=True)
