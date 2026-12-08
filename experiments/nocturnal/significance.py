# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Significance analysis for the nocturnal recipe.

Thin **policy** layer over the generic statistics module
(:mod:`src.evaluation.stats`). The recipe decides the policy — the cluster is the
``patient_id``, paired episodes are aligned on ``(patient_id, anchor)``, and the
metric defaults to ``rmse`` — while the clustered bootstrap, paired comparison,
and critical-difference machinery stays generic in core.

Functions return tidy DataFrames / typed result objects; persisting a report is
left to the caller (a script, the summarizer, or a notebook).

Subgroup / fairness analysis (by age, sex, regimen, sensor) is intentionally not
included here: the per-episode table carries no demographic columns yet. That
plumbing + analysis is tracked separately (see the subgroup-metadata issue) and
will slot onto :func:`src.evaluation.stats.stratified_metrics` /
:func:`src.evaluation.stats.subgroup_comparison` once the columns are available.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.evaluation.stats import (
    CriticalDifferenceResult,
    cluster_bootstrap,
    critical_difference,
    paired_cluster_bootstrap,
)

log = logging.getLogger(__name__)

_SUMMARY_FILENAME = "results_summary.json"
_EPISODES_FILENAME = "episodes.parquet"

_CI_COLUMNS = ("model", "dataset", "n", "n_patients", "estimate", "ci_low", "ci_high")
_PAIRED_COLUMNS = (
    "dataset",
    "model",
    "reference",
    "n_paired",
    "n_patients",
    "delta",
    "ci_low",
    "ci_high",
    "p_value",
    "significant",
)


def _check_bootstrap_args(n_boot: int, confidence_level: float) -> None:
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")


def load_episode_metrics(
    run_dirs: Sequence[str | Path], *, metric: str = "rmse"
) -> Any:
    """Load a tidy per-episode table across run directories.

    Each run directory is expected to hold ``results_summary.json`` (providing the
    ``model`` and ``dataset`` labels) and ``episodes.parquet`` (one row per episode
    with ``patient_id``, ``anchor`` and scalar metrics). Runs missing either file,
    the labels, or ``metric`` are skipped with a warning so one bad run never
    breaks the analysis.

    Returns:
        A pandas DataFrame with columns ``model``, ``dataset``, ``patient_id``,
        ``anchor`` and the metric column (named by the ``metric`` argument, e.g.
        ``rmse``).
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
            # Malformed JSON / unreadable or corrupt parquet: skip this run so one
            # bad artifact never aborts the whole load. (JSONDecodeError and
            # pyarrow's ArrowInvalid both subclass ValueError.)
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
        required = {"patient_id", "anchor", metric}
        if not required.issubset(episodes.columns):
            log.warning(
                "skipping %s: episodes.parquet missing columns %s",
                run_dir,
                sorted(required - set(episodes.columns)),
            )
            continue
        frame = episodes[["patient_id", "anchor", metric]].copy()
        frame.insert(0, "dataset", str(dataset))
        frame.insert(0, "model", str(model))
        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=pd.Index(["model", "dataset", "patient_id", "anchor", metric])
        )
    return pd.concat(frames, ignore_index=True)


def clustered_metric_cis(
    episodes: Any,
    *,
    metric: str = "rmse",
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> Any:
    """Per-(model, dataset) point estimate and clustered CI (cluster = patient).

    Returns a DataFrame with ``model``, ``dataset``, ``n`` (episodes),
    ``n_patients``, ``estimate`` (mean ``metric``), ``ci_low`` and ``ci_high``. A
    group with fewer than two distinct patients gets a ``NaN`` CI rather than
    failing the whole table.
    """
    import pandas as pd

    _check_bootstrap_args(n_boot, confidence_level)
    rows: list[dict[str, Any]] = []
    for (model, dataset), sub in episodes.groupby(["model", "dataset"], sort=True):
        values = sub[metric].to_numpy(dtype=float)
        clusters = sub["patient_id"].to_numpy()
        finite = np.isfinite(values)
        values, clusters = values[finite], clusters[finite]
        n_patients = len({str(c) for c in clusters.tolist()})
        row: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "n": int(values.size),
            "n_patients": int(n_patients),
            "estimate": float(np.mean(values)) if values.size else float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
        if values.size and n_patients >= 2:
            res = cluster_bootstrap(
                values,
                clusters,
                n_boot=n_boot,
                confidence_level=confidence_level,
                random_state=random_state,
            )
            row["ci_low"], row["ci_high"] = res.ci_low, res.ci_high
        rows.append(row)
    return pd.DataFrame(rows, columns=pd.Index(_CI_COLUMNS))


def paired_model_comparisons(
    episodes: Any,
    *,
    reference: str,
    metric: str = "rmse",
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> Any:
    """Paired comparison of each model vs a ``reference`` model, per dataset.

    Within each dataset, a model's episodes are aligned with the reference's on
    ``(patient_id, anchor)`` (so the same episodes are compared), then compared
    with a paired clustered bootstrap. ``delta`` is ``statistic(model) -
    statistic(reference)``, so for an error metric a **negative** delta means the
    model beats the reference.

    Returns a DataFrame with ``dataset``, ``model``, ``reference``, ``n_paired``,
    ``n_patients``, ``delta``, ``ci_low``, ``ci_high``, ``p_value`` and
    ``significant`` (CI excludes zero). Pairs with no aligned episodes or fewer
    than two patients are skipped with a warning.
    """
    import pandas as pd

    _check_bootstrap_args(n_boot, confidence_level)
    models = {str(m) for m in episodes["model"].unique()}
    if reference not in models:
        raise ValueError(
            f"reference model {reference!r} not present; have {sorted(models)}"
        )

    rows: list[dict[str, Any]] = []
    for dataset, dsub in episodes.groupby("dataset", sort=True):
        ref = dsub[dsub["model"] == reference][["patient_id", "anchor", metric]]
        if ref.empty:
            continue
        for model, msub in dsub.groupby("model", sort=True):
            if model == reference:
                continue
            merged = msub[["patient_id", "anchor", metric]].merge(
                ref, on=["patient_id", "anchor"], suffixes=("_model", "_ref")
            )
            a = merged[f"{metric}_model"].to_numpy(dtype=float)
            b = merged[f"{metric}_ref"].to_numpy(dtype=float)
            clusters = merged["patient_id"].to_numpy()
            finite = np.isfinite(a) & np.isfinite(b)
            a, b, clusters = a[finite], b[finite], clusters[finite]
            n_patients = len({str(c) for c in clusters.tolist()})
            if a.size == 0 or n_patients < 2:
                log.warning(
                    "skipping %s vs %s on %s: %d aligned episodes, %d patients",
                    model,
                    reference,
                    dataset,
                    a.size,
                    n_patients,
                )
                continue
            cmp = paired_cluster_bootstrap(
                a,
                b,
                clusters,
                n_boot=n_boot,
                confidence_level=confidence_level,
                random_state=random_state,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "reference": reference,
                    "n_paired": int(a.size),
                    "n_patients": int(n_patients),
                    "delta": cmp.delta,
                    "ci_low": cmp.ci_low,
                    "ci_high": cmp.ci_high,
                    "p_value": cmp.p_value,
                    "significant": not (cmp.ci_low <= 0.0 <= cmp.ci_high),
                }
            )
    return pd.DataFrame(rows, columns=pd.Index(_PAIRED_COLUMNS))


def cross_dataset_critical_difference(
    episodes: Any,
    *,
    metric: str = "rmse",
    higher_is_better: bool = False,
    alpha: float = 0.05,
) -> CriticalDifferenceResult:
    """Friedman + Nemenyi critical-difference across datasets.

    Builds the datasets-by-models score table from the per-(model, dataset) mean
    ``metric`` (the same per-episode source as the CIs/paired tests, so the
    ranking stays consistent with them) and runs
    :func:`src.evaluation.stats.critical_difference`.

    Raises:
        ValueError: If the model×dataset grid is incomplete (a model did not run
            on every dataset) — critical difference needs a complete table.
    """
    import pandas as pd

    means = (
        episodes.groupby(["dataset", "model"], sort=True)[metric].mean().reset_index()
    )
    wide = means.pivot(index="dataset", columns="model", values=metric)
    if bool(wide.isna().to_numpy().any()):
        missing = [
            (d, m) for d in wide.index for m in wide.columns if pd.isna(wide.loc[d, m])
        ]
        raise ValueError(
            "incomplete model×dataset grid for critical difference; "
            f"every model must run on every dataset. Missing: {missing}"
        )
    return critical_difference(wide, higher_is_better=higher_is_better, alpha=alpha)
