# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Episode-level risk aggregation sensitivity for the nocturnal recipe.

The nocturnal recipe scores each episode's hypo risk by collapsing the per-step
``P(BG_t < threshold)`` across the overnight horizon into one number. The default
is ``max`` (the single most alarming step), which can be sensitive to isolated,
noisy spikes. This module quantifies how much that choice matters: it recomputes
episode-level risk under several aggregations (``max``/``mean``/``noisy_or``/
``topk_mean``), scores each against the episode-level hypo indicator
(``any(BG_t < threshold)``) with **Brier** (calibration) and **AUROC**
(discrimination), and reports whether model **rankings** are stable across the
aggregation choice.

Policy layer over :mod:`src.evaluation.metrics.risk` and
:mod:`src.evaluation.stats`. Functions return tidy DataFrames; persistence is the
caller's job.
"""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.nocturnal._old_runs import refuse_old_forecasts, refuse_old_run
from experiments.nocturnal.covariates import run_model_label
from src.evaluation.metrics import (
    AGGREGATIONS,
    aggregate_step_risk,
    hypo_probabilities,
)
from src.evaluation.stats import cluster_bootstrap, spearman_rank_corr

log = logging.getLogger(__name__)

_SUMMARY_FILENAME = "results_summary.json"
_FORECASTS_FILENAME = "forecasts.npz"

#: Current nocturnal default; used as the ranking baseline for sensitivity.
_BASELINE_AGGREGATION = "max"

_RISK_COLUMNS = (
    "model",
    "dataset",
    "patient_id",
    "episode_id",
    "aggregation",
    "risk",
    "indicator",
)
_METRIC_COLUMNS = (
    "aggregation",
    "model",
    "dataset",
    "n",
    "n_patients",
    "brier",
    "brier_ci_low",
    "brier_ci_high",
    "auroc",
)
_RANK_STABILITY_COLUMNS = ("dataset", "aggregation", "n_models", "spearman")
_STABILITY_SUMMARY_COLUMNS = (
    "dataset",
    "n_aggregations",
    "min_spearman",
    "worst_aggregation",
    "stable",
)


def _require_columns(
    frame: Any, columns: Sequence[str], *, name: str = "episodes"
) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _auroc(risk: np.ndarray, indicator: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney), tie-aware. ``nan`` if only one class."""
    from scipy import stats

    risk = np.asarray(risk, dtype=np.float64)
    y = np.asarray(indicator, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")  # AUROC undefined without both classes
    ranks = stats.rankdata(risk)
    rank_pos = float(np.sum(ranks[y == 1]))
    return (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_episode_risk(
    run_dirs: Sequence[str | Path],
    *,
    threshold: float = 3.9,
    k: int = 3,
    aggregations: Sequence[str] = AGGREGATIONS,
) -> Any:
    """Load a tidy per-episode risk table across probabilistic runs.

    Each run directory must hold ``results_summary.json`` (``model``/``dataset``)
    and ``forecasts.npz`` with ``quantile_forecasts`` (n_episodes, n_quantiles,
    horizon), ``actuals`` (n_episodes, horizon), ``episode_ids`` and
    ``quantile_levels``. For each episode the per-step hypo probability is
    aggregated under every method in ``aggregations``; the episode-level hypo
    indicator is ``any(BG_t < threshold)``. Non-probabilistic runs (empty
    ``quantile_forecasts``) and runs missing files/labels are skipped with a
    warning. A run in an old format, or whose ``forecasts.npz`` has no
    ``episode_ids``, is not skipped: it stops the load.

    Returns:
        A pandas DataFrame with ``model``, ``dataset``, ``patient_id``,
        ``episode_id``, ``aggregation``, ``risk`` and ``indicator`` (0/1).

    Raises:
        OldRunError: When a run directory is in an old format.
    """
    import pandas as pd

    frames: list[Any] = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        refuse_old_run(run_dir)
        summary_path = run_dir / _SUMMARY_FILENAME
        forecasts_path = run_dir / _FORECASTS_FILENAME
        if not summary_path.is_file() or not forecasts_path.is_file():
            log.warning(
                "skipping %s: missing %s or %s",
                run_dir,
                _SUMMARY_FILENAME,
                _FORECASTS_FILENAME,
            )
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            with np.load(forecasts_path, allow_pickle=False) as npz:
                # Materialize while the archive is open, then let it close so we
                # don't leak a file handle per run across a large sweep.
                names = set(npz.files)
                qf = (
                    npz["quantile_forecasts"] if "quantile_forecasts" in names else None
                )
                actuals = npz["actuals"] if "actuals" in names else None
                episode_ids = npz["episode_ids"] if "episode_ids" in names else None
                levels = npz["quantile_levels"] if "quantile_levels" in names else None
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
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
        refuse_old_forecasts(run_dir, names)
        if (
            qf is None
            or qf.size == 0
            or levels is None
            or levels.size == 0
            or actuals is None
            or episode_ids is None
        ):
            log.warning(
                "skipping %s: no probabilistic quantile forecasts (run was "
                "non-probabilistic or missing arrays)",
                run_dir,
            )
            continue

        levels_list = [float(x) for x in levels.tolist()]
        rows: list[dict[str, Any]] = []
        for e in range(qf.shape[0]):
            act = np.asarray(actuals[e], dtype=np.float64)
            indicator = int(bool(np.any(act < threshold)))
            p_step = hypo_probabilities(qf[e], levels_list, threshold)
            ep_id = str(episode_ids[e])
            patient_id = ep_id.split("::", 1)[0]
            for agg in aggregations:
                rows.append(
                    {
                        "model": str(model),
                        "dataset": str(dataset),
                        "patient_id": patient_id,
                        "episode_id": ep_id,
                        "aggregation": agg,
                        "risk": aggregate_step_risk(p_step, agg, k=k),
                        "indicator": indicator,
                    }
                )
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        return pd.DataFrame(columns=pd.Index(list(_RISK_COLUMNS)))
    return pd.concat(frames, ignore_index=True)


def episode_risk_metrics(
    risk_table: Any,
    *,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> Any:
    """Per-(aggregation, model, dataset) Brier (+ clustered CI) and AUROC.

    Brier is the mean squared error of the episode risk vs the hypo indicator, with
    a patient-clustered bootstrap CI (cluster = ``patient_id``). AUROC is the
    rank-based discrimination of the risk vs the indicator, reported as a point
    estimate (it is a rank statistic and does not decompose into per-episode terms,
    so no clustered CI is given here). Groups with fewer than two patients get a
    ``NaN`` Brier CI; groups with a single outcome class get a ``NaN`` AUROC.

    Returns a DataFrame with ``aggregation``, ``model``, ``dataset``, ``n``,
    ``n_patients``, ``brier``, ``brier_ci_low``, ``brier_ci_high`` and ``auroc``.
    """
    import pandas as pd

    _require_columns(
        risk_table,
        ("aggregation", "model", "dataset", "patient_id", "risk", "indicator"),
    )
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

    rows: list[dict[str, Any]] = []
    group_cols = ["aggregation", "model", "dataset"]
    for (agg, model, dataset), sub in risk_table.groupby(group_cols, sort=True):
        risk = sub["risk"].to_numpy(dtype=float)
        indicator = sub["indicator"].to_numpy(dtype=float)
        clusters = sub["patient_id"].to_numpy()
        finite = np.isfinite(risk) & np.isfinite(indicator)
        risk, indicator, clusters = risk[finite], indicator[finite], clusters[finite]
        n_patients = len({str(c) for c in clusters.tolist()})
        sq_err = (risk - indicator) ** 2
        row: dict[str, Any] = {
            "aggregation": agg,
            "model": model,
            "dataset": dataset,
            "n": int(risk.size),
            "n_patients": int(n_patients),
            "brier": float(np.mean(sq_err)) if risk.size else float("nan"),
            "brier_ci_low": float("nan"),
            "brier_ci_high": float("nan"),
            "auroc": _auroc(risk, indicator) if risk.size else float("nan"),
        }
        if risk.size and n_patients >= 2:
            res = cluster_bootstrap(
                sq_err,
                clusters,
                n_boot=n_boot,
                confidence_level=confidence_level,
                random_state=random_state,
            )
            row["brier_ci_low"], row["brier_ci_high"] = res.ci_low, res.ci_high
        rows.append(row)
    return pd.DataFrame(rows, columns=pd.Index(list(_METRIC_COLUMNS)))


def ranking_stability(
    metrics: Any,
    *,
    metric: str = "brier",
    baseline: str = _BASELINE_AGGREGATION,
) -> Any:
    """Spearman of each aggregation's model ranking vs the baseline aggregation.

    For each dataset, models are scored by ``metric`` (``brier`` or ``auroc``)
    under each aggregation; the Spearman correlation of an aggregation's scores
    against the baseline aggregation's scores (over the models present in both)
    measures whether the **ranking** is stable to the aggregation choice. ``1.0``
    means identical ordering; low or negative values flag an aggregation that
    reorders the models. The baseline vs itself is ``1.0`` when at least two models
    have distinct scores; fewer than two shared models (or all-tied scores) is
    undefined and reported as ``NaN``.

    Returns a DataFrame with ``dataset``, ``aggregation``, ``n_models`` and
    ``spearman``.
    """
    import pandas as pd

    _require_columns(
        metrics, ("dataset", "aggregation", "model", metric), name="metrics"
    )
    rows: list[dict[str, Any]] = []
    for dataset, dsub in metrics.groupby("dataset", sort=True):
        base = dsub[dsub["aggregation"] == baseline]
        if base.empty:
            log.warning(
                "dataset %r has no baseline aggregation %r; skipping",
                dataset,
                baseline,
            )
            continue
        base_scores = base.set_index("model")[metric]
        for agg, asub in dsub.groupby("aggregation", sort=True):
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
                    "aggregation": agg,
                    "n_models": len(shared),
                    "spearman": spearman,
                }
            )
    return pd.DataFrame(rows, columns=pd.Index(list(_RANK_STABILITY_COLUMNS)))


def aggregation_sensitivity_summary(
    rank_stability: Any,
    *,
    baseline: str = _BASELINE_AGGREGATION,
    threshold: float = 0.9,
) -> Any:
    """Roll up :func:`ranking_stability` into a one-line-per-dataset verdict.

    For each dataset, reports the **worst (minimum) Spearman** across the
    non-baseline aggregations (vs the baseline), the aggregation that achieves it,
    and ``stable`` = ``min_spearman >= threshold``. A high ``min_spearman`` means
    the model ranking is insensitive to the aggregation choice (so ``max`` is as
    good as any); a low value flags an aggregation that reorders the models, and
    the recommendation is then to prefer a spike-robust aggregation (``mean`` /
    ``topk_mean``) over ``max``. Undefined (``NaN``) correlations are ignored; a
    dataset with no comparable aggregation reports ``n_aggregations=0`` and
    ``stable=False``.

    Returns a DataFrame with ``dataset``, ``n_aggregations``, ``min_spearman``,
    ``worst_aggregation`` and ``stable``.
    """
    import pandas as pd

    _require_columns(
        rank_stability,
        ("dataset", "aggregation", "spearman"),
        name="rank_stability",
    )
    rows: list[dict[str, Any]] = []
    for dataset, dsub in rank_stability.groupby("dataset", sort=True):
        others = dsub[(dsub["aggregation"] != baseline) & dsub["spearman"].notna()]
        if others.empty:
            rows.append(
                {
                    "dataset": dataset,
                    "n_aggregations": 0,
                    "min_spearman": float("nan"),
                    "worst_aggregation": None,
                    "stable": False,
                }
            )
            continue
        worst = others.loc[others["spearman"].idxmin()]
        min_spearman = float(worst["spearman"])
        rows.append(
            {
                "dataset": dataset,
                "n_aggregations": int(len(others)),
                "min_spearman": min_spearman,
                "worst_aggregation": str(worst["aggregation"]),
                "stable": bool(min_spearman >= threshold),
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(list(_STABILITY_SUMMARY_COLUMNS)))
