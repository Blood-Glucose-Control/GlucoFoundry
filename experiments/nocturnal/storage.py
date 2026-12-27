# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Three-tier storage for nocturnal evaluation results.

Splits the monolithic nocturnal_results.json into three purpose-built tiers:

  Tier 1 — ``results_summary.json``: Overall scalar metrics + run metadata
      (including ``input_set``, ``requested_covariates``,
      ``effective_covariates`` and per-covariate ``covariate_coverage``).
      Used by the summarizer for leaderboard CSV and quick comparisons.

  Tier 2 — ``episodes.parquet``: One row per episode with scalar metrics only
      (no arrays), including ``episode_id`` matching ``forecasts.npz`` and the
      glucose state at forecast start (``context_last_bg`` in the stored glucose
      unit, ``context_roc`` as its 30-minute least-squares slope per minute;
      ``NaN`` when unavailable), ``covariates_present``: the requested
      covariates with data in the episode's model context, comma-separated
      (an empty string when there are none), and ``quiet_night``: the sleep
      evidence for the night (null when the data has no insulin to classify
      it). A run that scored no episode writes a table with no columns.
      Supports per-patient breakdowns, box plots, distributional analysis.
      ~1 MB per 5000 episodes.

  Tier 3 — ``forecasts.npz``: Compressed point forecasts, actuals and
      ``episode_ids``, written for every run that scored an episode, plus the
      raw quantile forecast arrays (empty for a deterministic run). Enables
      post-hoc PIT histograms, reliability diagrams, and re-calibration without
      re-running the model. ~6 MB per run.

  Sidecar — ``demographics.parquet``: One row per episode (keyed by
      ``patient_id`` + ``anchor``, joinable 1:1 with ``episodes.parquet``) with
      the patient's demographic snapshot: static fields plus time-varying fields
      resolved as of the episode anchor. Written by
      :func:`write_episode_demographics` only when the dataset provides
      demographics.

Usage::

    from experiments.nocturnal.storage import write_nocturnal_results

    results = evaluate_nocturnal_forecasting(model, data, ..., probabilistic=True)
    metadata = {"model": "chronos2", "dataset": "brown_2019", ...}
    written = write_nocturnal_results(results, output_path, metadata)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data.demographic_resolution import resolve_episode_demographics
from src.evaluation.metrics.shape import DILATE_COLUMNS

logger = logging.getLogger(__name__)

# Columns to strip from per-episode dicts before writing Tier 2.
# These are large arrays that belong in Tier 3 (or are reconstructable).
_ARRAY_COLUMNS = {"pred", "target_bg", "context_bg"}


def write_nocturnal_results(
    results: Dict[str, Any],
    output_path: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Path]:
    """Write evaluation results as 3-tier files.

    Without a single valid episode, only Tier 1, whose ``total_episodes`` is 0.

    Args:
        results: Return dict from ``evaluate_nocturnal_forecasting()``.
        output_path: Run directory (must already exist).
        metadata: Run-level fields (model, dataset, config, timestamp, etc.)
            merged into Tier 1.

    Returns:
        Dict mapping tier name to the Path written.
    """
    output_path = Path(output_path)
    written: Dict[str, Path] = {}

    written["tier1"] = _write_tier1(results, metadata, output_path)
    if not results["total_episodes"]:
        logger.warning("No valid episode, so there are no scores or forecasts to write")
        return written
    written["tier2"] = _write_tier2(results, output_path)
    written["tier3"] = _write_tier3(results, output_path)

    return written


def write_episode_demographics(
    per_episode: List[Dict[str, Any]],
    static: pd.DataFrame,
    intervals: pd.DataFrame,
    output_path: Path,
) -> Path | None:
    """Write ``demographics.parquet`` - per-episode demographic snapshot.

    Args:
        per_episode: ``results["per_episode"]`` (needs ``patient_id``/``anchor``).
        static: Static per-patient demographics (``patient_id``-indexed).
        intervals: Time-varying attribute interval table.
        output_path: Run directory (must already exist).

    Returns:
        The written path, or ``None`` when there are no episodes or the dataset
        provides no demographic fields (no file is written).
    """
    if not per_episode or (static.empty and intervals.empty):
        return None
    episodes = pd.DataFrame(
        {
            "patient_id": [str(ep["patient_id"]) for ep in per_episode],
            "anchor": [ep["anchor"] for ep in per_episode],
        }
    )
    snapshot = resolve_episode_demographics(static, intervals, episodes)
    if len(snapshot.columns) <= len(episodes.columns):
        return None

    path = output_path / "demographics.parquet"
    snapshot.to_parquet(path, index=False, engine="pyarrow")
    logger.info(
        "Demographics: %s  (%d rows, fields: %s)",
        path,
        len(snapshot),
        ", ".join(c for c in snapshot.columns if c not in episodes.columns),
    )
    return path


def _write_tier1(
    results: Dict[str, Any],
    metadata: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Write ``results_summary.json`` - overall scalars + metadata.

    Includes per_patient aggregates (small) but excludes per_episode arrays.
    """
    summary: Dict[str, Any] = {**metadata}

    # Overall scalar metrics
    for key in (
        "overall_rmse",
        "mean_discontinuity",
        "total_episodes",
        "overall_wql",
        "overall_brier",
        "overall_mace",
        "overall_coverage_50",
        "overall_coverage_80",
        "overall_coverage_90",
        "overall_coverage_95",
        "overall_sharpness_50",
        "overall_sharpness_80",
        "overall_sharpness_90",
        "overall_sharpness_95",
        "quantile_levels",
        "covariate_coverage",
    ) + tuple(f"overall_{col}" for col in DILATE_COLUMNS):
        if key in results:
            summary[key] = results[key]

    # Per-patient aggregates are small — include for quick analysis
    if "per_patient" in results:
        summary["per_patient"] = results["per_patient"]

    path = output_path / "results_summary.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Tier 1 (summary): %s", path)
    return path


def _write_tier2(
    results: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Write ``episodes.parquet`` - per-episode scalar metrics, no arrays."""
    per_episode: List[Dict[str, Any]] = results.get("per_episode", [])
    # Strip array columns
    rows = [
        {k: v for k, v in ep.items() if k not in _ARRAY_COLUMNS} for ep in per_episode
    ]
    df = pd.DataFrame(rows)

    path = output_path / "episodes.parquet"
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Tier 2 (episodes): %s  (%d rows)", path, len(df))
    return path


def _write_tier3(
    results: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Write ``forecasts.npz`` - compressed raw forecast arrays.

    Always written. Contents:
        predictions:            (n_episodes, forecast_length) — point forecasts
                                (median quantile when probabilistic)
        actuals:                (n_episodes, forecast_length)
        episode_ids:            (n_episodes,) fixed-width unicode
        quantile_forecasts:     (n_episodes, n_quantiles, forecast_length)
                                Empty array when run was non-probabilistic.
        quantile_levels:        (n_quantiles,) float
                                Empty array when run was non-probabilistic.
        coverage_by_step_{50,80,90,95}: (forecast_length,) — empirical coverage at
                                each horizon step across all episodes, at the
                                50/80/90/95% nominal levels. Only present for
                                levels the model's quantile range supports.
        sharpness_by_step_{50,80,90,95}: (forecast_length,) — mean interval width at
                                each horizon step across all episodes. Only
                                present for supported levels.
    """
    predictions = results["_predictions"]  # (n_eps, fh)
    actuals = results["_actuals_array"]  # (n_eps, fh)
    # dtype=str → fixed-width unicode, avoids pickling (allow_pickle=False-safe)
    episode_ids = np.array(results["_episode_ids"], dtype=str)
    q_forecasts = results.get("_q_forecasts", np.empty((0, 0, 0), dtype=np.float64))
    quantile_levels = np.array(results.get("quantile_levels", []), dtype=np.float64)

    # Build the base arrays dict, then conditionally add by-step arrays
    # only for coverage levels that were actually computed.
    arrays = dict(
        predictions=predictions,
        actuals=actuals,
        episode_ids=episode_ids,
        quantile_forecasts=q_forecasts,
        quantile_levels=quantile_levels,
    )
    for lvl in (50, 80, 90, 95):
        for metric in ("coverage", "sharpness"):
            key = f"_{metric}_by_step_{lvl}"
            if key in results:
                arrays[f"{metric}_by_step_{lvl}"] = results[key]

    path = output_path / "forecasts.npz"
    np.savez_compressed(path, **arrays)
    size_mb = path.stat().st_size / (1024 * 1024)
    logger.info("Tier 3 (forecasts): %s  (%.1f MB)", path, size_mb)
    return path
