# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Summarizer for nocturnal hypoglycemia forecasting experiments.

Scans all run directories under ``results/nocturnal_forecasting/`` and
builds a tidy CSV with one row per run.  Extends
:class:`~src.experiments.base.experiment.ExperimentSummarizer` with logic to
parse ``results_summary.json`` files as produced by
``experiments/nocturnal/run_evaluation.py``.

Note: nocturnal evaluation only computes RMSE at the overall level; MAE, MAPE,
and MSE are ``NaN`` in the summary (they are available per-patient only).

Module: experiments.nocturnal.summarize
Author: Blood-Glucose-Control
Created: 2026-02-22
"""

from __future__ import annotations

# Standard library imports
import json
import logging
import math
from pathlib import Path
from typing import Any

# Local imports
from src.experiments.base.experiment import ExperimentSummarizer
from src.experiments.registry import get_experiment_paths

log = logging.getLogger(__name__)

_RESULTS_FILENAME = "results_summary.json"
#: The single-file results that runs wrote before the 3-tier storage. Not read.
_SINGLE_FILE_RESULTS_FILENAME = "nocturnal_results.json"
_CONFIG_FILENAME = "experiment_config.json"  # singular — nocturnal convention
_CONFIG_FILENAME_ALT = "experiment_configs.json"
_EXPERIMENT_TYPE = "nocturnal_forecasting"

# Models that have multiple named variants — their model column is enriched
# with a variant suffix read from training_metadata.json in the checkpoint dir.
_MULTI_VARIANT_MODELS = frozenset(
    {"statistical", "naive_baseline", "deepar", "patchtst", "tft"}
)


class NocturnalSummarizer(ExperimentSummarizer):
    """Summarise runs under ``results/nocturnal_forecasting/``.

    Each completed run is expected to contain a ``results_summary.json``
    file with the structure written by
    ``experiments/nocturnal/run_evaluation.py``::

        {
          "evaluation_type": "nocturnal_hypoglycemia",
          "model": "ttm",
          "mode": "zero-shot",
          "dataset": "brown_2019",
          "timestamp": "2026-02-21T22:43:03.959874",
          "config": {"context_length": 512, "forecast_length": 72},
          "cov_bucket": "zero_shot",
          "input_set": "glucose",
          "overall_rmse": 3.53,
          "total_episodes": 1830,
          "per_patient": [{"patient_id": "bro_75", "episodes": 6, ...}, ...]
        }

    A run from before this format is refused with an error that names it: one
    that holds only the single-file ``nocturnal_results.json``, or whose summary
    has no ``cov_bucket`` or ``input_set``.

    Parameters
    ----------
    experiments_root:
        Directory holding this experiment's run artifacts. Defaults to the
        nocturnal experiment's ``results/`` directory (resolved via
        :func:`~src.experiments.registry.get_experiment_paths`).
    """

    def __init__(self, experiments_root: str | Path | None = None) -> None:
        if experiments_root is None:
            experiments_root = get_experiment_paths("nocturnal").results
        super().__init__(experiments_root, _EXPERIMENT_TYPE)

    # ------------------------------------------------------------------
    # ExperimentSummarizer contract
    # ------------------------------------------------------------------

    def _parse_run_dir(
        self,
        ctx_fh: str,
        model: str,
        run_dir: Path,
    ) -> dict[str, Any] | None:
        """Extract a flat summary row from a single nocturnal run directory.

        Returns ``None`` when ``results_summary.json`` is absent, empty, or
        malformed.

        Raises:
            ValueError: For a run in a format that is no longer read (see the
                class docstring).
        """
        results_path = run_dir / _RESULTS_FILENAME
        if not results_path.exists():
            if (run_dir / _SINGLE_FILE_RESULTS_FILENAME).exists():
                raise ValueError(
                    f"{run_dir} holds {_SINGLE_FILE_RESULTS_FILENAME}, the "
                    "single-file results format, which is no longer read "
                    f"(expected {_RESULTS_FILENAME}). Re-run the evaluation, or "
                    "move the run out of the results directory."
                )
            log.debug("No results file in %s — skipping", run_dir)
            return None

        try:
            with results_path.open() as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Could not load %s: %s", results_path, exc)
            return None

        overall_rmse = data.get("overall_rmse")
        if overall_rmse is None:
            log.debug("Missing 'overall_rmse' in %s — skipping", results_path)
            return None
        if isinstance(overall_rmse, float) and math.isnan(overall_rmse):
            log.debug("'overall_rmse' is NaN in %s — skipping", results_path)
            return None

        total_episodes = data.get("total_episodes")
        if total_episodes is None:
            # Fall back to summing per_patient episodes
            per_patient = data.get("per_patient", [])
            total_episodes = int(sum(p.get("episodes", 0) for p in per_patient))
        if int(total_episodes) == 0:
            log.debug("'total_episodes' is 0 in %s — skipping", results_path)
            return None

        # Normalise mode string ("zero-shot" → "zeroshot")
        mode_raw: str = data.get("mode", "")
        mode = mode_raw.lower().replace("-", "")

        cfg = data.get("config", {})
        git_commit = _read_git_commit(run_dir)
        checkpoint = data.get("checkpoint") or _read_checkpoint(run_dir)

        cov_bucket = data.get("cov_bucket")
        if cov_bucket is None:
            raise _old_run_error(run_dir, "cov_bucket")
        input_set = data.get("input_set")
        if input_set is None:
            raise _old_run_error(run_dir, "input_set")

        model_str = data.get("model", model)
        if model_str in _MULTI_VARIANT_MODELS:
            variant = _read_model_variant(checkpoint)
            if variant:
                model_str = f"{model_str}/{variant}"
        # Covariate arms are separate models for ranking (#179): a run that
        # consumed covariates is labelled e.g. ``tft+iob_cob``.
        if input_set != "glucose":
            model_str = f"{model_str}+{input_set}"

        return {
            "run_id": run_dir.name,
            "run_path": str(run_dir),
            "checkpoint": checkpoint,
            "experiment_type": self.experiment_type,
            "ctx_fh": ctx_fh,
            "model": model_str,
            "dataset": data.get("dataset", ""),
            "mode": mode,
            "cov_bucket": cov_bucket,
            "input_set": input_set,
            "timestamp": data.get("timestamp", ""),
            "context_length": cfg.get("context_length"),
            "forecast_length": cfg.get("forecast_length"),
            "rmse": overall_rmse,
            # MAE / MAPE / MSE are not reported at the overall level for
            # nocturnal evaluation — set to NaN so the column schema stays
            # consistent across runs.
            "mae": float("nan"),
            "mape": float("nan"),
            "mse": float("nan"),
            # Probabilistic metrics (NaN for non-probabilistic runs)
            "wql": _as_float(data.get("overall_wql")),
            "brier_3_9": _as_float(data.get("overall_brier")),
            "mace": _as_float(data.get("overall_mace")),
            "coverage_50": _as_float(data.get("overall_coverage_50")),
            "coverage_80": _as_float(data.get("overall_coverage_80")),
            "coverage_90": _as_float(data.get("overall_coverage_90")),
            "coverage_95": _as_float(data.get("overall_coverage_95")),
            "sharpness_50": _as_float(data.get("overall_sharpness_50")),
            "sharpness_80": _as_float(data.get("overall_sharpness_80")),
            "sharpness_90": _as_float(data.get("overall_sharpness_90")),
            "sharpness_95": _as_float(data.get("overall_sharpness_95")),
            # DILATE shape-temporal decomposition (3 gamma levels)
            "dilate_g0001": _as_float(data.get("overall_dilate_g0001")),
            "shape_g0001": _as_float(data.get("overall_shape_g0001")),
            "temporal_g0001": _as_float(data.get("overall_temporal_g0001")),
            "dilate_g001": _as_float(data.get("overall_dilate_g001")),
            "shape_g001": _as_float(data.get("overall_shape_g001")),
            "temporal_g001": _as_float(data.get("overall_temporal_g001")),
            "dilate_g01": _as_float(data.get("overall_dilate_g01")),
            "shape_g01": _as_float(data.get("overall_shape_g01")),
            "temporal_g01": _as_float(data.get("overall_temporal_g01")),
            "total_episodes": int(total_episodes),
            "git_commit": git_commit,
            **_read_compute(run_dir),
        }


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------


def _old_run_error(run_dir: Path, field: str) -> ValueError:
    """Error for a run whose ``results_summary.json`` lacks a required *field*.

    Such a run was written before the evaluation recorded the field. It is
    refused: the field is not derived from the run's other files.
    """
    return ValueError(
        f"{run_dir}: results_summary.json has no {field!r}. The run was written "
        "by an older version of the nocturnal evaluation and is not read. "
        "Re-run the evaluation, or move the run out of the results directory."
    )


def _as_float(value: Any) -> float:
    """Coerce to float, returning NaN for missing or non-numeric values."""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


_COMPUTE_COLUMNS = (
    "n_parameters",
    "forward_flops_per_episode",
    "evaluate_seconds",
    "gpu_name",
)


def _read_compute(run_dir: Path) -> dict[str, Any]:
    """Compute columns from ``run_manifest.json`` (empty for older runs)."""
    from src.models.flops import FORWARD_FLOPS_KIND
    from src.workflows.runtime.compute import compute_summary

    row: dict[str, Any] = {column: None for column in _COMPUTE_COLUMNS}
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return row
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Could not read %s: %s", manifest_path, exc)
        return row
    if not isinstance(manifest, dict):
        return row
    summary = compute_summary(manifest.get("compute"))
    row["n_parameters"] = summary["n_parameters"]
    row["evaluate_seconds"] = summary["evaluate_seconds"]
    row["gpu_name"] = summary["gpu_name"]
    if summary["compute_proxy_kind"] == FORWARD_FLOPS_KIND:
        row["forward_flops_per_episode"] = summary["compute_proxy_value"]
    return row


def _read_git_commit(run_dir: Path) -> str | None:
    """Try to extract the git commit SHA from an experiment config file."""
    for fname in (_CONFIG_FILENAME, _CONFIG_FILENAME_ALT):
        config_path = run_dir / fname
        if config_path.exists():
            try:
                with config_path.open() as fh:
                    cfg = json.load(fh)
                return cfg.get("environment", {}).get("git_commit")
            except (json.JSONDecodeError, OSError):
                pass
    return None


def _read_checkpoint(run_dir: Path) -> str | None:
    """Try to extract checkpoint path from an experiment config file."""
    for fname in (_CONFIG_FILENAME, _CONFIG_FILENAME_ALT):
        config_path = run_dir / fname
        if config_path.exists():
            try:
                with config_path.open() as fh:
                    cfg = json.load(fh)
                checkpoint = cfg.get("cli_args", {}).get("checkpoint")
                return checkpoint if checkpoint else None
            except (json.JSONDecodeError, OSError):
                pass
    return None


def _read_model_variant(checkpoint: str | None) -> str | None:
    """Read a human-readable variant name from training_metadata.json.

    Looks for ``training_metadata.json`` in the checkpoint directory (or its
    parent when the checkpoint path points directly to a file such as
    ``model.pt``).  Returns a string of the form ``"ModelName"`` or
    ``"ModelName+COV1+COV2"`` when covariate columns are present.

    Returns ``None`` when the metadata file is absent or unreadable.
    """
    if not checkpoint:
        return None
    cp = Path(checkpoint)
    # The checkpoint may point to a file (e.g. model.pt) or a directory.
    candidates = [cp, cp.parent]
    for candidate in candidates:
        meta = candidate / "training_metadata.json"
        if meta.exists():
            try:
                with meta.open() as fh:
                    data = json.load(fh)
                cfg = data.get("config", {})
                model_name = cfg.get("model_name", "")
                if not model_name:
                    return None
                cov_cols = cfg.get("covariate_cols") or []
                if cov_cols:
                    suffix = "+".join(c.upper() for c in cov_cols)
                    return f"{model_name}+{suffix}"
                return model_name
            except (json.JSONDecodeError, OSError):
                return None
    return None
