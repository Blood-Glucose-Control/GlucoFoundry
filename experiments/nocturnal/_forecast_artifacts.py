# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Shared reader for nocturnal ``forecasts.npz`` artifacts.

Validates one run's forecast arrays and summary labels, and aligns optional
``episodes.parquet`` and ``demographics.parquet`` metadata to the forecasts by
``episode_id``. Analyses decide how to treat non-finite values themselves.
"""

from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.nocturnal._old_runs import (
    refuse_old_episodes,
    refuse_old_forecasts,
    refuse_old_run,
)
from experiments.nocturnal.covariates import run_model_label

log = logging.getLogger(__name__)

SUMMARY_FILENAME = "results_summary.json"
FORECASTS_FILENAME = "forecasts.npz"
EPISODES_FILENAME = "episodes.parquet"
DEMOGRAPHICS_FILENAME = "demographics.parquet"


class ForecastArtifactError(Exception):
    """A run's forecast artifacts cannot be used.

    Attributes:
        reason: Short machine-readable code, e.g. ``"missing_artifacts"``.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ForecastRun:
    """Validated forecast arrays for one run directory.

    ``quantiles`` is ``None`` for deterministic runs or when quantiles were not
    requested.
    """

    run_dir: Path
    run_id: str
    model: str
    dataset: str
    summary: dict[str, Any]
    predictions: np.ndarray
    actuals: np.ndarray
    episode_ids: list[str]
    patient_ids: list[str]
    quantiles: np.ndarray | None
    quantile_levels: list[float]


def read_forecast_run(
    run_dir: str | Path, *, load_quantiles: bool = True
) -> ForecastRun:
    """Read and validate one run's summary labels and forecast arrays.

    Raises:
        ForecastArtifactError: When a file is missing or unreadable, the summary
            lacks ``model`` or ``dataset``, or the arrays have incompatible
            shapes or non-numeric dtypes. Callers leave such a run out.
        OldRunError: When the run directory is in an old format, or its
            ``forecasts.npz`` has no ``episode_ids``. Callers do not catch it,
            so it stops the analysis.
    """
    run_dir = Path(run_dir)
    refuse_old_run(run_dir)
    summary_path = run_dir / SUMMARY_FILENAME
    forecasts_path = run_dir / FORECASTS_FILENAME
    if not summary_path.is_file() or not forecasts_path.is_file():
        raise ForecastArtifactError(
            "missing_artifacts",
            f"missing {SUMMARY_FILENAME} or {FORECASTS_FILENAME}",
        )
    quantiles = levels = None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        with np.load(forecasts_path, allow_pickle=False) as archive:
            names = set(archive.files)
            predictions = archive["predictions"] if "predictions" in names else None
            actuals = archive["actuals"] if "actuals" in names else None
            episode_ids = archive["episode_ids"] if "episode_ids" in names else None
            if load_quantiles:
                if "quantile_forecasts" in names:
                    quantiles = archive["quantile_forecasts"]
                if "quantile_levels" in names:
                    levels = archive["quantile_levels"]
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ForecastArtifactError(
            "unreadable", f"could not read forecast artifacts ({exc})"
        ) from exc

    if not isinstance(summary, dict):
        raise ForecastArtifactError(
            "invalid_summary", f"{summary_path.name} is not a JSON object"
        )
    if summary.get("model") is None or summary.get("dataset") is None:
        raise ForecastArtifactError("missing_labels", "summary lacks model or dataset")
    model, dataset = run_model_label(summary), summary["dataset"]
    refuse_old_forecasts(run_dir, names)
    if predictions is None or actuals is None or episode_ids is None:
        raise ForecastArtifactError(
            "invalid_forecasts", "forecasts lack predictions or actuals"
        )
    if (
        predictions.ndim != 2
        or actuals.shape != predictions.shape
        or episode_ids.ndim != 1
        or episode_ids.size != predictions.shape[0]
    ):
        raise ForecastArtifactError(
            "invalid_forecasts", "forecast arrays have incompatible shapes"
        )
    predictions = _numeric(predictions, "predictions")
    actuals = _numeric(actuals, "actuals")

    quantile_array: np.ndarray | None = None
    levels_list: list[float] = []
    if quantiles is not None and quantiles.size > 0:
        if (
            quantiles.ndim != 3
            or quantiles.shape[0] != predictions.shape[0]
            or quantiles.shape[2] != predictions.shape[1]
            or levels is None
            or levels.ndim != 1
            or levels.size != quantiles.shape[1]
        ):
            raise ForecastArtifactError(
                "invalid_forecasts",
                "quantile forecast arrays have incompatible shapes",
            )
        quantile_array = _numeric(quantiles, "quantile_forecasts")
        levels_list = [float(level) for level in _numeric(levels, "quantile_levels")]

    ids = [str(value) for value in episode_ids.tolist()]
    return ForecastRun(
        run_dir=run_dir,
        # The resolved path keeps runs with the same basename distinct.
        run_id=str(run_dir.resolve()),
        model=str(model),
        dataset=str(dataset),
        summary=summary,
        predictions=predictions,
        actuals=actuals,
        episode_ids=ids,
        patient_ids=[episode_id.split("::", 1)[0] for episode_id in ids],
        quantiles=quantile_array,
        quantile_levels=levels_list,
    )


def _numeric(array: np.ndarray, name: str) -> np.ndarray:
    """Float64 view of a numeric array; non-finite values are kept for masking."""
    if array.dtype.kind not in "biuf":
        raise ForecastArtifactError(
            "invalid_forecasts", f"{name} has non-numeric dtype {array.dtype}"
        )
    return array.astype(np.float64, copy=False)


def _records(frame: Any) -> list[dict[str, Any]]:
    columns = [str(column) for column in frame.columns]
    return [
        dict(zip(columns, values))
        for values in frame.itertuples(index=False, name=None)
    ]


def episode_metadata(
    run_dir: Path,
    episode_ids: Sequence[str],
    patient_ids: Sequence[str],
    *,
    extra_columns: Sequence[str] = (),
    required_columns: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Join optional episode demographics, aligned to forecasts by ``episode_id``.

    Row order and patient order alone cannot prove which stored row belongs to
    which forecast, so the table is aligned on ``episode_id``. A run whose ids
    are duplicated or do not match the forecasts, or whose table is missing or
    unreadable, keeps its forecast outcomes but gets no anchors or
    demographics. ``extra_columns`` present in ``episodes.parquet`` are carried
    alongside the anchor; absent ones are omitted (``wql`` on a deterministic
    run).

    Args:
        run_dir: The run directory.
        episode_ids: Episode ids of the forecasts, in forecast order.
        patient_ids: Patient id of each forecast, in the same order.
        extra_columns: Columns of ``episodes.parquet`` to carry.
        required_columns: Columns the caller needs that the current evaluation
            always writes, besides ``episode_id``.

    Raises:
        OldRunError: When ``episodes.parquet`` has no ``episode_id`` column or
            lacks one of *required_columns*. Callers do not catch it, so it
            stops the analysis.
    """
    import pandas as pd

    empty: list[dict[str, Any]] = [{} for _ in episode_ids]
    episodes_path = run_dir / EPISODES_FILENAME
    if not episodes_path.is_file():
        log.warning(
            "cannot attach demographics for %s: missing %s", run_dir, episodes_path.name
        )
        return empty
    try:
        stored_episodes = pd.read_parquet(episodes_path)
    except (OSError, TypeError, ValueError) as exc:
        log.warning(
            "cannot attach demographics for %s: could not read %s (%s)",
            run_dir,
            episodes_path.name,
            exc,
        )
        return empty
    refuse_old_episodes(
        run_dir, stored_episodes.columns, required=("episode_id", *required_columns)
    )
    required = {"episode_id", "patient_id", "anchor"}
    if not required.issubset(stored_episodes.columns):
        log.warning(
            "cannot attach demographics for %s: %s lacks columns %s",
            run_dir,
            episodes_path.name,
            sorted(required - set(stored_episodes.columns)),
        )
        return empty
    stored_ids = stored_episodes["episode_id"].astype(str)
    if stored_ids.duplicated().any():
        log.warning(
            "cannot attach demographics for %s: %s has duplicate episode ids",
            run_dir,
            episodes_path.name,
        )
        return empty
    if set(stored_ids) != set(episode_ids):
        log.warning(
            "cannot attach demographics for %s: %s episode ids do not match forecasts",
            run_dir,
            episodes_path.name,
        )
        return empty
    aligned = stored_episodes.assign(episode_id=stored_ids).set_index("episode_id")
    aligned = aligned.loc[list(episode_ids)].reset_index()
    if aligned["patient_id"].astype(str).tolist() != list(patient_ids):
        log.warning(
            "cannot attach demographics for %s: episode patient ids do not align with forecasts",
            run_dir,
        )
        return empty

    extras = [
        column
        for column in dict.fromkeys(extra_columns)
        if column in aligned.columns and column not in ("patient_id", "anchor")
    ]
    frame = aligned[["patient_id", "anchor", *extras]].copy()
    frame["patient_id"] = frame["patient_id"].astype(str)
    sidecar_path = run_dir / DEMOGRAPHICS_FILENAME
    if not sidecar_path.is_file():
        return _records(frame)
    try:
        demographics = pd.read_parquet(sidecar_path)
        keys = ["patient_id", "anchor"]
        missing = set(keys).difference(demographics.columns)
        if missing:
            raise ValueError(f"missing join columns {sorted(missing)}")
        if demographics[keys].isna().to_numpy().any():
            raise ValueError("demographic join keys must not be null")
        if demographics.duplicated(keys).any():
            raise ValueError("demographic join keys must be unique")
        demographics["patient_id"] = demographics["patient_id"].astype(str)
        frame = frame.merge(
            demographics,
            on=keys,
            how="left",
            validate="one_to_one",
            suffixes=(None, None),
        )
    except (OSError, TypeError, ValueError) as exc:
        log.warning(
            "cannot attach demographics for %s: could not join %s (%s)",
            run_dir,
            sidecar_path.name,
            exc,
        )
        return _records(frame)
    return _records(frame)
