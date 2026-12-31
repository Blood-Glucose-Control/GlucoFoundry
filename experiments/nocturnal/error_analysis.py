# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Forecast error analysis for nocturnal runs.

Breaks step-level forecast error down by glucose regime (observed glucose,
rate of change, lead time and, when ``episodes.parquet`` carries it, the
glucose state at forecast start). It flags regimes that are reliably worse than
a reference regime, checks whether a failure recurs across models, summarises
which patients each model works or fails for, and reports how well cohort,
device and sensor metadata support stratified comparisons.

Every estimate is step-weighted: the error over all forecast steps in a
regime, so episodes and patients with more steps there weigh more. Intervals
resample patients. Bands, references, support minima and patient criteria are
analysis policy; :class:`ErrorAnalysisReport` records the settings used so
they can be fixed before held-out errors are examined.

Observed-value axes condition on the outcome. They show where forecasts
fail, not a rule that can be applied at prediction time; only the anchor axes
describe information available when the forecast is made.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from experiments.nocturnal._forecast_artifacts import (
    SUMMARY_FILENAME,
    ForecastArtifactError,
    episode_metadata,
    read_forecast_run,
)
from experiments.nocturnal._old_runs import refuse_old_run
from experiments.nocturnal.covariates import run_model_label
from experiments.nocturnal.episodes import CONTEXT_ROC_WINDOW_MINUTES
from experiments.nocturnal.significance import (
    SubgroupReport,
    _load_episode_metrics_with_skips,
    clustered_metric_cis,
    fairness_summary,
    subgroup_report,
)
from src.data.demographics import CANONICAL_DEMOGRAPHICS
from src.evaluation.episode_builders import SAMPLING_INTERVAL_MINUTES
from src.evaluation.stats import (
    cluster_ratio_bootstrap,
    paired_cluster_ratio_bootstrap,
)
from src.utils.unit import GLUCOSE_CONVERSION_POLICY, mg_dl_to_mmol_l

log = logging.getLogger(__name__)

_MANIFEST_FILENAME = "run_manifest.json"
_POLICY_KEY = "loader_glucose_conversion_policy"
#: Stored glucose unit of nocturnal forecast artifacts (``bg_mM``).
GLUCOSE_UNIT = "mmol/L"
#: Values within this relative distance of a band edge count as on the edge, so
#: unit conversion and float subtraction cannot push a boundary value across.
_EDGE_RTOL = 1e-9
_EDGE_ATOL = 1e-12
_ANCHOR_COLUMNS = ("context_last_bg", "context_roc")
_OVERALL_AXIS = "overall"
_OVERALL_BAND = "all"

_SOURCE_UNITS: dict[str, frozenset[str]] = {
    "observed_glucose": frozenset({"mg/dL", "mmol/L"}),
    "anchor_glucose": frozenset({"mg/dL", "mmol/L"}),
    "observed_roc": frozenset({"mg/dL/min", "mmol/L/min"}),
    "anchor_roc": frozenset({"mg/dL/min", "mmol/L/min"}),
    "lead_time": frozenset({"min"}),
    _OVERALL_AXIS: frozenset({"none"}),
}

_STATS_COLUMNS = (
    "run_id",
    "model",
    "dataset",
    "conversion_policy",
    "patient_id",
    "episode_id",
    "axis",
    "axis_order",
    "band",
    "band_order",
    "n_steps",
    "sum_err",
    "sum_abs_err",
    "sum_sq_err",
)
_RUN_KEYS = ("run_id", "model", "dataset")
_REGIME_COLUMNS = (
    *_RUN_KEYS,
    "axis",
    "band",
    "n_steps",
    "n_episodes",
    "n_patients",
    "step_share",
    "mae",
    "mae_ci_low",
    "mae_ci_high",
    "bias",
    "bias_ci_low",
    "bias_ci_high",
    "rmse",
    "rmse_ci_low",
    "rmse_ci_high",
)
_FAILURE_COLUMNS = (
    *_RUN_KEYS,
    "axis",
    "band",
    "reference",
    "metric",
    "n_steps",
    "n_steps_reference",
    "n_patients",
    "n_patients_reference",
    "estimate",
    "reference_estimate",
    "delta",
    "ci_low",
    "ci_high",
    "p_value",
    "bias",
    "reference_bias",
    "assessed",
    "flagged",
    "reason",
)
_SYSTEMATIC_COLUMNS = (
    "dataset",
    "axis",
    "band",
    "n_runs",
    "n_models_assessed",
    "n_models_flagged",
    "models_flagged",
    "systematic",
    "same_episodes",
)
_PATIENT_COLUMNS = (
    *_RUN_KEYS,
    "patient_id",
    "n_episodes",
    "n_steps",
    "mae",
    "rmse",
    "bias",
    "low_band_mae",
    "low_band_steps",
    "percentile",
    "rank_flagged",
    "status",
)
_CONSISTENCY_COLUMNS = (
    "dataset",
    "patient_id",
    "n_models",
    "n_failed",
    "n_succeeded",
    "n_rank_flagged",
    "failed_all",
)
_COVERAGE_COLUMNS = (
    "dataset",
    "field",
    "n_episodes",
    "n_with_value",
    "coverage",
    "n_distinct",
    "constant_within_dataset",
    "confounded_with_dataset",
)
_SKIPPED_COLUMNS = ("run_id", "reason")


@dataclass(frozen=True)
class Band:
    """One interval of a regime axis, in the axis unit.

    ``lower_closed``/``upper_closed`` say whether each edge belongs to the
    band. Infinite edges are always open.
    """

    label: str
    lower: float = -math.inf
    upper: float = math.inf
    lower_closed: bool = True
    upper_closed: bool = False

    def __post_init__(self) -> None:
        if math.isnan(self.lower) or math.isnan(self.upper):
            raise ValueError(f"band {self.label!r} edges must not be NaN")
        if self.lower > self.upper or (
            self.lower == self.upper and not (self.lower_closed and self.upper_closed)
        ):
            raise ValueError(f"band {self.label!r} is empty")


@dataclass(frozen=True)
class RegimeAxis:
    """A named set of non-overlapping bands over one per-step quantity.

    Attributes:
        name: Axis label used in result tables.
        source: Quantity banded: ``observed_glucose`` (observed value at each
            step), ``observed_roc`` (difference from the previous in-horizon
            step per minute; undefined at the first step), ``lead_time``
            (minutes after forecast start, ``(step + 1) * interval``),
            ``anchor_glucose`` / ``anchor_roc`` (``context_last_bg`` /
            ``context_roc`` from ``episodes.parquet``, applied to every step).
        unit: Unit of the band edges. ``mg/dL`` and ``mg/dL/min`` edges are
            converted to the stored mmol/L unit with the shared conversion;
            observations are never converted or rounded.
        bands: Bands in ascending order. Gaps are allowed; values in a gap are
            excluded with a warning.
        reference: Band that :func:`failure_modes` compares the others with.
    """

    name: str
    source: str
    unit: str
    bands: tuple[Band, ...]
    reference: str | None = None

    def __post_init__(self) -> None:
        if self.source not in _SOURCE_UNITS:
            raise ValueError(
                f"axis {self.name!r}: unknown source {self.source!r}; "
                f"expected one of {sorted(_SOURCE_UNITS)}"
            )
        if self.unit not in _SOURCE_UNITS[self.source]:
            raise ValueError(
                f"axis {self.name!r}: unit {self.unit!r} does not fit source "
                f"{self.source!r}; expected one of {sorted(_SOURCE_UNITS[self.source])}"
            )
        if not self.bands:
            raise ValueError(f"axis {self.name!r} needs at least one band")
        labels = [band.label for band in self.bands]
        if len(set(labels)) != len(labels):
            raise ValueError(f"axis {self.name!r} has duplicate band labels")
        for prev, nxt in zip(self.bands, self.bands[1:]):
            touching = prev.upper == nxt.lower
            if prev.upper > nxt.lower or (
                touching and prev.upper_closed and nxt.lower_closed
            ):
                raise ValueError(
                    f"axis {self.name!r}: bands {prev.label!r} and {nxt.label!r} "
                    "overlap or are out of order"
                )
        if self.reference is not None and self.reference not in labels:
            raise ValueError(
                f"axis {self.name!r}: reference {self.reference!r} is not a band"
            )

    def stored_edges(self) -> list[tuple[float, float]]:
        """Band edges in the stored unit (mmol/L, mmol/L/min or minutes)."""
        if self.unit.startswith("mg/dL"):
            return [
                (float(mg_dl_to_mmol_l(b.lower)), float(mg_dl_to_mmol_l(b.upper)))
                for b in self.bands
            ]
        return [(float(b.lower), float(b.upper)) for b in self.bands]

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description, including the converted edges."""
        return {
            "name": self.name,
            "source": self.source,
            "unit": self.unit,
            "reference": self.reference,
            "bands": [
                {
                    "label": band.label,
                    "lower": band.lower,
                    "upper": band.upper,
                    "lower_closed": band.lower_closed,
                    "upper_closed": band.upper_closed,
                    "stored_lower": lo,
                    "stored_upper": hi,
                }
                for band, (lo, hi) in zip(self.bands, self.stored_edges())
            ],
        }


def _glucose_bands() -> tuple[Band, ...]:
    return (
        Band("very_low", upper=54.0),
        Band("low", 54.0, 70.0),
        Band("in_range", 70.0, 180.0, upper_closed=True),
        Band("high", 180.0, 250.0, lower_closed=False, upper_closed=True),
        Band("very_high", 250.0, lower_closed=False),
    )


def _rate_bands(moderate: float, fast: float) -> tuple[Band, ...]:
    # Magnitude first: a rate exactly at an edge enters the faster band.
    return (
        Band("falling_fast", upper=-fast, upper_closed=True),
        Band("falling", -fast, -moderate, lower_closed=False, upper_closed=True),
        Band("stable", -moderate, moderate, lower_closed=False),
        Band("rising", moderate, fast),
        Band("rising_fast", fast),
    )


def _lead_time_bands(hours: int = 8) -> tuple[Band, ...]:
    bands = [
        Band(
            f"({60 * h}, {60 * (h + 1)}]",
            60.0 * h,
            60.0 * (h + 1),
            lower_closed=False,
            upper_closed=True,
        )
        for h in range(hours)
    ]
    bands.append(Band(f">{60 * hours}", 60.0 * hours, lower_closed=False))
    return tuple(bands)


#: Default axes. These are proposed analysis strata, not clinical targets or
#: alarm thresholds; fix them (and their references) before looking at
#: held-out errors.
DEFAULT_AXES: tuple[RegimeAxis, ...] = (
    RegimeAxis(
        "observed_glucose", "observed_glucose", "mg/dL", _glucose_bands(), "in_range"
    ),
    RegimeAxis(
        "observed_roc", "observed_roc", "mg/dL/min", _rate_bands(1.0, 2.0), "stable"
    ),
    RegimeAxis(
        "observed_roc_mmol",
        "observed_roc",
        "mmol/L/min",
        _rate_bands(0.1, 0.2),
        "stable",
    ),
    RegimeAxis("lead_time", "lead_time", "min", _lead_time_bands(), "(0, 60]"),
    RegimeAxis(
        "anchor_glucose", "anchor_glucose", "mg/dL", _glucose_bands(), "in_range"
    ),
    RegimeAxis(
        "anchor_roc", "anchor_roc", "mg/dL/min", _rate_bands(1.0, 2.0), "stable"
    ),
)
_OVERALL = RegimeAxis(_OVERALL_AXIS, _OVERALL_AXIS, "none", (Band(_OVERALL_BAND),))


@dataclass(frozen=True)
class RegimeData:
    """Output of :func:`load_regime_stats`.

    Attributes:
        stats: One row per (run, episode, axis, band) with at least one valid
            step: ``n_steps`` and the sums of signed, absolute and squared error
            (prediction minus observation, mmol/L). The built-in ``overall``
            axis has a single ``all`` band covering every valid step.
        episodes: One row per loaded forecast episode with its anchor, the
            ``episodes.parquet`` glucose state at forecast start and any
            demographics, when they align by ``episode_id``.
        skipped_runs: Runs left out, with a ``reason``.
    """

    stats: pd.DataFrame
    episodes: pd.DataFrame
    skipped_runs: pd.DataFrame


@dataclass(frozen=True)
class ErrorAnalysisReport:
    """Tables produced by :func:`analyze_errors`.

    ``patient_summary`` and ``patient_consistency`` hold study patient
    identifiers; treat them as sensitive.
    """

    settings: dict[str, Any]
    dataset_metrics: pd.DataFrame
    regime_metrics: pd.DataFrame
    failure_modes: pd.DataFrame
    systematic_failures: pd.DataFrame
    cohort: SubgroupReport
    cohort_summary: pd.DataFrame
    metadata_coverage: pd.DataFrame
    patient_summary: pd.DataFrame
    patient_consistency: pd.DataFrame
    skipped_runs: pd.DataFrame
    notes: tuple[str, ...] = field(default=())


def _validate_axes(axes: Sequence[RegimeAxis]) -> tuple[RegimeAxis, ...]:
    resolved = tuple(axes)
    names = [axis.name for axis in resolved]
    if len(set(names)) != len(names):
        raise ValueError("axis names must be unique")
    if _OVERALL_AXIS in names:
        raise ValueError(f"axis name {_OVERALL_AXIS!r} is reserved")
    return resolved


def _check_interval(interval_mins: float) -> None:
    if not (math.isfinite(interval_mins) and interval_mins > 0):
        raise ValueError("interval_mins must be a positive finite number")


def _read_conversion_policy(run_dir: Path) -> str | None:
    path = run_dir / _MANIFEST_FILENAME
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    policy = manifest.get(_POLICY_KEY) if isinstance(manifest, dict) else None
    return None if policy is None else str(policy)


def _policy_gate(
    run_dirs: Sequence[str | Path], conversion_policy: str | None
) -> tuple[list[Path], list[dict[str, str]]]:
    """Keep runs whose manifest records ``conversion_policy`` (``None`` keeps all).

    Raises:
        OldRunError: When a run directory is in an old format.
    """
    eligible: list[Path] = []
    skipped: list[dict[str, str]] = []
    for raw in run_dirs:
        run_dir = Path(raw)
        # Before the policy check, which would otherwise leave out a run in
        # an old format as "policy unknown" when it has no manifest.
        refuse_old_run(run_dir)
        if conversion_policy is not None:
            policy = _read_conversion_policy(run_dir)
            if policy != conversion_policy:
                reason = (
                    "conversion_policy_unknown"
                    if policy is None
                    else "conversion_policy_mismatch"
                )
                log.warning(
                    "skipping %s: glucose conversion policy %r, expected %r",
                    run_dir,
                    policy,
                    conversion_policy,
                )
                skipped.append({"run_id": str(run_dir.resolve()), "reason": reason})
                continue
        eligible.append(run_dir)
    return eligible, skipped


def _band_index(
    values: np.ndarray, axis: RegimeAxis, edges: list[tuple[float, float]]
) -> np.ndarray:
    """Band position per value, ``-1`` for missing or out-of-band values."""
    index = np.full(values.shape, -1, dtype=np.int64)
    finite = np.isfinite(values)
    for position, (band, (lo, hi)) in enumerate(zip(axis.bands, edges)):
        inside = finite.copy()
        if math.isfinite(lo):
            at_lo = np.isclose(values, lo, rtol=_EDGE_RTOL, atol=_EDGE_ATOL)
            inside &= (
                (values > lo) & ~at_lo
                if not band.lower_closed
                else ((values > lo) | at_lo)
            )
        if math.isfinite(hi):
            at_hi = np.isclose(values, hi, rtol=_EDGE_RTOL, atol=_EDGE_ATOL)
            inside &= (
                (values < hi) & ~at_hi
                if not band.upper_closed
                else ((values < hi) | at_hi)
            )
        index[inside & (index < 0)] = position
    return index


def _axis_values(
    source: str,
    actuals: np.ndarray,
    interval_mins: float,
    anchors: Mapping[str, np.ndarray],
) -> np.ndarray:
    n_eps, horizon = actuals.shape
    if source == "observed_glucose":
        return actuals
    if source == "observed_roc":
        roc = np.full(actuals.shape, np.nan)
        roc[:, 1:] = np.diff(actuals, axis=1) / interval_mins
        return roc
    if source == "lead_time":
        lead = (np.arange(horizon, dtype=np.float64) + 1.0) * interval_mins
        return np.broadcast_to(lead, actuals.shape)
    if source == _OVERALL_AXIS:
        return np.zeros(actuals.shape)
    column = "context_last_bg" if source == "anchor_glucose" else "context_roc"
    return np.broadcast_to(anchors[column][:, None], (n_eps, horizon))


def _anchor_arrays(metadata: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {
        column: np.array(
            [_as_float(row.get(column)) for row in metadata], dtype=np.float64
        )
        for column in _ANCHOR_COLUMNS
    }


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _run_stats(
    run_id: str,
    model: str,
    dataset: str,
    policy: str | None,
    predictions: np.ndarray,
    actuals: np.ndarray,
    episode_ids: Sequence[str],
    patient_ids: Sequence[str],
    metadata: Sequence[Mapping[str, Any]],
    axes: Sequence[RegimeAxis],
    interval_mins: float,
) -> pd.DataFrame:
    pred = np.asarray(predictions, dtype=np.float64)
    obs = np.asarray(actuals, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(obs)
    err = np.where(valid, pred - obs, 0.0)
    abs_err, sq_err = np.abs(err), err * err
    anchors = _anchor_arrays(metadata)
    n_eps = obs.shape[0]
    episode_index = np.broadcast_to(np.arange(n_eps)[:, None], obs.shape)

    frames: list[pd.DataFrame] = []
    for axis_order, axis in enumerate((_OVERALL, *axes)):
        # Rates use every finite observation; the error mask applies afterwards.
        values = _axis_values(axis.source, obs, interval_mins, anchors)
        band = _band_index(values, axis, axis.stored_edges())
        band = np.where(valid, band, -1)
        outside = int((valid & np.isfinite(values) & (band < 0)).sum())
        if outside:
            log.warning(
                "%s: %d step(s) fall outside the %r bands and are excluded",
                run_id,
                outside,
                axis.name,
            )
        keep = band >= 0
        if not keep.any():
            continue
        n_bands = len(axis.bands)
        key = (episode_index[keep] * n_bands + band[keep]).astype(np.int64)
        size = n_eps * n_bands
        counts = np.bincount(key, minlength=size)
        present = np.flatnonzero(counts)
        sums = {
            name: np.bincount(key, weights=weights[keep], minlength=size)[present]
            for name, weights in (
                ("sum_err", err),
                ("sum_abs_err", abs_err),
                ("sum_sq_err", sq_err),
            )
        }
        eps, bands = np.divmod(present, n_bands)
        frames.append(
            pd.DataFrame(
                {
                    "episode_pos": eps,
                    "axis": axis.name,
                    "axis_order": axis_order,
                    "band": [axis.bands[i].label for i in bands],
                    "band_order": bands,
                    "n_steps": counts[present],
                    **sums,
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=pd.Index(list(_STATS_COLUMNS)))
    stats = pd.concat(frames, ignore_index=True)
    pos = stats.pop("episode_pos").to_numpy()
    stats["episode_id"] = np.asarray(episode_ids, dtype=object)[pos]
    stats["patient_id"] = np.asarray(patient_ids, dtype=object)[pos]
    stats["conversion_policy"] = policy
    stats["dataset"] = dataset
    stats["model"] = model
    stats["run_id"] = run_id
    return stats.reindex(columns=list(_STATS_COLUMNS))


def load_regime_stats(
    run_dirs: Sequence[str | Path],
    *,
    axes: Sequence[RegimeAxis] = DEFAULT_AXES,
    interval_mins: float = SAMPLING_INTERVAL_MINUTES,
    conversion_policy: str | None = GLUCOSE_CONVERSION_POLICY,
    include_demographics: bool = True,
) -> RegimeData:
    """Reduce each run's forecasts to per-episode, per-band error sums.

    Each run directory needs ``results_summary.json`` and ``forecasts.npz``
    (point forecasts and actuals in mmol/L). Steps where either value is not
    finite are masked; the rest of the episode is kept. Episode anchors, the
    glucose state at forecast start and demographics are attached only when
    ``episodes.parquet`` aligns with the forecasts by ``episode_id``. A run
    whose ``episodes.parquet`` has no ``context_last_bg`` or ``context_roc``
    column is in an old format and stops the load.

    Args:
        run_dirs: Nocturnal evaluation run directories.
        axes: Regime axes to band; see :data:`DEFAULT_AXES`.
        interval_mins: Sampling interval of the forecasts, in minutes.
        conversion_policy: Keep only runs whose ``run_manifest.json`` records
            this glucose conversion policy; others are skipped. ``None`` keeps
            every run (and mixes conversion provenance).
        include_demographics: Join ``demographics.parquet`` into ``episodes``.

    Returns:
        A :class:`RegimeData`. Unusable runs are listed in ``skipped_runs``;
        one bad run never aborts the batch.

    Raises:
        OldRunError: When a run directory is in an old format.
    """
    resolved_axes = _validate_axes(axes)
    _check_interval(interval_mins)
    eligible, skipped = _policy_gate(run_dirs, conversion_policy)

    stats_frames: list[pd.DataFrame] = []
    episode_frames: list[pd.DataFrame] = []
    for run_dir in eligible:
        try:
            run = read_forecast_run(run_dir, load_quantiles=False)
        except ForecastArtifactError as exc:
            log.warning("skipping %s: %s", run_dir, exc)
            skipped.append({"run_id": str(run_dir.resolve()), "reason": exc.reason})
            continue
        policy = _read_conversion_policy(run_dir)
        valid = np.isfinite(run.predictions) & np.isfinite(run.actuals)
        if not valid.any():
            log.warning("skipping %s: no finite forecast steps", run_dir)
            skipped.append({"run_id": run.run_id, "reason": "no_finite_steps"})
            continue
        metadata = episode_metadata(
            run_dir,
            run.episode_ids,
            run.patient_ids,
            extra_columns=_ANCHOR_COLUMNS,
            required_columns=_ANCHOR_COLUMNS,
        )
        if not include_demographics:
            keep = {"patient_id", "anchor", *_ANCHOR_COLUMNS}
            metadata = [{k: v for k, v in row.items() if k in keep} for row in metadata]
        stats_frames.append(
            _run_stats(
                run.run_id,
                run.model,
                run.dataset,
                policy,
                run.predictions,
                run.actuals,
                run.episode_ids,
                run.patient_ids,
                metadata,
                resolved_axes,
                interval_mins,
            )
        )
        episodes = pd.DataFrame(list(metadata))
        episodes["run_id"] = run.run_id
        episodes["model"] = run.model
        episodes["dataset"] = run.dataset
        episodes["conversion_policy"] = policy
        episodes["patient_id"] = run.patient_ids
        episodes["episode_id"] = run.episode_ids
        episodes["n_valid_steps"] = valid.sum(axis=1)
        for column in ("anchor", *_ANCHOR_COLUMNS):
            if column not in episodes.columns:
                episodes[column] = np.nan
        episode_frames.append(episodes)

    stats = (
        pd.concat(stats_frames, ignore_index=True)
        if stats_frames
        else pd.DataFrame(columns=pd.Index(list(_STATS_COLUMNS)))
    )
    episodes = (
        pd.concat(episode_frames, ignore_index=True)
        if episode_frames
        else pd.DataFrame(
            columns=pd.Index(
                [
                    *_RUN_KEYS,
                    "conversion_policy",
                    "patient_id",
                    "episode_id",
                    "anchor",
                    *_ANCHOR_COLUMNS,
                    "n_valid_steps",
                ]
            )
        )
    )
    return RegimeData(
        stats=stats,
        episodes=episodes,
        skipped_runs=pd.DataFrame(skipped, columns=pd.Index(list(_SKIPPED_COLUMNS))),
    )


def _check_stats(stats: pd.DataFrame) -> None:
    missing = sorted(set(_STATS_COLUMNS) - set(stats.columns))
    if missing:
        raise ValueError(f"stats is missing required columns {missing}")


def _check_bootstrap(n_boot: int, confidence_level: float) -> None:
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")


def _patient_sums(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        frame.groupby("patient_id", sort=True)[
            ["n_steps", "sum_err", "sum_abs_err", "sum_sq_err"]
        ].sum()
    )


def regime_metrics(
    stats: pd.DataFrame,
    *,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Step-weighted MAE, bias and RMSE per (run, axis, band).

    ``bias`` is mean(prediction - observation), so a positive bias means the
    model over-forecasts. ``step_share`` is the band's share of the steps the
    axis covers in that run. CIs resample patients and are ``NaN`` when fewer
    than two patients contribute.
    """
    _check_stats(stats)
    _check_bootstrap(n_boot, confidence_level)
    rng = np.random.default_rng(random_state)
    totals = {
        key: float(total)
        for key, total in stats.groupby([*_RUN_KEYS, "axis"], sort=False)["n_steps"]
        .sum()
        .items()
    }
    rows: list[dict[str, Any]] = []
    for keys, sub in stats.groupby(
        [*_RUN_KEYS, "axis_order", "axis", "band_order", "band"], sort=True
    ):
        run_id, model, dataset, _, axis, _, band = keys
        per_patient = _patient_sums(sub)
        n = per_patient["n_steps"].to_numpy(dtype=np.float64)
        n_steps = float(n.sum())
        row: dict[str, Any] = {
            "run_id": run_id,
            "model": model,
            "dataset": dataset,
            "axis": axis,
            "band": band,
            "n_steps": int(n_steps),
            "n_episodes": int(sub["episode_id"].nunique()),
            "n_patients": len(per_patient),
            "step_share": n_steps / totals[(run_id, model, dataset, axis)],
        }
        for metric, column, transform in (
            ("mae", "sum_abs_err", None),
            ("bias", "sum_err", None),
            ("rmse", "sum_sq_err", np.sqrt),
        ):
            num = per_patient[column].to_numpy(dtype=np.float64)
            ratio = float(num.sum() / n_steps)
            row[metric] = math.sqrt(ratio) if transform is not None else ratio
            row[f"{metric}_ci_low"] = row[f"{metric}_ci_high"] = float("nan")
            if len(per_patient) >= 2:
                res = cluster_ratio_bootstrap(
                    num,
                    n,
                    per_patient.index.to_numpy(),
                    transform=transform,
                    n_boot=n_boot,
                    confidence_level=confidence_level,
                    random_state=rng,
                )
                row[f"{metric}_ci_low"] = res.ci_low
                row[f"{metric}_ci_high"] = res.ci_high
        rows.append(row)
    return pd.DataFrame(rows, columns=pd.Index(list(_REGIME_COLUMNS)))


def default_references(axes: Sequence[RegimeAxis] = DEFAULT_AXES) -> dict[str, str]:
    """``{axis: reference band}`` for axes that define a reference."""
    return {axis.name: axis.reference for axis in axes if axis.reference is not None}


def failure_modes(
    stats: pd.DataFrame,
    *,
    references: Mapping[str, str] | None = None,
    metric: str = "mae",
    min_patients: int = 5,
    min_steps: int = 50,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Compare each band's error with its axis reference band, within a run.

    ``delta`` is ``metric(band) - metric(reference)`` (mmol/L); positive means
    the band is worse. Both sides come from the same run and mostly the same
    patients, so the interval uses a paired patient-clustered bootstrap. A
    band is ``flagged`` when it is assessed and its CI lies above zero.

    A band is not assessed (``reason`` says why) when the reference is absent
    (``reference_absent``), either side has fewer than ``min_patients``
    contributing patients (``too_few_patients``) or fewer than ``min_steps``
    steps (``too_few_steps``), or the CI is undefined (``ci_undefined``). Point
    estimates are still reported. Sparse bands, such as very low glucose, are
    therefore unassessed rather than successes.

    Args:
        stats: ``RegimeData.stats``.
        references: ``{axis: band}``; defaults to :func:`default_references`.
            Axes without a reference are not compared.
        metric: ``"mae"`` or ``"rmse"``.
        min_patients: Minimum contributing patients on each side (>= 2).
        min_steps: Minimum steps on each side.
        n_boot, confidence_level, random_state: Bootstrap controls.

    Notes:
        Intervals and flags are not adjusted for the number of bands, axes and
        runs compared. Observed-value axes condition on the outcome, so a flag
        describes where errors are larger, not why.
    """
    _check_stats(stats)
    _check_bootstrap(n_boot, confidence_level)
    if metric not in ("mae", "rmse"):
        raise ValueError("metric must be 'mae' or 'rmse'")
    if min_patients < 2:
        raise ValueError("min_patients must be >= 2")
    if min_steps < 1:
        raise ValueError("min_steps must be >= 1")
    refs = dict(default_references() if references is None else references)
    column = "sum_abs_err" if metric == "mae" else "sum_sq_err"
    transform = np.sqrt if metric == "rmse" else None
    rng = np.random.default_rng(random_state)

    def value(num: float, den: float) -> float:
        if den == 0:
            return float("nan")
        return math.sqrt(num / den) if transform is not None else num / den

    rows: list[dict[str, Any]] = []
    for keys, sub in stats.groupby([*_RUN_KEYS, "axis_order", "axis"], sort=True):
        run_id, model, dataset, _, axis = keys
        reference = refs.get(str(axis))
        if reference is None:
            continue
        sums = sub.groupby(["band_order", "band", "patient_id"], sort=True)[
            ["n_steps", "sum_err", column]
        ].sum()
        bands = sums.index.droplevel("patient_id").unique()
        ref_sums = (
            sums.xs(reference, level="band").droplevel("band_order")
            if reference in sums.index.get_level_values("band")
            else None
        )
        for band_order, band in bands:
            if band == reference:
                continue
            band_sums = sums.xs((band_order, band), level=("band_order", "band"))
            n_band = float(band_sums["n_steps"].sum())
            row: dict[str, Any] = {
                "run_id": run_id,
                "model": model,
                "dataset": dataset,
                "axis": axis,
                "band": band,
                "reference": reference,
                "metric": metric,
                "n_steps": int(n_band),
                "n_steps_reference": 0,
                "n_patients": len(band_sums),
                "n_patients_reference": 0,
                "estimate": value(float(band_sums[column].sum()), n_band),
                "reference_estimate": float("nan"),
                "delta": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "p_value": float("nan"),
                "bias": float(band_sums["sum_err"].sum()) / n_band,
                "reference_bias": float("nan"),
                "assessed": False,
                "flagged": False,
                "reason": None,
            }
            if ref_sums is None:
                row["reason"] = "reference_absent"
                rows.append(row)
                continue
            n_ref = float(ref_sums["n_steps"].sum())
            row["n_steps_reference"] = int(n_ref)
            row["n_patients_reference"] = len(ref_sums)
            row["reference_estimate"] = value(float(ref_sums[column].sum()), n_ref)
            row["reference_bias"] = float(ref_sums["sum_err"].sum()) / n_ref
            row["delta"] = row["estimate"] - row["reference_estimate"]
            if min(len(band_sums), len(ref_sums)) < min_patients:
                row["reason"] = "too_few_patients"
            elif min(n_band, n_ref) < min_steps:
                row["reason"] = "too_few_steps"
            else:
                paired = band_sums.join(
                    ref_sums, how="outer", lsuffix="_a", rsuffix="_b"
                ).fillna(0.0)
                result = paired_cluster_ratio_bootstrap(
                    paired[f"{column}_a"].to_numpy(dtype=np.float64),
                    paired["n_steps_a"].to_numpy(dtype=np.float64),
                    paired[f"{column}_b"].to_numpy(dtype=np.float64),
                    paired["n_steps_b"].to_numpy(dtype=np.float64),
                    paired.index.to_numpy(),
                    transform=transform,
                    n_boot=n_boot,
                    confidence_level=confidence_level,
                    random_state=rng,
                )
                row.update(
                    delta=result.delta,
                    ci_low=result.ci_low,
                    ci_high=result.ci_high,
                    p_value=result.p_value,
                )
                if math.isfinite(result.ci_low) and math.isfinite(result.ci_high):
                    row["assessed"] = True
                    row["flagged"] = bool(result.ci_low > 0.0)
                else:
                    row["reason"] = "ci_undefined"
            rows.append(row)
    return pd.DataFrame(rows, columns=pd.Index(list(_FAILURE_COLUMNS)))


def _episode_sets(
    episodes: pd.DataFrame,
) -> dict[str, frozenset[tuple[str, str]] | None]:
    """Each run's evaluated episodes as stable (patient, anchor) identities.

    ``episode_id`` is numbered within a run, so it cannot show that two runs
    used the same episodes. A run with any unknown anchor maps to ``None``.
    """
    missing = sorted({"run_id", "patient_id", "anchor"} - set(episodes.columns))
    if missing:
        raise ValueError(f"episodes is missing required columns {missing}")
    frame = episodes
    if "n_valid_steps" in frame.columns:
        evaluated = pd.Series(frame["n_valid_steps"]).to_numpy() > 0
        frame = frame.loc[evaluated]
    sets: dict[str, frozenset[tuple[str, str]] | None] = {}
    for run_id, group in frame.groupby("run_id", sort=False):
        anchors = pd.Series(group["anchor"])
        if bool(anchors.isna().any()):
            sets[str(run_id)] = None
            continue
        patients = pd.Series(group["patient_id"]).astype(str)
        sets[str(run_id)] = frozenset(zip(patients, anchors.astype(str)))
    return sets


def systematic_failure_summary(
    failures: pd.DataFrame,
    *,
    episodes: pd.DataFrame | None = None,
    min_fraction: float = 0.5,
) -> pd.DataFrame:
    """Roll failure modes up across models, per (dataset, axis, band).

    A model counts as assessed when any of its runs assessed the band, and as
    flagged only when every assessed run flagged it, so several runs of one
    model (for example, anchor variants) count once. A band is ``systematic``
    when at least two models were assessed and the flagged share is at least
    ``min_fraction``.

    ``same_episodes`` (when ``episodes``, such as ``RegimeData.episodes``, is
    given) says whether every assessed run was evaluated on the same
    (patient, anchor) episodes; when it is ``False``, differences in case mix
    can explain disagreement between models. It is ``None`` when any assessed
    run's anchors are unknown.
    """
    if not 0.0 < min_fraction <= 1.0:
        raise ValueError("min_fraction must be in (0, 1]")
    missing = sorted(
        {"run_id", "model", "dataset", "axis", "band", "assessed", "flagged"}
        - set(failures.columns)
    )
    if missing:
        raise ValueError(f"failures is missing required columns {missing}")
    if failures.empty:
        return pd.DataFrame(columns=pd.Index(list(_SYSTEMATIC_COLUMNS)))
    episode_sets = _episode_sets(episodes) if episodes is not None else None
    rows: list[dict[str, Any]] = []
    for (dataset, axis, band), sub in failures.groupby(
        ["dataset", "axis", "band"], sort=True
    ):
        assessed = sub[sub["assessed"].astype(bool)]
        by_model = assessed.groupby("model", sort=True)["flagged"].agg(
            lambda flags: bool(flags.astype(bool).all())
        )
        flagged_models = sorted(str(m) for m, flag in by_model.items() if flag)
        n_assessed = len(by_model)
        same: bool | None = None
        if episode_sets is not None and not assessed.empty:
            sets = {episode_sets.get(str(run_id)) for run_id in assessed["run_id"]}
            same = None if None in sets else len(sets) == 1
        rows.append(
            {
                "dataset": dataset,
                "axis": axis,
                "band": band,
                "n_runs": int(sub["run_id"].nunique()),
                "n_models_assessed": n_assessed,
                "n_models_flagged": len(flagged_models),
                "models_flagged": ", ".join(flagged_models),
                "systematic": bool(
                    n_assessed >= 2 and len(flagged_models) / n_assessed >= min_fraction
                ),
                "same_episodes": same,
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(list(_SYSTEMATIC_COLUMNS)))


def patient_summary(
    stats: pd.DataFrame,
    *,
    metric: str = "mae",
    min_episodes: int = 5,
    rank_percentile: float = 90.0,
    failure_threshold: float | None = None,
    success_threshold: float | None = None,
    low_bands: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Per-(run, patient) error and success/failure status.

    ``mae``, ``rmse`` and ``bias`` cover every valid step (mmol/L).
    ``low_band_mae`` covers the ``low_bands`` (default: observed glucose below
    70 mg/dL). ``percentile`` ranks a patient's ``metric`` among the run's
    patients with enough episodes; ``rank_flagged`` marks those at or above
    ``rank_percentile``. A rank is relative: a high-ranked patient may still
    have small errors, so ranking never sets ``status`` on its own.

    ``status`` is ``insufficient`` below ``min_episodes``; otherwise
    ``failure`` when ``metric`` exceeds ``failure_threshold``, ``success`` when
    it is at most ``success_threshold``, ``typical`` in between, and
    ``unclassified`` when neither threshold is set.
    """
    _check_stats(stats)
    if metric not in ("mae", "rmse"):
        raise ValueError("metric must be 'mae' or 'rmse'")
    if min_episodes < 1:
        raise ValueError("min_episodes must be >= 1")
    if not 0.0 <= rank_percentile <= 100.0:
        raise ValueError("rank_percentile must be in [0, 100]")
    for name, threshold in (
        ("failure_threshold", failure_threshold),
        ("success_threshold", success_threshold),
    ):
        if threshold is not None and not math.isfinite(threshold):
            raise ValueError(f"{name} must be finite")
    if (
        failure_threshold is not None
        and success_threshold is not None
        and success_threshold > failure_threshold
    ):
        raise ValueError("success_threshold must not exceed failure_threshold")
    low = dict(
        {"observed_glucose": ("very_low", "low")} if low_bands is None else low_bands
    )

    keys = [*_RUN_KEYS, "patient_id"]
    overall = stats[stats["axis"] == _OVERALL_AXIS]
    if overall.empty:
        return pd.DataFrame(columns=pd.Index(list(_PATIENT_COLUMNS)))
    table = pd.DataFrame(
        overall.groupby(keys, sort=True).agg(
            n_episodes=("episode_id", "nunique"),
            n_steps=("n_steps", "sum"),
            sum_err=("sum_err", "sum"),
            sum_abs_err=("sum_abs_err", "sum"),
            sum_sq_err=("sum_sq_err", "sum"),
        )
    )
    n = table["n_steps"].astype(np.float64)
    table["mae"] = table["sum_abs_err"] / n
    table["rmse"] = np.sqrt(table["sum_sq_err"] / n)
    table["bias"] = table["sum_err"] / n

    low_mask = np.zeros(len(stats), dtype=bool)
    for axis, bands in low.items():
        low_mask |= (stats["axis"] == axis).to_numpy() & stats["band"].isin(
            list(bands)
        ).to_numpy()
    low_sums = (
        stats[low_mask].groupby(keys, sort=True)[["n_steps", "sum_abs_err"]].sum()
    )
    table = table.join(low_sums, rsuffix="_low")
    table["low_band_steps"] = table["n_steps_low"].fillna(0).astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        table["low_band_mae"] = np.where(
            table["low_band_steps"] > 0,
            table["sum_abs_err_low"] / table["n_steps_low"],
            np.nan,
        )
    table = table.reset_index()

    sufficient = table["n_episodes"] >= min_episodes
    table["percentile"] = np.nan
    ranked = (
        table[sufficient]
        .groupby("run_id", sort=False)[metric]
        .rank(pct=True, method="max")
    )
    table.loc[ranked.index, "percentile"] = 100.0 * ranked
    table["rank_flagged"] = sufficient & (table["percentile"] >= rank_percentile)

    status = np.full(len(table), "unclassified", dtype=object)
    values = table[metric].to_numpy(dtype=np.float64)
    if failure_threshold is not None or success_threshold is not None:
        status[:] = "typical"
        if success_threshold is not None:
            status[values <= success_threshold] = "success"
        if failure_threshold is not None:
            status[values > failure_threshold] = "failure"
    status[~sufficient.to_numpy()] = "insufficient"
    table["status"] = status
    return table.reindex(columns=list(_PATIENT_COLUMNS))


def patient_consistency(patients: pd.DataFrame) -> pd.DataFrame:
    """Per-(dataset, patient) agreement of statuses across models.

    Counts distinct models with a classified status (``insufficient`` is left
    out). A model with several runs counts as failed or succeeded only when all
    its classified runs agree. ``failed_all`` separates patients that every
    model fails on from model-specific failures.
    """
    missing = sorted(
        {"model", "dataset", "patient_id", "status", "rank_flagged"}
        - set(patients.columns)
    )
    if missing:
        raise ValueError(f"patients is missing required columns {missing}")
    classified = patients[patients["status"] != "insufficient"]
    if classified.empty:
        return pd.DataFrame(columns=pd.Index(list(_CONSISTENCY_COLUMNS)))
    per_model = classified.groupby(["dataset", "patient_id", "model"], sort=True).agg(
        failed=("status", lambda s: bool((s == "failure").all())),
        succeeded=("status", lambda s: bool((s == "success").all())),
        rank_flagged=("rank_flagged", lambda s: bool(s.astype(bool).all())),
    )
    table = pd.DataFrame(
        per_model.groupby(["dataset", "patient_id"], sort=True).agg(
            n_models=("failed", "size"),
            n_failed=("failed", "sum"),
            n_succeeded=("succeeded", "sum"),
            n_rank_flagged=("rank_flagged", "sum"),
        )
    )
    table["failed_all"] = table["n_failed"] == table["n_models"]
    table = table.reset_index()
    for column in ("n_models", "n_failed", "n_succeeded", "n_rank_flagged"):
        table[column] = table[column].astype(int)
    return table.reindex(columns=list(_CONSISTENCY_COLUMNS))


def metadata_coverage(
    episodes: pd.DataFrame, *, fields: Sequence[str] | None = None
) -> pd.DataFrame:
    """How well each metadata field supports per-dataset comparisons.

    Episodes evaluated by several runs count once: rows are de-duplicated on
    (dataset, patient, anchor), or on run and ``episode_id`` when the anchor is
    unknown, taking each field's first non-null value across the duplicates.
    ``constant_within_dataset`` is true when a dataset has a single
    value. ``confounded_with_dataset`` is true when the field varies across
    datasets but every dataset with values is constant, so its effect cannot be
    separated from the dataset's (for example, one CGM device per dataset).

    Args:
        episodes: ``RegimeData.episodes`` or any per-episode table with
            ``dataset`` and ``patient_id``.
        fields: Columns to report; defaults to canonical demographic fields and
            the forecast-start glucose state present in ``episodes``.
    """
    missing = sorted({"dataset", "patient_id"} - set(episodes.columns))
    if missing:
        raise ValueError(f"episodes is missing required columns {missing}")
    if fields is None:
        names = [
            name
            for name in (*CANONICAL_DEMOGRAPHICS, *_ANCHOR_COLUMNS)
            if name in episodes.columns
        ]
    else:
        names = list(dict.fromkeys(fields))
        absent = [name for name in names if name not in episodes.columns]
        if absent:
            raise ValueError(f"fields not found in episodes: {absent}")
    if episodes.empty or not names:
        return pd.DataFrame(columns=pd.Index(list(_COVERAGE_COLUMNS)))

    frame = episodes.copy()
    anchor = (
        frame["anchor"].astype("string")
        if "anchor" in frame.columns
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )
    run_ids = frame["run_id"] if "run_id" in frame.columns else ""
    episode_ids = frame["episode_id"] if "episode_id" in frame.columns else frame.index
    fallback = pd.Series(
        [
            f"run:{run}|{episode}"
            for run, episode in zip(pd.Series(run_ids, index=frame.index), episode_ids)
        ],
        index=frame.index,
        dtype="string",
    )
    frame["_episode_key"] = anchor.fillna(fallback)
    # Coalesce rather than keep the first duplicate, so a run without a
    # demographics sidecar does not hide values another run supplies.
    key = ["dataset", "patient_id", "_episode_key"]
    values = [name for name in names if name not in key]
    frame = (
        frame[[*key, *values]]
        .groupby(key, sort=False, dropna=False)
        .first()
        .reset_index()
    )

    rows: list[dict[str, Any]] = []
    for name in names:
        per_dataset: list[dict[str, Any]] = []
        for dataset, sub in frame.groupby("dataset", sort=True):
            values = pd.Series(sub[name])
            present = values.notna()
            n_distinct = len({str(v) for v in values[present]})
            per_dataset.append(
                {
                    "dataset": dataset,
                    "field": name,
                    "n_episodes": len(sub),
                    "n_with_value": int(present.sum()),
                    "coverage": float(present.mean()) if len(sub) else float("nan"),
                    "n_distinct": n_distinct,
                    "constant_within_dataset": n_distinct == 1,
                }
            )
        column = pd.Series(frame[name])
        overall_distinct = len({str(v) for v in column[column.notna()]})
        populated = [row for row in per_dataset if row["n_with_value"] > 0]
        confounded = bool(
            len(populated) >= 2
            and overall_distinct > 1
            and all(row["constant_within_dataset"] for row in populated)
        )
        for row in per_dataset:
            row["confounded_with_dataset"] = confounded
        rows.extend(per_dataset)
    return pd.DataFrame(rows, columns=pd.Index(list(_COVERAGE_COLUMNS)))


def _random_state_setting(random_state: int | np.random.Generator | None) -> Any:
    if random_state is None or isinstance(random_state, (int, np.integer)):
        return None if random_state is None else int(random_state)
    return "generator"


def analyze_errors(
    run_dirs: Sequence[str | Path],
    *,
    axes: Sequence[RegimeAxis] = DEFAULT_AXES,
    interval_mins: float = SAMPLING_INTERVAL_MINUTES,
    conversion_policy: str | None = GLUCOSE_CONVERSION_POLICY,
    episode_metric: str = "rmse",
    cohort_references: Mapping[str, Any] | None = None,
    cohort_bins: Mapping[str, Sequence[float]] | None = None,
    failure_metric: str = "mae",
    min_patients: int = 5,
    min_steps: int = 50,
    min_fraction: float = 0.5,
    patient_metric: str = "mae",
    min_episodes: int = 5,
    rank_percentile: float = 90.0,
    failure_threshold: float | None = None,
    success_threshold: float | None = None,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> ErrorAnalysisReport:
    """Build every error-analysis table for a set of nocturnal runs.

    Per-dataset and per-cohort tables use each run's ``episodes.parquet``
    (``episode_metric`` per episode, via
    :func:`~experiments.nocturnal.significance.clustered_metric_cis` and
    :func:`~experiments.nocturnal.significance.subgroup_report`), so runs
    without ``forecasts.npz`` still contribute to them. Regime, failure and
    patient tables use the forecast arrays (:func:`load_regime_stats`). Runs
    whose manifest does not record ``conversion_policy`` are left out of every
    table. ``skipped_runs`` lists every exclusion with a ``reason``; a run can
    appear once per table source, for example ``missing_artifacts`` (no
    forecasts, so no regime or patient rows) without being dropped from the
    per-dataset tables, or ``missing_episode_columns`` (dropped from the
    per-dataset and cohort tables only).

    The defaults for bands, references, ``min_patients``, ``min_steps``,
    ``min_fraction`` and the patient criteria are placeholders, not validated
    criteria. Fix them, record ``report.settings`` with the results, and apply
    them unchanged across models and datasets before examining held-out errors.

    Returns:
        An :class:`ErrorAnalysisReport`.
    """
    resolved_axes = _validate_axes(axes)
    _check_interval(interval_mins)
    _check_bootstrap(n_boot, confidence_level)
    references = default_references(resolved_axes)
    rng = np.random.default_rng(random_state)
    eligible, skipped = _policy_gate(run_dirs, conversion_policy)

    episode_metrics, episode_skips = _load_episode_metrics_with_skips(
        eligible, metric=episode_metric, include_demographics=True
    )
    labels = [_summary_labels(path) for path in eligible]
    run_counts = Counter(
        (str(run_model_label(s)), str(s.get("dataset")))
        for s in labels
        if run_model_label(s) is not None
    )
    for (model, dataset), count in sorted(run_counts.items()):
        if count < 2:
            continue
        log.warning(
            "%s on %s has several runs; per-dataset and cohort tables pool them, "
            "while regime and patient tables keep them apart by run_id",
            model,
            dataset,
        )
    dataset_metrics = clustered_metric_cis(
        episode_metrics,
        metric=episode_metric,
        n_boot=n_boot,
        confidence_level=confidence_level,
        random_state=rng,
    )
    cohort = subgroup_report(
        episode_metrics,
        metric=episode_metric,
        references=cohort_references,
        bins=cohort_bins,
        n_boot=n_boot,
        confidence_level=confidence_level,
        random_state=rng,
    )

    data = load_regime_stats(
        eligible,
        axes=resolved_axes,
        interval_mins=interval_mins,
        conversion_policy=None,
    )
    regimes = regime_metrics(
        data.stats, n_boot=n_boot, confidence_level=confidence_level, random_state=rng
    )
    failures = failure_modes(
        data.stats,
        references=references,
        metric=failure_metric,
        min_patients=min_patients,
        min_steps=min_steps,
        n_boot=n_boot,
        confidence_level=confidence_level,
        random_state=rng,
    )
    patients = patient_summary(
        data.stats,
        metric=patient_metric,
        min_episodes=min_episodes,
        rank_percentile=rank_percentile,
        failure_threshold=failure_threshold,
        success_threshold=success_threshold,
    )
    settings: dict[str, Any] = {
        "glucose_unit": GLUCOSE_UNIT,
        "conversion_policy": conversion_policy,
        "interval_mins": interval_mins,
        "context_roc_window_minutes": CONTEXT_ROC_WINDOW_MINUTES,
        "weighting": "step",
        "ci_method": "patient-clustered percentile bootstrap",
        "axes": [axis.describe() for axis in resolved_axes],
        "references": references,
        "episode_metric": episode_metric,
        "cohort_references": dict(cohort_references or {}),
        "cohort_bins": {k: list(v) for k, v in (cohort_bins or {}).items()},
        "failure_metric": failure_metric,
        "min_patients": min_patients,
        "min_steps": min_steps,
        "min_fraction": min_fraction,
        "patient_metric": patient_metric,
        "min_episodes": min_episodes,
        "rank_percentile": rank_percentile,
        "failure_threshold": failure_threshold,
        "success_threshold": success_threshold,
        "n_boot": n_boot,
        "confidence_level": confidence_level,
        "random_state": _random_state_setting(random_state),
    }
    return ErrorAnalysisReport(
        settings=settings,
        dataset_metrics=dataset_metrics,
        regime_metrics=regimes,
        failure_modes=failures,
        systematic_failures=systematic_failure_summary(
            failures, episodes=data.episodes, min_fraction=min_fraction
        ),
        cohort=cohort,
        cohort_summary=fairness_summary(cohort),
        metadata_coverage=_combined_coverage(episode_metrics, data.episodes),
        patient_summary=patients,
        patient_consistency=patient_consistency(patients),
        skipped_runs=pd.DataFrame(
            [*skipped, *episode_skips, *data.skipped_runs.to_dict("records")],
            columns=pd.Index(list(_SKIPPED_COLUMNS)),
        ),
        notes=(
            "Observed-value axes condition on the outcome; anchor axes use "
            "information available at forecast start.",
            "Intervals and flags are not adjusted for multiple comparisons.",
            "Interpolated observations cannot be told apart from measured ones.",
            "very_low and very_high include readings clamped at sensor limits.",
        ),
    )


def _combined_coverage(
    episode_metrics: pd.DataFrame, episodes: pd.DataFrame
) -> pd.DataFrame:
    """Demographic coverage over every run with ``episodes.parquet``; the
    forecast-start glucose state over runs with usable forecasts."""
    tables = [
        table
        for table in (
            metadata_coverage(
                episode_metrics,
                fields=[f for f in CANONICAL_DEMOGRAPHICS if f in episode_metrics],
            ),
            metadata_coverage(
                episodes, fields=[f for f in _ANCHOR_COLUMNS if f in episodes]
            ),
        )
        if not table.empty
    ]
    if not tables:
        return pd.DataFrame(columns=pd.Index(list(_COVERAGE_COLUMNS)))
    return pd.concat(tables, ignore_index=True)


def _summary_labels(run_dir: Path) -> dict[str, Any] | None:
    try:
        summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return summary if isinstance(summary, dict) else None
