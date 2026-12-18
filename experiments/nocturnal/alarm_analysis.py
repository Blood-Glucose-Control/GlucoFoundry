# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Classification outcomes and alarm analysis for nocturnal forecasts.

The recipe defines an event as any observed glucose value below the configured
threshold during an episode. This module compares deterministic point alarms
with alarms from episode-level probabilistic risk. Probability cutoffs are
configurable analysis policy, not clinically validated recommendations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.nocturnal._forecast_artifacts import (
    ForecastArtifactError,
    episode_metadata,
    read_forecast_run,
)
from experiments.nocturnal.significance import (
    _resolve_subgroup_fields,
    _subgroup_labels,
)
from src.evaluation.metrics import aggregate_step_risk, hypo_probabilities

log = logging.getLogger(__name__)

_DEFAULT_RISK_THRESHOLDS = (0.1, 0.25, 0.5)

_EPISODE_COLUMNS = (
    "run_id",
    "model",
    "dataset",
    "patient_id",
    "episode_id",
    "anchor",
    "indicator",
    "point_score",
    "point_alarm",
    "risk_score",
)
_OUTCOME_COLUMNS = (
    *_EPISODE_COLUMNS,
    "policy",
    "risk_threshold",
    "target_alarm_count",
    "alarm",
)
_METRIC_COLUMNS = (
    "run_id",
    "model",
    "dataset",
    "policy",
    "risk_threshold",
    "target_alarm_count",
    "n_episodes",
    "n_patients",
    "n_events",
    "n_alarms",
    "tp",
    "fp",
    "tn",
    "fn",
    "precision",
    "recall",
    "specificity",
    "false_alarm_rate",
    "false_alarm_fraction",
    "missed_event_rate",
    "false_alarms_per_100_episodes",
    "misses_per_100_episodes",
    "alarm_count_delta",
)
_RANKING_COLUMNS = (
    "run_id",
    "model",
    "dataset",
    "n_episodes",
    "n_events",
    "n_ranking_episodes",
    "n_ranking_events",
    "point_auroc",
    "point_auprc",
    "risk_auroc",
    "risk_auprc",
    "risk_minus_point_auroc",
    "risk_minus_point_auprc",
    "matched_missed_event_rate",
    "point_missed_event_rate",
    "matched_minus_point_missed_event_rate",
    "matched_alarm_count_delta",
    "interpretation",
)
_GROUP_COLUMNS = ("run_id", "model", "dataset", "policy", "risk_threshold")


@dataclass(frozen=True)
class AlarmReport:
    """Tidy episode outcomes and summaries for the requested alarm policies."""

    episodes: Any
    outcomes: Any
    metrics: Any
    subgroup_metrics: Any
    patient_metrics: Any
    ranking_comparison: Any


def load_alarm_episodes(
    run_dirs: Sequence[str | Path],
    *,
    glucose_threshold: float = 3.9,
    include_demographics: bool = True,
) -> Any:
    """Load per-episode labels, point scores, probabilistic risk, and metadata.

    ``point_score`` is the minimum forecast glucose (lower is more concerning).
    ``risk_score`` is the maximum per-step ``P(BG < glucose_threshold)`` from
    the quantile forecasts; it is missing for deterministic-only runs. Available
    demographic sidecars are joined after aligning ``episodes.parquet`` rows to
    the forecasts by ``episode_id``.
    """
    import pandas as pd

    if not np.isfinite(glucose_threshold):
        raise ValueError("glucose_threshold must be finite")

    frames: list[Any] = []
    for raw_run_dir in run_dirs:
        run_dir = Path(raw_run_dir)
        try:
            run = read_forecast_run(run_dir)
        except ForecastArtifactError as exc:
            log.warning("skipping %s: %s", run_dir, exc)
            continue

        ids, patients = run.episode_ids, run.patient_ids
        if include_demographics:
            metadata = episode_metadata(run_dir, ids, patients)
        else:
            metadata = [{} for _ in ids]

        rows: list[dict[str, Any]] = []
        for index, (point, actual, episode_id, patient_id) in enumerate(
            zip(run.predictions, run.actuals, ids, patients)
        ):
            if not np.isfinite(actual).all() or not np.isfinite(point).all():
                log.warning(
                    "skipping episode %s in %s: point forecasts and actuals must be finite",
                    episode_id,
                    run_dir,
                )
                continue
            risk_score = float("nan")
            if run.quantiles is not None:
                per_step = hypo_probabilities(
                    run.quantiles[index],
                    run.quantile_levels,
                    glucose_threshold,
                )
                risk_score = aggregate_step_risk(per_step, "max")
            # Metadata goes first so sidecar columns cannot overwrite core fields.
            row: dict[str, Any] = {
                **metadata[index],
                "run_id": run.run_id,
                "model": run.model,
                "dataset": run.dataset,
                "patient_id": patient_id,
                "episode_id": episode_id,
                "indicator": int(bool(np.any(actual < glucose_threshold))),
                "point_score": float(np.min(point)),
                "point_alarm": bool(np.any(point < glucose_threshold)),
                "risk_score": risk_score,
            }
            rows.append(row)
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        return pd.DataFrame(columns=pd.Index(list(_EPISODE_COLUMNS)))
    return pd.concat(frames, ignore_index=True)


def _validate_risk_thresholds(risk_thresholds: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in risk_thresholds)
    if not values:
        raise ValueError("risk_thresholds must contain at least one probability")
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("risk_thresholds must be finite probabilities in [0, 1]")
    if len(set(values)) != len(values):
        raise ValueError("risk_thresholds must be unique")
    return values


def _matched_risk_threshold(scores: np.ndarray, target_alarms: int) -> float:
    """Choose a score cutoff closest to the point rule's alarm count.

    Tied risk scores are never split. If two attainable counts are equally close,
    prefer the lower alarm count. Positive infinity represents a zero-alarm cutoff.
    """
    finite_scores = np.asarray(scores, dtype=np.float64)
    finite_scores = finite_scores[np.isfinite(finite_scores)]
    if target_alarms == 0 or finite_scores.size == 0:
        return float("inf")
    ordered = np.sort(finite_scores)
    candidates = np.concatenate(([np.inf], np.unique(ordered)))
    counts = ordered.size - np.searchsorted(ordered, candidates, side="left")
    # lexsort uses the last key as primary: distance, then prefer fewer alarms.
    best = np.lexsort((counts, np.abs(counts - target_alarms)))[0]
    return float(candidates[best])


def build_alarm_outcomes(
    episodes: Any,
    *,
    glucose_threshold: float = 3.9,
    risk_thresholds: Sequence[float] = _DEFAULT_RISK_THRESHOLDS,
) -> Any:
    """Classify each episode using point, fixed-risk, and matched-alarm policies."""
    import pandas as pd

    required = {
        "run_id",
        "model",
        "dataset",
        "patient_id",
        "indicator",
        "point_score",
        "risk_score",
    }
    missing = required.difference(episodes.columns)
    if missing:
        raise ValueError(f"episodes is missing required columns: {sorted(missing)}")
    if not np.isfinite(glucose_threshold):
        raise ValueError("glucose_threshold must be finite")
    cutoffs = _validate_risk_thresholds(risk_thresholds)
    if episodes.empty:
        return pd.DataFrame(columns=pd.Index(list(_OUTCOME_COLUMNS)))

    def policy_frame(
        frame: Any, policy: str, cutoff: float, target: float, alarm: Any
    ) -> Any:
        return frame.assign(
            policy=policy,
            risk_threshold=cutoff,
            target_alarm_count=target,
            alarm=np.asarray(alarm, dtype=bool),
        )

    frames = [
        policy_frame(
            episodes,
            "point_forecast",
            float("nan"),
            float("nan"),
            episodes["point_score"].to_numpy(dtype=float) < glucose_threshold,
        )
    ]
    for _, run in episodes.groupby(["run_id", "model", "dataset"], sort=True):
        risk = run["risk_score"].to_numpy(dtype=float)
        valid = np.isfinite(risk)
        if not valid.any():
            continue
        prob = run.loc[valid]
        prob_risk = risk[valid]
        for cutoff in cutoffs:
            frames.append(
                policy_frame(
                    prob,
                    "probability_fixed",
                    cutoff,
                    float("nan"),
                    prob_risk >= cutoff,
                )
            )
        point_alarm_count = int(
            (prob["point_score"].to_numpy(dtype=float) < glucose_threshold).sum()
        )
        matched_cutoff = _matched_risk_threshold(prob_risk, point_alarm_count)
        frames.append(
            policy_frame(
                prob,
                "probability_matched_point_alarms",
                matched_cutoff,
                float(point_alarm_count),
                prob_risk >= matched_cutoff,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _summarize_group(frame: Any, group_cols: Sequence[str]) -> Any:
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for key, group in frame.groupby(list(group_cols), sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        labels = group["indicator"].to_numpy(dtype=bool)
        alarms = group["alarm"].to_numpy(dtype=bool)
        tp = int(np.sum(labels & alarms))
        fp = int(np.sum(~labels & alarms))
        tn = int(np.sum(~labels & ~alarms))
        fn = int(np.sum(labels & ~alarms))
        n_events = int(labels.sum())
        n_alarms = int(alarms.sum())
        n = len(group)
        target_counts = group["target_alarm_count"].dropna().unique()
        has_run_alarm_target = tuple(group_cols) == _GROUP_COLUMNS
        target_count = (
            int(target_counts[0])
            if has_run_alarm_target and len(target_counts)
            else float("nan")
        )
        row = dict(zip(group_cols, key))
        row.update(
            {
                "n_episodes": n,
                "n_patients": int(group["patient_id"].nunique(dropna=True)),
                "n_events": n_events,
                "n_alarms": n_alarms,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": tp / n_alarms if n_alarms else float("nan"),
                "recall": tp / n_events if n_events else float("nan"),
                "specificity": tn / (tn + fp) if tn + fp else float("nan"),
                "false_alarm_rate": fp / (fp + tn) if fp + tn else float("nan"),
                "false_alarm_fraction": fp / n_alarms if n_alarms else float("nan"),
                "missed_event_rate": fn / n_events if n_events else float("nan"),
                "false_alarms_per_100_episodes": 100.0 * fp / n if n else float("nan"),
                "misses_per_100_episodes": 100.0 * fn / n if n else float("nan"),
                "target_alarm_count": target_count,
                "alarm_count_delta": n_alarms - target_count,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _ranking_scores(episodes: Any) -> Any:
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows: list[dict[str, Any]] = []
    for (run_id, model, dataset), group in episodes.groupby(
        ["run_id", "model", "dataset"], sort=True
    ):
        labels = group["indicator"].to_numpy(dtype=int)
        point_scores = -group["point_score"].to_numpy(dtype=float)
        risk_scores = group["risk_score"].to_numpy(dtype=float)
        valid_risk = np.isfinite(risk_scores)
        if valid_risk.any():
            point_scores = point_scores[valid_risk]
            ranking_labels = labels[valid_risk]
        else:
            ranking_labels = labels
        risk_labels = labels[valid_risk]
        risk_scores = risk_scores[valid_risk]

        def score_pair(scores: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
            if np.unique(targets).size != 2:
                return float("nan"), float("nan")
            return (
                float(roc_auc_score(targets, scores)),
                float(average_precision_score(targets, scores)),
            )

        point_auc, point_ap = score_pair(point_scores, ranking_labels)
        risk_auc, risk_ap = score_pair(risk_scores, risk_labels)
        rows.append(
            {
                "run_id": run_id,
                "model": model,
                "dataset": dataset,
                "n_episodes": len(group),
                "n_events": int(labels.sum()),
                "n_ranking_episodes": len(ranking_labels),
                "n_ranking_events": int(ranking_labels.sum()),
                "point_auroc": point_auc,
                "point_auprc": point_ap,
                "risk_auroc": risk_auc,
                "risk_auprc": risk_ap,
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(_RANKING_COLUMNS[:11]))


def _ranking_comparison(episodes: Any, metrics: Any) -> Any:
    import pandas as pd

    scores = _ranking_scores(episodes)
    if scores.empty:
        return pd.DataFrame(columns=pd.Index(_RANKING_COLUMNS))
    point_rows: list[dict[str, Any]] = []
    for (run_id, model, dataset), group in episodes.groupby(
        ["run_id", "model", "dataset"], sort=True
    ):
        risk = group["risk_score"].to_numpy(dtype=float)
        comparable = group.loc[np.isfinite(risk)] if np.isfinite(risk).any() else group
        events = comparable["indicator"].to_numpy(dtype=bool)
        point_alarms = comparable["point_alarm"].to_numpy(dtype=bool)
        event_count = int(events.sum())
        point_rows.append(
            {
                "run_id": run_id,
                "model": model,
                "dataset": dataset,
                "point_missed_event_rate": (
                    float(np.sum(events & ~point_alarms) / event_count)
                    if event_count
                    else float("nan")
                ),
            }
        )
    point = pd.DataFrame(point_rows)
    matched = metrics[metrics["policy"] == "probability_matched_point_alarms"][
        [
            "run_id",
            "model",
            "dataset",
            "missed_event_rate",
            "alarm_count_delta",
        ]
    ].rename(
        columns={
            "missed_event_rate": "matched_missed_event_rate",
            "alarm_count_delta": "matched_alarm_count_delta",
        }
    )
    result = scores.merge(point, on=["run_id", "model", "dataset"], how="left")
    result = result.merge(matched, on=["run_id", "model", "dataset"], how="left")
    result["matched_minus_point_missed_event_rate"] = (
        result["matched_missed_event_rate"] - result["point_missed_event_rate"]
    )
    result["risk_minus_point_auroc"] = result["risk_auroc"] - result["point_auroc"]
    result["risk_minus_point_auprc"] = result["risk_auprc"] - result["point_auprc"]

    def interpretation(row: Any) -> str:
        ranking_deltas = (
            row["risk_minus_point_auroc"],
            row["risk_minus_point_auprc"],
        )
        miss_delta = row["matched_minus_point_missed_event_rate"]
        if not all(np.isfinite(value) for value in (*ranking_deltas, miss_delta)):
            return "Insufficient class or alarm data for a ranking-versus-misses comparison."
        auroc_delta, auprc_delta = ranking_deltas
        if auroc_delta * auprc_delta < 0.0:
            return "AUROC and AUPRC disagree; compare both with the matched-alarm miss rate."
        if (
            auroc_delta >= 0.0
            and auprc_delta >= 0.0
            and (auroc_delta > 0.0 or auprc_delta > 0.0)
        ):
            if miss_delta < 0.0:
                return "Ranking metrics do not decline and the matched-alarm miss rate falls."
            if miss_delta > 0.0:
                return "Ranking metrics do not decline, but the matched-alarm miss rate rises."
            return "Ranking metrics do not decline, but the matched-alarm miss rate is unchanged."
        if miss_delta < 0.0:
            return "The matched-alarm miss rate falls without a gain in both ranking metrics."
        if miss_delta > 0.0:
            return (
                "Neither ranking metric improves and the matched-alarm miss rate rises."
            )
        return "Neither ranking metric improves and the matched-alarm miss rate is unchanged."

    result["interpretation"] = result.apply(interpretation, axis=1)
    return result.reindex(columns=list(_RANKING_COLUMNS))


def analyze_alarms(
    run_dirs: Sequence[str | Path],
    *,
    glucose_threshold: float = 3.9,
    risk_thresholds: Sequence[float] = _DEFAULT_RISK_THRESHOLDS,
    include_demographics: bool = True,
    group_cols: Sequence[str] | None = None,
    bins: Mapping[str, Sequence[float]] | None = None,
) -> AlarmReport:
    """Build per-episode, aggregate, subgroup, and patient alarm reports.

    Fixed probability cutoffs default to 0.1, 0.25, and 0.5 as an exploratory
    grid; callers can provide another finite set in ``[0, 1]``. The matched policy
    selects a cutoff using forecast scores only, targeting the point forecast's
    alarm count for that run. It does not use event labels to select the cutoff.

    Subgroups use canonical demographic fields (all available ones by default,
    or ``group_cols``). Continuous fields are binned with their default edges or
    ``bins`` overrides; continuous fields without edges are skipped by default.
    """
    import pandas as pd

    episodes = load_alarm_episodes(
        run_dirs,
        glucose_threshold=glucose_threshold,
        include_demographics=include_demographics,
    )
    outcomes = build_alarm_outcomes(
        episodes,
        glucose_threshold=glucose_threshold,
        risk_thresholds=risk_thresholds,
    )
    base_group_cols = list(_GROUP_COLUMNS)
    if outcomes.empty:
        empty_metrics = pd.DataFrame(columns=pd.Index(_METRIC_COLUMNS))
        return AlarmReport(
            episodes=episodes,
            outcomes=outcomes,
            metrics=empty_metrics,
            subgroup_metrics=pd.DataFrame(),
            patient_metrics=pd.DataFrame(),
            ranking_comparison=pd.DataFrame(columns=pd.Index(_RANKING_COLUMNS)),
        )

    metrics = _summarize_group(outcomes, base_group_cols).reindex(
        columns=list(_METRIC_COLUMNS)
    )
    subgroup_fields = _resolve_subgroup_fields(episodes, group_cols, bins)
    subgroup_frames = []
    for name, spec in subgroup_fields.items():
        subgroup = outcomes.copy()
        subgroup["subgroup"] = _subgroup_labels(subgroup[name], spec).fillna(
            "<missing>"
        )
        summary = _summarize_group(subgroup, [*base_group_cols, "subgroup"])
        summary.insert(0, "field", name)
        subgroup_frames.append(summary)
    subgroup_metrics = (
        pd.concat(subgroup_frames, ignore_index=True)
        if subgroup_frames
        else pd.DataFrame()
    )

    patient_metrics = _summarize_group(outcomes, [*base_group_cols, "patient_id"])
    ranking_comparison = _ranking_comparison(episodes, metrics)
    return AlarmReport(
        episodes=episodes,
        outcomes=outcomes,
        metrics=metrics,
        subgroup_metrics=subgroup_metrics,
        patient_metrics=patient_metrics,
        ranking_comparison=ranking_comparison,
    )
