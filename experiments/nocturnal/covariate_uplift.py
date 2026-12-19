# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Covariate uplift for the nocturnal recipe (#179).

Compares each model's covariate runs (``iob``, ``iob_cob``, ...) with its
glucose-only run on the **same** episodes, per dataset and training regime, and
reports the uplift ``glucose - covariate`` with patient-clustered bootstrap CIs.
For error metrics a positive uplift means the covariates help.

Policy:

- Arms are matched on ``(model, regime, dataset)``; the regime (zero-shot or
  trained) is part of the key, because in-context and learned use of
  covariates are different estimands.
- Episodes are paired on ``(patient_id, anchor)``. Arms evaluated on different
  episode sets are not inner-joined: the pair is skipped with the counts, so a
  mismatch is visible. Run every arm with the same ``--episode-context-length``.
  Arms with different forecast lengths are skipped too.
- A run's arm and covariates are the ones the model was configured with
  (``input_set`` and ``configured_covariates``), not the subset the data
  happened to contain. A covariate arm enters only when at least
  ``min_covariate_coverage`` of the paired episodes had every configured
  covariate observed in the model context (``covariates_present`` in
  ``episodes.parquet``). Datasets without the data (for example Brown 2019 has
  no COB) are listed in ``skipped`` as ``low_coverage`` instead.
- Runs without a recorded ``input_set`` (from before covariate accounting)
  can't be placed in an arm and are skipped, as are runs whose model expected
  covariates the run did not pass (``input_set`` ``mismatch``).

Step-weighted MAE and RMSE come from ``forecasts.npz`` (each valid forecast
step counts once); any per-episode metric in ``episodes.parquet`` (e.g.
``wql``) can be added as an episode-mean comparison. Glucose-only arms are
also ranked across datasets per regime with a critical-difference test.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from experiments.nocturnal._forecast_artifacts import (
    ForecastArtifactError,
    episode_metadata,
    read_forecast_run,
)
from src.evaluation.stats import (
    CriticalDifferenceResult,
    critical_difference,
    paired_cluster_bootstrap,
    paired_cluster_ratio_bootstrap,
)

log = logging.getLogger(__name__)

GLUCOSE = "glucose"
#: ``input_set`` of a run whose model expected covariates it was not given
#: (see ``experiments.nocturnal.covariates.MISMATCH_INPUT_SET``).
MISMATCH = "mismatch"
DEFAULT_MIN_COVARIATE_COVERAGE = 0.8
STEP_METRICS = ("mae", "rmse")

_ARM_KEYS = ("model", "regime", "dataset")
_UPLIFT_COLUMNS = (
    "model",
    "regime",
    "dataset",
    "input_set",
    "covariates",
    "metric",
    "weighting",
    "n_paired",
    "n_patients",
    "coverage",
    "glucose",
    "covariate",
    "uplift",
    "ci_low",
    "ci_high",
    "p_value",
    "significant",
)
_SKIPPED_COLUMNS = (
    "model",
    "regime",
    "dataset",
    "input_set",
    "run_id",
    "reason",
    "detail",
)


@dataclass(frozen=True)
class ArmRun:
    """One evaluation run reduced to per-episode error sums.

    ``episodes`` has one row per evaluated episode (at least one valid step):
    ``patient_id``, ``anchor``, ``n_valid_steps``, ``sum_abs_err``,
    ``sum_sq_err``, ``covariates_present`` (or missing) and any requested
    per-episode metrics. ``covariates`` are the ones the model was configured
    with; ``horizon`` is the forecast length in steps.
    """

    run_id: str
    model: str
    regime: str
    dataset: str
    input_set: str
    covariates: tuple[str, ...]
    episodes: pd.DataFrame
    horizon: int = 0


@dataclass(frozen=True)
class UpliftReport:
    """Tables produced by :func:`covariate_uplift`."""

    settings: dict[str, Any]
    uplift: pd.DataFrame
    skipped: pd.DataFrame
    glucose_means: pd.DataFrame
    glucose_ranking: dict[str, CriticalDifferenceResult] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def _regime(summary: dict[str, Any]) -> str:
    mode = str(summary.get("mode") or "").lower().replace("-", "").replace("_", "")
    if mode == "zeroshot" or (not mode and not summary.get("checkpoint")):
        return "zero_shot"
    return "trained"


def _skip(
    skipped: list[dict[str, Any]],
    reason: str,
    *,
    run_id: str = "",
    detail: str = "",
    **keys: Any,
) -> None:
    row = {k: keys.get(k, "") for k in ("model", "regime", "dataset", "input_set")}
    skipped.append({**row, "run_id": run_id, "reason": reason, "detail": detail})


def load_arm_runs(
    run_dirs: Sequence[str | Path],
    *,
    episode_metrics: Sequence[str] = (),
) -> tuple[list[ArmRun], list[dict[str, Any]]]:
    """Read runs into :class:`ArmRun` objects; unusable runs go to the skip list."""
    runs: list[ArmRun] = []
    skipped: list[dict[str, Any]] = []
    extra = ("covariates_present", *episode_metrics)
    for run_dir in map(Path, run_dirs):
        try:
            run = read_forecast_run(run_dir, load_quantiles=False)
        except ForecastArtifactError as exc:
            _skip(skipped, exc.reason, run_id=str(run_dir.resolve()), detail=str(exc))
            continue
        summary = run.summary
        model = str(summary.get("model"))
        regime = _regime(summary)
        input_set = summary.get("input_set")
        keys = {"model": model, "regime": regime, "dataset": run.dataset}
        if not input_set:
            _skip(
                skipped,
                "no_input_set",
                run_id=run.run_id,
                detail="run predates covariate accounting",
                **keys,
            )
            continue
        if input_set == MISMATCH:
            _skip(
                skipped,
                "covariate_mismatch",
                run_id=run.run_id,
                detail="; ".join(summary.get("covariate_problems") or ())
                or "the model expected covariates the run did not pass",
                input_set=input_set,
                **keys,
            )
            continue
        covariates = _arm_covariates(summary)

        valid = np.isfinite(run.predictions) & np.isfinite(run.actuals)
        if not valid.any():
            _skip(
                skipped,
                "no_finite_steps",
                run_id=run.run_id,
                detail="no forecast step has both a finite prediction and actual",
                input_set=input_set,
                **keys,
            )
            continue
        errors = np.where(valid, run.predictions - run.actuals, 0.0)
        metadata = pd.DataFrame(
            episode_metadata(
                run_dir, run.episode_ids, run.patient_ids, extra_columns=extra
            )
        )
        if "anchor" not in metadata.columns or metadata["anchor"].isna().any():
            _skip(
                skipped,
                "missing_anchors",
                run_id=run.run_id,
                detail="episodes.parquet does not align with forecasts.npz",
                input_set=input_set,
                **keys,
            )
            continue
        episodes = pd.DataFrame(
            {
                "patient_id": run.patient_ids,
                "anchor": metadata["anchor"].astype(str).to_numpy(),
                "n_valid_steps": valid.sum(axis=1),
                "sum_abs_err": np.abs(errors).sum(axis=1),
                "sum_sq_err": np.square(errors).sum(axis=1),
            }
        )
        for column in extra:
            if column in metadata.columns:
                episodes[column] = metadata[column].to_numpy()
        evaluated = episodes["n_valid_steps"].to_numpy() > 0
        episodes = pd.DataFrame(episodes.loc[evaluated]).reset_index(drop=True)
        runs.append(
            ArmRun(
                run_id=run.run_id,
                input_set=str(input_set),
                covariates=covariates,
                episodes=episodes,
                horizon=int(run.predictions.shape[1]),
                **keys,
            )
        )
    return runs, skipped


def _arm_covariates(summary: dict[str, Any]) -> tuple[str, ...]:
    """Covariates the run's model was configured with.

    Runs recorded before ``configured_covariates`` existed fall back to the
    requested covariates, then to the effective ones.
    """
    for key in ("configured_covariates", "requested_covariates"):
        if summary.get(key) is not None:
            return tuple(str(c) for c in summary[key])
    return tuple(str(c) for c in summary.get("effective_covariates") or ())


def covariate_coverage(episodes: pd.DataFrame, covariates: Sequence[str]) -> float:
    """Share of episodes whose context had every covariate in *covariates*.

    Returns ``nan`` when ``covariates_present`` was not recorded.
    """
    if "covariates_present" not in episodes.columns or episodes.empty:
        return float("nan")
    required = set(covariates)

    def has_all(value: Any) -> bool:
        if not isinstance(value, str):
            return False
        present = {part.strip() for part in value.split(",") if part.strip()}
        return required.issubset(present)

    flags = [has_all(value) for value in episodes["covariates_present"].tolist()]
    return float(np.mean(flags))


def _as_float_array(values: Any) -> np.ndarray:
    """Numeric values as floats; anything non-numeric becomes ``nan``."""
    return np.asarray(pd.to_numeric(pd.Series(values), errors="coerce"), dtype=float)


def _keys(episodes: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(pd.DataFrame(episodes[["patient_id", "anchor"]]))


def _paired(glucose: pd.DataFrame, covariate: pd.DataFrame) -> pd.DataFrame:
    return glucose.merge(
        covariate,
        on=["patient_id", "anchor"],
        suffixes=("_glucose", "_covariate"),
        validate="one_to_one",
    )


def _step_rows(
    paired: pd.DataFrame,
    *,
    n_boot: int,
    confidence_level: float,
    random_state: int | None,
) -> list[dict[str, Any]]:
    rows = []
    clusters = paired["patient_id"].to_numpy()
    for metric in STEP_METRICS:
        column = "sum_abs_err" if metric == "mae" else "sum_sq_err"
        transform = np.sqrt if metric == "rmse" else None
        num_g = paired[f"{column}_glucose"].to_numpy(dtype=float)
        den_g = paired["n_valid_steps_glucose"].to_numpy(dtype=float)
        num_c = paired[f"{column}_covariate"].to_numpy(dtype=float)
        den_c = paired["n_valid_steps_covariate"].to_numpy(dtype=float)
        result = paired_cluster_ratio_bootstrap(
            num_g,
            den_g,
            num_c,
            den_c,
            clusters,
            transform=transform,
            n_boot=n_boot,
            confidence_level=confidence_level,
            random_state=random_state,
        )

        def pooled(num: np.ndarray, den: np.ndarray) -> float:
            value = float(num.sum() / den.sum())
            return float(np.sqrt(value)) if metric == "rmse" else value

        rows.append(
            {
                "metric": metric,
                "weighting": "step",
                "glucose": pooled(num_g, den_g),
                "covariate": pooled(num_c, den_c),
                "uplift": result.delta,
                "ci_low": result.ci_low,
                "ci_high": result.ci_high,
                "p_value": result.p_value,
                "significant": result.significant,
            }
        )
    return rows


def _episode_rows(
    paired: pd.DataFrame,
    metrics: Sequence[str],
    *,
    n_boot: int,
    confidence_level: float,
    random_state: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows, missing = [], []
    for metric in metrics:
        columns = (f"{metric}_glucose", f"{metric}_covariate")
        if not set(columns).issubset(paired.columns):
            missing.append(metric)
            continue
        a = _as_float_array(paired[columns[0]])
        b = _as_float_array(paired[columns[1]])
        finite = np.isfinite(a) & np.isfinite(b)
        clusters = paired["patient_id"].to_numpy()[finite]
        if len(set(clusters.tolist())) < 2:
            missing.append(metric)
            continue
        result = paired_cluster_bootstrap(
            a[finite],
            b[finite],
            clusters,
            n_boot=n_boot,
            confidence_level=confidence_level,
            random_state=random_state,
        )
        rows.append(
            {
                "metric": metric,
                "weighting": "episode",
                # Episodes missing this metric are left out of it only.
                "n_paired": int(finite.sum()),
                "n_patients": len(set(clusters.tolist())),
                "glucose": float(np.mean(a[finite])),
                "covariate": float(np.mean(b[finite])),
                "uplift": result.delta,
                "ci_low": result.ci_low,
                "ci_high": result.ci_high,
                "p_value": result.p_value,
                "significant": result.significant,
            }
        )
    return rows, missing


def _group_arms(
    runs: Sequence[ArmRun], skipped: list[dict[str, Any]]
) -> dict[tuple[str, str, str], dict[str, ArmRun]]:
    by_arm: dict[tuple[str, str, str, str], list[ArmRun]] = {}
    for run in runs:
        by_arm.setdefault(
            (run.model, run.regime, run.dataset, run.input_set), []
        ).append(run)
    groups: dict[tuple[str, str, str], dict[str, ArmRun]] = {}
    for (model, regime, dataset, input_set), members in sorted(by_arm.items()):
        if len(members) > 1:
            for run in members:
                _skip(
                    skipped,
                    "duplicate_runs",
                    run_id=run.run_id,
                    detail=f"{len(members)} runs for this arm",
                    model=model,
                    regime=regime,
                    dataset=dataset,
                    input_set=input_set,
                )
            continue
        groups.setdefault((model, regime, dataset), {})[input_set] = members[0]
    return groups


def covariate_uplift(
    run_dirs: Sequence[str | Path],
    *,
    episode_metrics: Sequence[str] = (),
    min_covariate_coverage: float = DEFAULT_MIN_COVARIATE_COVERAGE,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | None = 0,
    alpha: float = 0.05,
) -> UpliftReport:
    """Paired covariate-vs-glucose uplift per (model, regime, dataset).

    Args:
        run_dirs: Nocturnal evaluation run directories (all arms, all models).
        episode_metrics: Per-episode columns of ``episodes.parquet`` to compare
            as episode means, in addition to step-weighted MAE and RMSE.
        min_covariate_coverage: Coverage gate for covariate arms, in ``[0, 1]``.
        n_boot: Bootstrap replicates.
        confidence_level: Two-sided CI level.
        random_state: Seed for the bootstrap.
        alpha: Significance level for the glucose-only critical difference.

    Returns:
        An :class:`UpliftReport`. Pairs and runs left out are in ``skipped``
        with a reason; nothing is silently dropped.
    """
    if not 0.0 <= min_covariate_coverage <= 1.0:
        raise ValueError("min_covariate_coverage must be in [0, 1]")
    runs, skipped = load_arm_runs(run_dirs, episode_metrics=episode_metrics)
    groups = _group_arms(runs, skipped)
    rows: list[dict[str, Any]] = []
    notes: list[str] = []

    for (model, regime, dataset), arms in groups.items():
        keys = {"model": model, "regime": regime, "dataset": dataset}
        glucose = arms.get(GLUCOSE)
        for input_set, arm in sorted(arms.items()):
            if input_set == GLUCOSE:
                continue
            arm_keys = {**keys, "input_set": input_set}
            if glucose is None:
                _skip(skipped, "no_glucose_arm", run_id=arm.run_id, **arm_keys)
                continue
            if not arm.covariates:
                _skip(
                    skipped,
                    "no_covariates",
                    run_id=arm.run_id,
                    **arm_keys,
                )
                continue
            if arm.horizon != glucose.horizon:
                _skip(
                    skipped,
                    "horizon_mismatch",
                    run_id=arm.run_id,
                    detail=(
                        f"glucose arm forecasts {glucose.horizon} steps, covariate "
                        f"arm {arm.horizon}; use one --forecast-length"
                    ),
                    **arm_keys,
                )
                continue
            g_keys, c_keys = _keys(glucose.episodes), _keys(arm.episodes)
            if g_keys.has_duplicates or c_keys.has_duplicates:
                _skip(
                    skipped,
                    "duplicate_episodes",
                    run_id=arm.run_id,
                    detail="an arm has repeated (patient_id, anchor) episodes",
                    **arm_keys,
                )
                continue
            if set(g_keys) != set(c_keys):
                only_g = len(set(g_keys) - set(c_keys))
                only_c = len(set(c_keys) - set(g_keys))
                _skip(
                    skipped,
                    "episode_mismatch",
                    run_id=arm.run_id,
                    detail=(
                        f"{only_g} episodes only in the glucose arm, {only_c} only "
                        "in the covariate arm; use one --episode-context-length"
                    ),
                    **arm_keys,
                )
                continue
            paired = _paired(glucose.episodes, arm.episodes)
            coverage = covariate_coverage(arm.episodes, arm.covariates)
            if not np.isfinite(coverage):
                _skip(
                    skipped,
                    "no_coverage_record",
                    run_id=arm.run_id,
                    detail="episodes.parquet lacks covariates_present",
                    **arm_keys,
                )
                continue
            if coverage < min_covariate_coverage:
                _skip(
                    skipped,
                    "low_coverage",
                    run_id=arm.run_id,
                    detail=(
                        f"coverage {coverage:.3f} < {min_covariate_coverage} for "
                        f"{', '.join(arm.covariates)}"
                    ),
                    **arm_keys,
                )
                continue
            n_patients = len(set(paired["patient_id"].tolist()))
            if n_patients < 2:
                _skip(
                    skipped,
                    "too_few_patients",
                    run_id=arm.run_id,
                    detail=f"{n_patients} patient(s)",
                    **arm_keys,
                )
                continue
            metric_rows = _step_rows(
                paired,
                n_boot=n_boot,
                confidence_level=confidence_level,
                random_state=random_state,
            )
            episode_rows, missing = _episode_rows(
                paired,
                episode_metrics,
                n_boot=n_boot,
                confidence_level=confidence_level,
                random_state=random_state,
            )
            metric_rows += episode_rows
            if missing:
                notes.append(
                    f"{model}/{regime}/{dataset}/{input_set}: no paired per-episode "
                    f"{', '.join(missing)}"
                )
            base = {
                **arm_keys,
                "covariates": ",".join(arm.covariates),
                "n_paired": len(paired),
                "n_patients": int(n_patients),
                "coverage": coverage,
            }
            rows.extend({**base, **row} for row in metric_rows)

    glucose_means, ranking, ranking_notes = glucose_rankings(
        [arms[GLUCOSE] for arms in groups.values() if GLUCOSE in arms], alpha=alpha
    )
    notes.extend(ranking_notes)
    return UpliftReport(
        settings={
            "episode_metrics": list(episode_metrics),
            "min_covariate_coverage": min_covariate_coverage,
            "n_boot": n_boot,
            "confidence_level": confidence_level,
            "random_state": random_state,
            "alpha": alpha,
            "uplift": "glucose - covariate (positive = covariates reduce error)",
        },
        uplift=pd.DataFrame(rows, columns=pd.Index(_UPLIFT_COLUMNS)),
        skipped=pd.DataFrame(skipped, columns=pd.Index(_SKIPPED_COLUMNS)),
        glucose_means=glucose_means,
        glucose_ranking=ranking,
        notes=tuple(notes),
    )


def _unmatched_datasets(arms: Sequence[ArmRun]) -> list[str]:
    """Datasets on which *arms* did not all score the same episodes and horizon."""
    scored: dict[str, set[tuple[int, frozenset[Any]]]] = {}
    for arm in arms:
        scored.setdefault(arm.dataset, set()).add(
            (arm.horizon, frozenset(_keys(arm.episodes)))
        )
    return sorted(dataset for dataset, sets in scored.items() if len(sets) > 1)


def glucose_rankings(
    glucose_arms: Sequence[ArmRun], *, alpha: float = 0.05
) -> tuple[pd.DataFrame, dict[str, CriticalDifferenceResult], list[str]]:
    """Step-weighted MAE of glucose-only arms, and a per-regime CD ranking.

    The ranking needs every model on every dataset, at least two datasets, at
    least three models, and the same episodes and horizon for every model on a
    dataset; otherwise the regime is reported in the notes and left unranked.
    """
    means = pd.DataFrame(
        [
            {
                "regime": arm.regime,
                "dataset": arm.dataset,
                "model": arm.model,
                "mae": float(
                    arm.episodes["sum_abs_err"].sum()
                    / arm.episodes["n_valid_steps"].sum()
                ),
                "n_episodes": len(arm.episodes),
            }
            for arm in glucose_arms
        ],
        columns=pd.Index(["regime", "dataset", "model", "mae", "n_episodes"]),
    )
    ranking: dict[str, CriticalDifferenceResult] = {}
    notes: list[str] = []
    for regime, sub in means.groupby("regime", sort=True):
        wide = sub.pivot(index="dataset", columns="model", values="mae")
        if bool(wide.isna().to_numpy().any()):
            notes.append(
                f"{regime}: glucose-only ranking skipped, not every model ran on "
                "every dataset"
            )
            continue
        if wide.shape[0] < 2 or wide.shape[1] < 3:
            notes.append(
                f"{regime}: glucose-only ranking needs >= 2 datasets and >= 3 models"
            )
            continue
        unmatched = _unmatched_datasets(
            [arm for arm in glucose_arms if arm.regime == regime]
        )
        if unmatched:
            notes.append(
                f"{regime}: glucose-only ranking skipped, models scored different "
                f"episodes or horizons on {', '.join(unmatched)}"
            )
            continue
        ranking[str(regime)] = critical_difference(
            wide, higher_is_better=False, alpha=alpha
        )
    return means, ranking, notes


def write_report(report: UpliftReport, output_dir: str | Path) -> list[Path]:
    """Write the report's tables as CSV plus a JSON settings/notes file."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in (
        ("uplift", report.uplift),
        ("skipped", report.skipped),
        ("glucose_means", report.glucose_means),
    ):
        path = out / f"{name}.csv"
        table.to_csv(path, index=False)
        written.append(path)
    for regime, result in report.glucose_ranking.items():
        path = out / f"glucose_ranking_{regime}.csv"
        ranks = pd.Series(result.average_ranks, name="average_rank")
        ranks.rename_axis("model").reset_index().to_csv(path, index=False)
        written.append(path)
    meta = out / "uplift_report.json"
    meta.write_text(
        json.dumps(
            {
                "settings": report.settings,
                "notes": list(report.notes),
                "glucose_ranking": {
                    regime: {
                        "friedman_p_value": result.friedman_p_value,
                        "critical_difference": result.critical_difference,
                    }
                    for regime, result in report.glucose_ranking.items()
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    written.append(meta)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--episode-metric",
        action="append",
        default=[],
        help="Per-episode metric from episodes.parquet to compare (repeatable).",
    )
    parser.add_argument(
        "--min-covariate-coverage",
        type=float,
        default=DEFAULT_MIN_COVARIATE_COVERAGE,
    )
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    report = covariate_uplift(
        args.run_dirs,
        episode_metrics=args.episode_metric,
        min_covariate_coverage=args.min_covariate_coverage,
        n_boot=args.n_boot,
        random_state=args.seed,
    )
    for path in write_report(report, args.output_dir):
        print(f"wrote {path}")
    for note in report.notes:
        print(f"note: {note}")
    if not report.skipped.empty:
        print(report.skipped.groupby("reason").size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
