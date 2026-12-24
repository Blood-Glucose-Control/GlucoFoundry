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

The episode reader can attach demographic snapshots, and :func:`subgroup_report`
turns them into per-subgroup estimates and reference comparisons. Subgroups come
from the canonical demographic fields; the caller chooses the reference groups.
:func:`fairness_summary` rolls those comparisons up to where performance differs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from experiments.nocturnal.covariates import run_model_label
from src.data.demographics import (
    CANONICAL_DEMOGRAPHICS,
    DemographicField,
    FieldKind,
    get_field,
)
from src.evaluation.stats import (
    CriticalDifferenceResult,
    cluster_bootstrap,
    critical_difference,
    paired_cluster_bootstrap,
    stratified_metrics,
    subgroup_comparison,
)

if TYPE_CHECKING:
    import pandas as pd

log = logging.getLogger(__name__)

_SUMMARY_FILENAME = "results_summary.json"
_EPISODES_FILENAME = "episodes.parquet"
_DEMOGRAPHICS_FILENAME = "demographics.parquet"
_EPISODE_KEYS = ("patient_id", "anchor")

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
_SUBGROUP_COLUMNS = (
    "dataset",
    "model",
    "field",
    "group",
    "n",
    "n_patients",
    "estimate",
    "ci_low",
    "ci_high",
)
_SUBGROUP_COMPARISON_COLUMNS = (
    "dataset",
    "model",
    "field",
    "group",
    "reference",
    "n_group",
    "n_reference",
    "n_patients_group",
    "n_patients_reference",
    "delta",
    "ci_low",
    "ci_high",
    "p_value",
    "significant",
)
_GROUP_COLUMN = "_subgroup"
_FAIRNESS_COLUMNS = (
    "dataset",
    "model",
    "field",
    "reference",
    "n_compared",
    "n_differ",
    "n_worse",
    "worst_group",
    "worst_delta",
    "worst_ci_low",
    "worst_ci_high",
)


def _check_bootstrap_args(n_boot: int, confidence_level: float) -> None:
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")


def _join_episode_demographics(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    import pandas as pd

    demographics = pd.read_parquet(path)
    keys = list(_EPISODE_KEYS)
    if missing := set(keys).difference(demographics.columns):
        raise ValueError(f"missing join columns {sorted(missing)}")
    if (
        frame[keys].isna().to_numpy().any()
        or demographics[keys].isna().to_numpy().any()
    ):
        raise ValueError("episode join keys must not be null")
    return frame.merge(
        demographics, on=keys, how="left", validate="one_to_one", suffixes=(None, None)
    )


def load_episode_metrics(
    run_dirs: Sequence[str | Path],
    *,
    metric: str = "rmse",
    include_demographics: bool = False,
) -> pd.DataFrame:
    """Load a tidy per-episode table across run directories.

    Each run directory is expected to hold ``results_summary.json`` (providing the
    ``model`` and ``dataset`` labels) and ``episodes.parquet`` (one row per episode
    with ``patient_id``, ``anchor`` and scalar metrics). Runs missing either file,
    the labels, or ``metric`` are skipped with a warning so one bad run never
    breaks the analysis.

    With ``include_demographics=True``, each run's optional
    ``demographics.parquet`` is left-joined one-to-one on ``(patient_id, anchor)``.
    Missing sidecars or unmatched episodes leave demographic values missing.
    Runs with an invalid sidecar or non-unique or null join keys are skipped
    with a warning.

    Returns:
        A pandas DataFrame with columns ``model``, ``dataset``, ``patient_id``,
        ``anchor`` and the metric column (e.g. ``rmse``), plus any requested
        demographic columns available across the runs.
    """
    frame, _ = _load_episode_metrics_with_skips(
        run_dirs, metric=metric, include_demographics=include_demographics
    )
    return frame


def _load_episode_metrics_with_skips(
    run_dirs: Sequence[str | Path],
    *,
    metric: str,
    include_demographics: bool,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """:func:`load_episode_metrics` plus ``{"run_id", "reason"}`` per skipped run."""
    import pandas as pd

    columns = [*_EPISODE_KEYS, metric]
    required = set(columns)
    frames: list[pd.DataFrame] = []
    skipped: list[dict[str, str]] = []

    def skip(run_dir: Path, reason: str) -> None:
        skipped.append({"run_id": str(run_dir.resolve()), "reason": reason})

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
            skip(run_dir, "missing_episode_artifacts")
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            episodes = pd.read_parquet(episodes_path)
        except (OSError, ValueError) as exc:
            # Malformed JSON / unreadable or corrupt parquet: skip this run so one
            # bad artifact never aborts the whole load. (JSONDecodeError and
            # pyarrow's ArrowInvalid both subclass ValueError.)
            log.warning("skipping %s: could not read artifacts (%s)", run_dir, exc)
            skip(run_dir, "unreadable_episode_artifacts")
            continue
        if not isinstance(summary, dict):
            log.warning(
                "skipping %s: results_summary.json is not a JSON object", run_dir
            )
            skip(run_dir, "invalid_summary")
            continue
        model, dataset = run_model_label(summary), summary.get("dataset")
        if summary.get("model") is None or dataset is None:
            log.warning(
                "skipping %s: results_summary.json lacks model or dataset", run_dir
            )
            skip(run_dir, "missing_labels")
            continue
        if model is None:
            # run_model_label has no label for a run without input_set. Same
            # reason as read_forecast_run gives for it.
            log.warning(
                "skipping %s: results_summary.json has no input_set (the run is "
                "from before covariate accounting; re-run the evaluation)",
                run_dir,
            )
            skip(run_dir, "no_input_set")
            continue
        if not required.issubset(episodes.columns):
            log.warning(
                "skipping %s: episodes.parquet missing columns %s",
                run_dir,
                sorted(required - set(episodes.columns)),
            )
            skip(run_dir, "missing_episode_columns")
            continue
        frame = pd.DataFrame(episodes[columns]).copy()
        frame.insert(0, "dataset", str(dataset))
        frame.insert(0, "model", str(model))
        if include_demographics:
            sidecar_path = run_dir / _DEMOGRAPHICS_FILENAME
            if sidecar_path.is_file():
                try:
                    frame = _join_episode_demographics(frame, sidecar_path)
                except (OSError, TypeError, ValueError) as exc:
                    log.warning(
                        "skipping %s: could not join %s (%s)",
                        run_dir,
                        _DEMOGRAPHICS_FILENAME,
                        exc,
                    )
                    skip(run_dir, "invalid_demographics")
                    continue
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=pd.Index(["model", "dataset", *columns])), skipped
    return pd.concat(frames, ignore_index=True), skipped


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


@dataclass(frozen=True)
class SubgroupReport:
    """Tables produced by :func:`subgroup_report`.

    Attributes:
        estimates: One row per (dataset, model, field, group) with the episode and
            distinct-patient counts, the mean metric and its clustered CI.
        comparisons: One row per group compared against its field's reference
            group. ``delta`` is ``mean(group) - mean(reference)``.
    """

    estimates: pd.DataFrame
    comparisons: pd.DataFrame


def _format_edge(edge: float) -> str:
    # repr round-trips, so distinct edges can never share a label (``:g`` keeps
    # only six significant digits and would merge close edges).
    text = repr(float(edge))
    return text[:-2] if text.endswith(".0") else text


def _bin_labels(edges: Sequence[float]) -> list[str]:
    return [
        f"[{_format_edge(lo)}, {_format_edge(hi)})"
        for lo, hi in zip(edges[:-1], edges[1:])
    ]


def _resolve_subgroup_fields(
    episodes: pd.DataFrame,
    group_cols: Sequence[str] | None,
    bins: Mapping[str, Sequence[float]] | None,
) -> dict[str, DemographicField]:
    """Map each field to analyse to its canonical spec, with bin overrides applied."""
    overrides = dict(bins or {})
    if group_cols is None:
        names = [name for name in CANONICAL_DEMOGRAPHICS if name in episodes.columns]
    else:
        names = list(dict.fromkeys(group_cols))
        absent = [name for name in names if name not in episodes.columns]
        if absent:
            raise ValueError(f"group_cols not found in episodes: {absent}")
    unused = sorted(set(overrides) - set(names))
    if unused:
        raise ValueError(f"bins given for fields that are not analysed: {unused}")

    fields: dict[str, DemographicField] = {}
    for name in names:
        try:
            spec = get_field(name)
        except KeyError as exc:
            raise ValueError(exc.args[0]) from None
        if name in overrides:
            # Re-validates the edges (ascending, at least two, continuous only).
            spec = replace(spec, bins=tuple(float(e) for e in overrides[name]))
        if spec.kind is FieldKind.CONTINUOUS and spec.bins is None:
            if group_cols is not None:
                raise ValueError(
                    f"continuous field {name!r} has no default bins; "
                    f"pass bin edges as bins={{{name!r}: [...]}}"
                )
            continue
        fields[name] = spec
    return fields


def _subgroup_labels(values: pd.Series, spec: DemographicField) -> pd.Series:
    """Group label per row; missing and out-of-range values become ``<NA>``."""
    import pandas as pd

    if spec.kind is FieldKind.CONTINUOUS and spec.bins is not None:
        edges = list(spec.bins)
        labels = _bin_labels(edges)
        numeric = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
        present = ~np.isnan(numeric)
        # Half-open bins [lo, hi): the lower edge belongs to the band it starts.
        position = np.searchsorted(np.asarray(edges, dtype=float), numeric, "right") - 1
        inside = present & (position >= 0) & (position < len(labels))
        outside = int((present & ~inside).sum())
        if outside:
            log.warning(
                "%s: %d value(s) fall outside bin edges %s and are excluded",
                spec.name,
                outside,
                edges,
            )
        assigned = [labels[i] if ok else None for i, ok in zip(position, inside)]
        return pd.Series(assigned, index=values.index, dtype="string")
    return values.astype("string")


def subgroup_report(
    episodes: Any,
    *,
    metric: str = "rmse",
    group_cols: Sequence[str] | None = None,
    references: Mapping[str, Any] | None = None,
    bins: Mapping[str, Sequence[float]] | None = None,
    n_boot: int = 10000,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> SubgroupReport:
    """Per-subgroup error estimates and reference comparisons (cluster = patient).

    ``episodes`` is the tidy table from :func:`load_episode_metrics` with
    ``include_demographics=True``. Each canonical demographic field present in the
    table (or those named in ``group_cols``) is analysed separately for every
    (dataset, model). Categorical fields group on their value. Continuous fields
    are binned with the canonical default edges, or with ``bins[field]``; bins are
    half-open ``[lo, hi)``, so an age of 18.0 starts the ``[18, 40)`` band.
    Rows with a missing or out-of-range value are left out, never imputed.

    Args:
        episodes: Per-episode table with ``model``, ``dataset``, ``patient_id``,
            ``metric`` and the demographic columns.
        metric: Per-episode metric to summarise (lower is better for errors).
        group_cols: Fields to analyse; defaults to every canonical field present.
        references: ``{field: group}`` reference groups. A binned field's group is
            its bin label, for example ``"[18, 40)"``. Fields without a reference
            get estimates only.
        bins: Bin-edge overrides, ``{field: edges}``.
        n_boot, confidence_level, random_state: Clustered-bootstrap controls.

    Returns:
        A :class:`SubgroupReport`. A comparison's ``delta`` is
        ``mean(group) - mean(reference)``, so a positive error delta means the
        group does worse than the reference. A comparison is omitted, with a
        warning, when the reference is absent from a (dataset, model), when either
        side has fewer than two patients, or when a patient appears in both
        groups (as when a device or age band changes over time) because the
        comparison assumes independent groups. Estimates are still reported for
        those groups.

    Raises:
        ValueError: On missing columns, missing ``patient_id`` values in rows
            with a finite metric, unknown fields, invalid bins, references for
            fields that are not analysed, or a reference that appears in no
            (dataset, model).

    Notes:
        The tables are descriptive. P-values are not adjusted for the number of
        fields, groups and models compared, and a difference between subgroups
        does not identify its cause.
    """
    import pandas as pd

    _check_bootstrap_args(n_boot, confidence_level)
    required = {"model", "dataset", "patient_id", metric}
    missing = sorted(required - set(episodes.columns))
    if missing:
        raise ValueError(f"episodes is missing required columns {missing}")
    fields = _resolve_subgroup_fields(episodes, group_cols, bins)
    wanted = {field: str(group) for field, group in (references or {}).items()}
    stray = sorted(set(wanted) - set(fields))
    if stray:
        raise ValueError(
            f"references given for fields that are not analysed: {stray}; "
            f"analysed fields: {sorted(fields)}"
        )
    if not fields:
        log.warning("no subgroup columns found in episodes; nothing to report")

    finite = np.isfinite(episodes[metric].to_numpy(dtype=float))
    frame = episodes.loc[finite].reset_index(drop=True)
    # Stringifying first would turn missing ids into a shared "nan" patient and
    # bypass the missing-cluster check in the resampling helpers.
    if frame["patient_id"].isna().any():
        raise ValueError(
            "patient_id must not contain missing values; "
            "drop or repair episodes without a patient id"
        )
    frame["patient_id"] = frame["patient_id"].astype(str)
    rng = np.random.default_rng(random_state)

    estimate_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for field, spec in fields.items():
        labelled = frame.assign(**{_GROUP_COLUMN: _subgroup_labels(frame[field], spec)})
        labelled = labelled.dropna(subset=[_GROUP_COLUMN])
        reference = wanted.get(field)
        reference_seen = False
        for (dataset, model), sub in labelled.groupby(["dataset", "model"], sort=True):
            patients = {
                str(group): set(ids)
                for group, ids in sub.groupby(_GROUP_COLUMN, sort=True)["patient_id"]
            }
            table = stratified_metrics(
                sub,
                metric_cols=[metric],
                group_col=_GROUP_COLUMN,
                cluster_col="patient_id",
                n_boot=n_boot,
                confidence_level=confidence_level,
                random_state=rng,
            )
            for row in table.to_dict("records"):
                estimate_rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "field": field,
                        "group": row["group"],
                        "n": int(row["n"]),
                        "n_patients": len(patients[str(row["group"])]),
                        "estimate": row["estimate"],
                        "ci_low": row["ci_low"],
                        "ci_high": row["ci_high"],
                    }
                )

            if reference is None:
                continue
            where = f"{field} ({dataset}, {model})"
            ref_patients = patients.get(reference)
            if ref_patients is None:
                log.warning("skipping %s: reference %r is absent", where, reference)
                continue
            reference_seen = True
            if len(ref_patients) < 2:
                log.warning(
                    "skipping %s: reference %r has fewer than two patients",
                    where,
                    reference,
                )
                continue
            eligible: list[str] = []
            for group, group_patients in patients.items():
                if group == reference:
                    continue
                if len(group_patients) < 2:
                    log.warning(
                        "skipping %s: group %r has fewer than two patients",
                        where,
                        group,
                    )
                elif group_patients & ref_patients:
                    log.warning(
                        "skipping %s: group %r shares patients with reference %r",
                        where,
                        group,
                        reference,
                    )
                else:
                    eligible.append(group)
            if not eligible:
                continue
            kept = sub[sub[_GROUP_COLUMN].isin([reference, *eligible])]
            for cmp in subgroup_comparison(
                kept,
                metric=metric,
                group_col=_GROUP_COLUMN,
                reference=reference,
                cluster_col="patient_id",
                n_boot=n_boot,
                confidence_level=confidence_level,
                random_state=rng,
            ):
                comparison_rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "field": field,
                        "group": cmp.group,
                        "reference": cmp.reference,
                        "n_group": cmp.n_group,
                        "n_reference": cmp.n_reference,
                        "n_patients_group": len(patients[str(cmp.group)]),
                        "n_patients_reference": len(ref_patients),
                        "delta": cmp.delta,
                        "ci_low": cmp.ci_low,
                        "ci_high": cmp.ci_high,
                        "p_value": cmp.p_value,
                        "significant": cmp.significant,
                    }
                )
        if reference is not None and not reference_seen and not labelled.empty:
            available = sorted({str(g) for g in labelled[_GROUP_COLUMN].unique()})
            raise ValueError(
                f"reference {reference!r} for field {field!r} is in no dataset or "
                f"model; available groups: {available}"
            )

    return SubgroupReport(
        estimates=pd.DataFrame(estimate_rows, columns=pd.Index(_SUBGROUP_COLUMNS)),
        comparisons=pd.DataFrame(
            comparison_rows, columns=pd.Index(_SUBGROUP_COMPARISON_COLUMNS)
        ),
    )


def fairness_summary(
    report: SubgroupReport, *, higher_is_better: bool = False
) -> pd.DataFrame:
    """Roll a subgroup report up to where performance differs between groups.

    One row per (dataset, model, field) that has reference comparisons. Fields
    with estimates only (no reference, or every comparison omitted) are absent.

    Args:
        report: Result of :func:`subgroup_report`; only ``comparisons`` is used.
        higher_is_better: ``False`` (default) for error metrics such as RMSE,
            where a positive ``delta`` means the group does worse than its
            reference. Pass ``True`` for metrics where larger is better.

    Returns:
        DataFrame with ``dataset``, ``model``, ``field``, ``reference``,
        ``n_compared`` (groups compared), ``n_differ`` (groups whose CI excludes
        zero in either direction), ``n_worse`` (those that do worse than the
        reference), and the single worst group with its ``worst_delta`` and CI.

    Notes:
        Descriptive only: "differs" is the unadjusted CI-excludes-zero flag from
        the comparison table, so it neither adjusts for the number of groups
        compared nor says why a group differs.
    """
    import pandas as pd

    comparisons = report.comparisons
    if comparisons.empty:
        return pd.DataFrame(columns=pd.Index(_FAIRNESS_COLUMNS))

    sign = -1.0 if higher_is_better else 1.0
    rows: list[dict[str, Any]] = []
    for _, sub in comparisons.groupby(["dataset", "model", "field"], sort=True):
        adverse = sign * sub["delta"].to_numpy(dtype=float)
        significant = sub["significant"].to_numpy(dtype=bool)
        worst = sub.iloc[int(np.argmax(adverse))]
        rows.append(
            {
                "dataset": worst["dataset"],
                "model": worst["model"],
                "field": worst["field"],
                "reference": worst["reference"],
                "n_compared": len(sub),
                "n_differ": int(significant.sum()),
                "n_worse": int((significant & (adverse > 0)).sum()),
                "worst_group": worst["group"],
                "worst_delta": float(worst["delta"]),
                "worst_ci_low": float(worst["ci_low"]),
                "worst_ci_high": float(worst["ci_high"]),
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(_FAIRNESS_COLUMNS))
