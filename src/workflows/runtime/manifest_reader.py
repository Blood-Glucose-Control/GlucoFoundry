"""Read, filter, and compare run manifests across an artifacts root.

The canonical run manifest (:mod:`src.workflows.runtime.manifest`) is the
tool-agnostic source of truth for a run. Manifests are written per run as
``run_manifest.json`` but were otherwise *write-only*; this module makes them
usable by enumerating, filtering, and comparing them with no heavy dependencies.

Typical use::

    from src.workflows.runtime.manifest_reader import load_runs, best_run

    runs = load_runs()  # scan the default artifacts root
    for row in (r.summary() for r in runs):
        print(row["run_id"], row.get("rmse"))
    winner = best_run(runs, "rmse")  # lower is better

A thin CLI wraps these helpers as ``glucofoundry runs list`` / ``runs best``.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

logger = logging.getLogger(__name__)

#: Default on-disk name of a persisted run manifest.
DEFAULT_MANIFEST_FILENAME = "run_manifest.json"

#: Environment variable that redirects run artifacts to external/scratch storage.
ARTIFACTS_ROOT_ENV = "GLUCOFOUNDRY_ARTIFACTS_ROOT"

GLUCOSE_POLICY_FIELD = "loader_glucose_conversion_policy"
UNKNOWN_GLUCOSE_POLICY = "unknown"

#: Flat provenance/status columns surfaced in a run summary row (metrics are
#: merged in separately under their own names).
SUMMARY_FIELDS: tuple[str, ...] = (
    "run_id",
    "parent_run_id",
    "workflow_name",
    "workflow_version",
    "status",
    "started_at_utc",
    "ended_at_utc",
    "duration_seconds",
    "git_commit",
    "git_branch",
    "seed",
    GLUCOSE_POLICY_FIELD,
)


def default_artifacts_root() -> Path:
    """Return the root to scan for manifests.

    Precedence: the ``GLUCOFOUNDRY_ARTIFACTS_ROOT`` env var (where run
    artifacts are redirected per RFC-001), else the repository ``experiments/``
    directory.
    """
    override = os.environ.get(ARTIFACTS_ROOT_ENV)
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[3] / "experiments"


def _coerce_float(value: Any) -> float | None:
    """Coerce to a finite float, or ``None`` for bools, non-numbers, NaN/Inf.

    JSON permits ``NaN``/``Infinity`` tokens (and the manifest writer emits
    them), so a diverged metric could otherwise skew ``min``/``max`` in
    :func:`best_run`. Non-finite values are treated as missing.
    """
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@dataclass(frozen=True)
class RunRecord:
    """A single run manifest paired with the file it was loaded from."""

    path: Path
    manifest: dict[str, Any]

    @property
    def run_id(self) -> str | None:
        value = self.manifest.get("run_id")
        return str(value) if value is not None else None

    @property
    def workflow_name(self) -> str | None:
        value = self.manifest.get("workflow_name")
        return str(value) if value is not None else None

    @property
    def status(self) -> str | None:
        value = self.manifest.get("status")
        return str(value) if value is not None else None

    @property
    def glucose_policy(self) -> str:
        value = self.manifest.get(GLUCOSE_POLICY_FIELD)
        return value if isinstance(value, str) and value else UNKNOWN_GLUCOSE_POLICY

    @property
    def key_metrics(self) -> dict[str, float]:
        """Numeric, finite ``key_metrics`` only (strings/bools/NaN dropped).

        A manifest whose ``key_metrics`` is malformed (e.g. a list rather than
        a mapping) is treated as having no metrics so one bad file never breaks
        enumeration.
        """
        raw = self.manifest.get("key_metrics")
        if not isinstance(raw, dict):
            return {}
        metrics: dict[str, float] = {}
        for name, value in raw.items():
            coerced = _coerce_float(value)
            if coerced is not None:
                metrics[str(name)] = coerced
        return metrics

    def summary(self) -> dict[str, Any]:
        """Flat row: provenance/status fields merged with numeric metrics."""
        row: dict[str, Any] = {
            field: self.manifest.get(field) for field in SUMMARY_FIELDS
        }
        row.update(self.key_metrics)
        row[GLUCOSE_POLICY_FIELD] = self.glucose_policy
        return row


def iter_manifest_paths(
    root: str | Path | None = None,
    *,
    filename: str = DEFAULT_MANIFEST_FILENAME,
) -> Iterator[Path]:
    """Yield every manifest file under ``root`` (recursively), sorted by path."""
    base = Path(root) if root is not None else default_artifacts_root()
    if not base.exists():
        return
    yield from sorted(base.rglob(filename))


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a single manifest JSON file into a dict.

    Raises:
        ValueError: if the file is not valid JSON or is not a JSON object.
    """
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read manifest {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"manifest {source} is not a JSON object")
    return data


def load_runs(
    root: str | Path | None = None,
    *,
    filename: str = DEFAULT_MANIFEST_FILENAME,
) -> list[RunRecord]:
    """Scan ``root`` for manifests and return loaded :class:`RunRecord` objects.

    Unreadable or malformed manifests are skipped with a warning so one bad
    file never breaks enumeration. Records are ordered by ``started_at_utc``
    (then run id) for stable, chronological comparison.
    """
    records: list[RunRecord] = []
    for path in iter_manifest_paths(root, filename=filename):
        try:
            manifest = load_manifest(path)
        except ValueError as exc:
            logger.warning("Skipping manifest: %s", exc)
            continue
        records.append(RunRecord(path=path, manifest=manifest))
    records.sort(
        key=lambda r: (
            not r.manifest.get("started_at_utc"),  # missing timestamps sort last
            str(r.manifest.get("started_at_utc") or ""),
            r.run_id or "",
        )
    )
    return records


def filter_runs(
    records: Sequence[RunRecord],
    *,
    status: str | None = None,
    workflow_name: str | None = None,
    glucose_policy: str | None = None,
) -> list[RunRecord]:
    """Return records matching all supplied filters."""
    result = list(records)
    if status is not None:
        result = [r for r in result if r.status == status]
    if workflow_name is not None:
        result = [r for r in result if r.workflow_name == workflow_name]
    if glucose_policy is not None:
        result = [r for r in result if r.glucose_policy == glucose_policy]
    return result


def metric_names(records: Sequence[RunRecord]) -> list[str]:
    """Return the sorted union of numeric ``key_metrics`` names across runs."""
    names: set[str] = set()
    for record in records:
        names.update(record.key_metrics)
    return sorted(names)


def summarize_runs(
    records: Sequence[RunRecord],
    *,
    metrics: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Return one flat summary row per run (optionally restricting metrics)."""
    rows: list[dict[str, Any]] = []
    for record in records:
        row = record.summary()
        if metrics is not None:
            selected = set(metrics)
            row = {
                key: value
                for key, value in row.items()
                if key in SUMMARY_FIELDS or key in selected
            }
        rows.append(row)
    return rows


def best_run(
    records: Sequence[RunRecord],
    metric: str,
    *,
    maximize: bool = False,
) -> RunRecord | None:
    """Return the run with the best value for ``metric``.

    ``maximize`` defaults to ``False`` because forecasting key metrics are
    error metrics (lower is better). Runs lacking the metric are ignored;
    returns ``None`` when no run reports it. Raises ``ValueError`` if
    candidates span multiple glucose policies (including unknown).
    """
    candidates = [
        (r.key_metrics[metric], r) for r in records if metric in r.key_metrics
    ]
    if not candidates:
        return None
    policies = sorted({record.glucose_policy for _, record in candidates})
    if len(policies) > 1:
        raise ValueError(
            f"Cannot rank '{metric}' across glucose policies: {', '.join(policies)}."
        )
    chosen = (max if maximize else min)(candidates, key=lambda pair: pair[0])
    return chosen[1]


def to_dataframe(
    records: Sequence[RunRecord],
    *,
    metrics: Sequence[str] | None = None,
) -> Any:
    """Build a pandas DataFrame of run summaries (one row per run).

    pandas is imported lazily so the rest of this module stays dependency-free.
    """
    import pandas as pd

    return pd.DataFrame(summarize_runs(records, metrics=metrics))
