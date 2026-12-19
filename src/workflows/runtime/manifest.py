"""Canonical run-manifest helpers for workflow entrypoints."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...utils import get_git_branch, get_git_commit_hash, is_git_dirty
from ...utils.unit import GLUCOSE_CONVERSION_POLICY
from .compute import build_compute_block

#: Version of the run-manifest schema this module emits.
#: 2.1 adds the ``compute`` block (see :mod:`.compute`); readers accept 2.0.
MANIFEST_SCHEMA_VERSION = "2.1"


def utc_now() -> datetime:
    """Return current UTC timestamp with timezone information."""
    return datetime.now(timezone.utc)


def utc_iso(dt: datetime) -> str:
    """Serialize a timestamp as ISO8601 UTC string."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _run_git_command(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    value = result.stdout.strip()
    return value if value else None


def detect_repository() -> str:
    """Return repository identifier/URL for provenance metadata."""
    repo = os.environ.get("GITHUB_REPOSITORY")
    if repo:
        return repo
    remote = _run_git_command(["config", "--get", "remote.origin.url"])
    return remote or "unknown"


def detect_launcher_type() -> str:
    """Infer launcher type from runtime environment (``local`` or ``tmux``)."""
    if os.environ.get("TMUX"):
        return "tmux"
    return "local"


def collect_code_provenance() -> dict[str, Any]:
    """Collect source-code provenance metadata."""
    return {
        "git_commit": get_git_commit_hash(),
        "git_branch": get_git_branch(),
        "git_dirty": is_git_dirty(),
        "repository": detect_repository(),
    }


def collect_execution_context() -> dict[str, Any]:
    """Collect runtime execution-context metadata."""
    return {
        "launcher_type": detect_launcher_type(),
        "host": socket.gethostname(),
        "user": getpass.getuser(),
        "python_version": sys.version.split()[0],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }


def compute_data_snapshot_ids(data_config_paths: list[str] | None) -> list[str]:
    """Return a content-hash identity for each data-config file.

    A snapshot id is ``<name>:<sha256[:12]>`` of the config file's bytes — a
    reproducible fingerprint of the exact data split/config used. Missing files
    yield ``<name>:missing``.
    """
    snapshot_ids: list[str] = []
    for raw_path in data_config_paths or []:
        path = Path(raw_path)
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        except OSError:
            digest = "missing"
        snapshot_ids.append(f"{path.name}:{digest}")
    return snapshot_ids


def _metric_split(metric: str, default_split: str) -> tuple[str, str]:
    for prefix, split in (
        ("eval_", "val"),
        ("val_", "val"),
        ("test_", "test"),
        ("train_", "train"),
    ):
        if metric.startswith(prefix):
            return split, metric[len(prefix) :]
    return default_split, metric


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_metrics_history(
    training_history: Any, *, default_split: str = "train"
) -> list[dict[str, Any]]:
    """Flatten a model's training history into tidy metric records.

    Accepts the common shapes emitted by the model layer:

    - a list of per-step/epoch dicts (HF ``Trainer`` ``log_history`` style),
      e.g. ``[{"epoch": 1, "step": 100, "loss": 0.5, "eval_loss": 0.4}, ...]``;
    - a mapping of ``metric -> value`` or ``metric -> list[value]``.

    Returns ``{"step", "epoch", "split", "metric", "value"}`` records
    (``step``/``epoch`` may be ``None``). ``split`` is inferred from the key
    prefix (``eval_``/``val_`` -> ``val``, ``test_`` -> ``test``, else
    ``default_split``). Unknown shapes return ``[]``.
    """
    records: list[dict[str, Any]] = []
    if isinstance(training_history, list):
        for entry in training_history:
            if not isinstance(entry, Mapping):
                continue
            step = entry.get("step")
            epoch = entry.get("epoch")
            for key, value in entry.items():
                if key in {"step", "epoch"}:
                    continue
                coerced = _coerce_float(value)
                if coerced is None:
                    continue
                split, metric = _metric_split(str(key), default_split)
                records.append(
                    {
                        "step": step,
                        "epoch": epoch,
                        "split": split,
                        "metric": metric,
                        "value": coerced,
                    }
                )
    elif isinstance(training_history, Mapping):
        for key, value in training_history.items():
            split, metric = _metric_split(str(key), default_split)
            if isinstance(value, list):
                for idx, item in enumerate(value):
                    coerced = _coerce_float(item)
                    if coerced is not None:
                        records.append(
                            {
                                "step": idx,
                                "epoch": None,
                                "split": split,
                                "metric": metric,
                                "value": coerced,
                            }
                        )
            else:
                coerced = _coerce_float(value)
                if coerced is not None:
                    records.append(
                        {
                            "step": None,
                            "epoch": None,
                            "split": split,
                            "metric": metric,
                            "value": coerced,
                        }
                    )
    return records


def build_run_manifest(
    *,
    run_id: str,
    workflow_name: str,
    workflow_version: str,
    created_at_utc: datetime,
    started_at_utc: datetime,
    ended_at_utc: datetime,
    parent_run_id: str | None = None,
    data_config_paths: list[str] | None = None,
    data_snapshot_ids: list[str] | None = None,
    model_config_path: str | None = None,
    experiment_config_path: str | None = None,
    seed: int | None = None,
    resolved_runtime_config: Mapping[str, Any] | None = None,
    artifact_root: str | None = None,
    checkpoint_paths: list[str] | None = None,
    prediction_paths: list[str] | None = None,
    plot_paths: list[str] | None = None,
    key_metrics: Mapping[str, Any] | None = None,
    metrics_history: Sequence[Mapping[str, Any]] | None = None,
    status: str = "success",
    failure_message: str | None = None,
    compute: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical run-manifest payload for an experiment run.

    ``compute`` is a block from :func:`.compute.build_compute_block`; when
    omitted, one with only the detected hardware is recorded.
    """
    if status not in {"success", "failed", "interrupted"}:
        raise ValueError(f"Unsupported run-manifest status: {status}")

    provenance = collect_code_provenance()
    context = collect_execution_context()
    duration_seconds = max(
        0.0,
        (ended_at_utc - started_at_utc).total_seconds(),
    )
    snapshot_ids = (
        list(data_snapshot_ids)
        if data_snapshot_ids is not None
        else compute_data_snapshot_ids(data_config_paths)
    )

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "workflow_name": workflow_name,
        "workflow_version": workflow_version,
        "created_at_utc": utc_iso(created_at_utc),
        "started_at_utc": utc_iso(started_at_utc),
        "ended_at_utc": utc_iso(ended_at_utc),
        "duration_seconds": duration_seconds,
        **provenance,
        **context,
        "data_config_paths": data_config_paths or [],
        "data_snapshot_ids": snapshot_ids,
        "loader_glucose_conversion_policy": GLUCOSE_CONVERSION_POLICY,
        "model_config_path": model_config_path,
        "experiment_config_path": experiment_config_path,
        "seed": seed,
        "resolved_runtime_config": dict(resolved_runtime_config or {}),
        "artifact_root": artifact_root,
        "checkpoint_paths": checkpoint_paths or [],
        "prediction_paths": prediction_paths or [],
        "plot_paths": plot_paths or [],
        "key_metrics": dict(key_metrics or {}),
        "metrics_history": [dict(record) for record in metrics_history or []],
        "status": status,
        "failure_message": failure_message,
        "compute": dict(compute) if compute is not None else build_compute_block(),
    }


def write_run_manifest(
    *,
    output_dir: str | Path,
    manifest: Mapping[str, Any],
    filename: str = "run_manifest.json",
) -> Path:
    """Persist run-manifest JSON in output directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path / filename
    with open(manifest_path, "w") as f:
        json.dump(dict(manifest), f, indent=2, sort_keys=True)
    return manifest_path
