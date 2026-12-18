# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the canonical run-manifest contract (schema v2, #45 Phase 1)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from src.utils.unit import GLUCOSE_CONVERSION_POLICY
from src.workflows.runtime.compute import COMPUTE_FIELDS
from src.workflows.runtime.manifest import (
    MANIFEST_SCHEMA_VERSION,
    build_run_manifest,
    compute_data_snapshot_ids,
    normalize_metrics_history,
    utc_now,
)

#: Every top-level field the v2.1 manifest must emit.
_REQUIRED_FIELDS = {
    "schema_version",
    "run_id",
    "parent_run_id",
    "workflow_name",
    "workflow_version",
    "created_at_utc",
    "started_at_utc",
    "ended_at_utc",
    "duration_seconds",
    "git_commit",
    "git_branch",
    "git_dirty",
    "repository",
    "launcher_type",
    "host",
    "user",
    "python_version",
    "cuda_visible_devices",
    "data_config_paths",
    "data_snapshot_ids",
    "loader_glucose_conversion_policy",
    "model_config_path",
    "experiment_config_path",
    "seed",
    "resolved_runtime_config",
    "artifact_root",
    "checkpoint_paths",
    "prediction_paths",
    "plot_paths",
    "key_metrics",
    "metrics_history",
    "status",
    "failure_message",
    "compute",
}


def _manifest(**overrides: Any) -> dict[str, Any]:
    start = utc_now()
    base: dict[str, Any] = {
        "run_id": "r1",
        "workflow_name": "wf",
        "workflow_version": "v1",
        "created_at_utc": start,
        "started_at_utc": start,
        "ended_at_utc": start + timedelta(seconds=3),
    }
    base.update(overrides)
    return build_run_manifest(**base)


def test_manifest_contains_exactly_the_v2_fields() -> None:
    manifest = _manifest()
    assert set(manifest) == _REQUIRED_FIELDS
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION == "2.1"
    assert set(manifest["compute"]) == set(COMPUTE_FIELDS)
    assert manifest["duration_seconds"] == 3.0
    assert manifest["status"] == "success"
    assert isinstance(manifest["metrics_history"], list)


def test_manifest_drops_slurm_and_restricts_launcher() -> None:
    manifest = _manifest()
    assert "slurm_job_id" not in manifest
    assert manifest["launcher_type"] in {"local", "tmux"}


def test_invalid_status_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported run-manifest status"):
        _manifest(status="bogus")


def test_data_snapshot_ids_are_stable_content_hashes(tmp_path: Path) -> None:
    cfg = tmp_path / "aleppo_2017.yaml"
    cfg.write_text("a: 1\n", encoding="utf-8")
    ids = compute_data_snapshot_ids([str(cfg)])
    assert len(ids) == 1
    name, _, digest = ids[0].partition(":")
    assert name == "aleppo_2017.yaml"
    assert len(digest) == 12
    assert compute_data_snapshot_ids([str(cfg)]) == ids  # deterministic
    assert compute_data_snapshot_ids([str(tmp_path / "nope.yaml")]) == [
        "nope.yaml:missing"
    ]


def test_manifest_auto_computes_snapshot_ids(tmp_path: Path) -> None:
    cfg = tmp_path / "d.yaml"
    cfg.write_text("x: 1\n", encoding="utf-8")
    manifest = _manifest(data_config_paths=[str(cfg)])
    assert manifest["data_snapshot_ids"] == compute_data_snapshot_ids([str(cfg)])
    assert manifest["loader_glucose_conversion_policy"] == GLUCOSE_CONVERSION_POLICY


def test_normalize_metrics_history_log_history_shape() -> None:
    history = [
        {"epoch": 1, "step": 10, "loss": 0.5, "eval_loss": 0.6},
        {"epoch": 2, "step": 20, "loss": 0.3, "eval_rmse": 1.2},
    ]
    records = normalize_metrics_history(history)
    assert {
        "step": 10,
        "epoch": 1,
        "split": "train",
        "metric": "loss",
        "value": 0.5,
    } in records
    assert {
        "step": 10,
        "epoch": 1,
        "split": "val",
        "metric": "loss",
        "value": 0.6,
    } in records
    assert {
        "step": 20,
        "epoch": 2,
        "split": "val",
        "metric": "rmse",
        "value": 1.2,
    } in records
    assert all(set(r) == {"step", "epoch", "split", "metric", "value"} for r in records)


def test_normalize_metrics_history_dict_shape() -> None:
    records = normalize_metrics_history({"loss": [0.5, 0.3], "eval_loss": 0.4})
    assert {
        "step": 0,
        "epoch": None,
        "split": "train",
        "metric": "loss",
        "value": 0.5,
    } in records
    assert {
        "step": None,
        "epoch": None,
        "split": "val",
        "metric": "loss",
        "value": 0.4,
    } in records


def test_normalize_metrics_history_overlays_train_and_val_by_metric() -> None:
    # Explicit train_/val_ prefixes must normalize to the same metric name so the
    # two splits can be overlaid for overfitting monitoring.
    records = normalize_metrics_history(
        [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.7}]
    )
    assert {
        "step": None,
        "epoch": 1,
        "split": "train",
        "metric": "loss",
        "value": 0.5,
    } in records
    assert {
        "step": None,
        "epoch": 1,
        "split": "val",
        "metric": "loss",
        "value": 0.7,
    } in records


def test_normalize_metrics_history_unknown_returns_empty() -> None:
    assert normalize_metrics_history(None) == []
    assert normalize_metrics_history("not-a-history") == []


def test_metrics_history_flows_into_manifest() -> None:
    records = normalize_metrics_history([{"step": 1, "eval_loss": 0.2}])
    manifest = _manifest(metrics_history=records)
    assert manifest["metrics_history"] == records
    assert manifest["metrics_history"][0]["split"] == "val"
