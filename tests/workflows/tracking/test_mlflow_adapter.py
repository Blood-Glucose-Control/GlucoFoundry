# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the optional MLflow tracking adapter (#148 Phase 2).

The adapter projects a canonical run manifest (schema v2) into an MLflow run.
These tests require the optional ``tracking`` extra.
"""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any

import pytest

pytest.importorskip("mlflow")

import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from src.workflows.runtime.compute import build_compute_block  # noqa: E402
from src.workflows.runtime.manifest import build_run_manifest, utc_now  # noqa: E402
from src.workflows.tracking import sync_manifest_to_mlflow  # noqa: E402


def _manifest(**overrides: Any) -> dict[str, Any]:
    start = utc_now()
    base: dict[str, Any] = {
        "run_id": "run-0001",
        "workflow_name": "mlflow_adapter_test",
        "workflow_version": "v1",
        "created_at_utc": start,
        "started_at_utc": start,
        "ended_at_utc": start + timedelta(seconds=5),
        "seed": 1234,
        "model_config_path": "configs/model.yaml",
        "experiment_config_path": "configs/experiment.yaml",
        "resolved_runtime_config": {
            "trainer": {"epochs": 3, "lr": 0.001},
            "batch_size": 16,
        },
        "key_metrics": {"mae": 0.42, "rmse": 0.75, "note": "not-a-number"},
        "metrics_history": [
            {"step": 0, "epoch": 0, "split": "train", "metric": "loss", "value": 1.0},
            {"step": 1, "epoch": 0, "split": "train", "metric": "loss", "value": 0.5},
            {"step": 1, "epoch": 0, "split": "val", "metric": "loss", "value": 0.6},
        ],
    }
    base.update(overrides)
    return build_run_manifest(**base)


def test_sync_creates_run_with_params_metrics_and_tags(tmp_path) -> None:
    manifest = _manifest()
    tracking_uri = f"file:{tmp_path}"

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)
    assert run_id

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    run = client.get_run(run_id)

    # Params: flattened resolved_runtime_config + provenance inputs.
    assert run.data.params["trainer.epochs"] == "3"
    assert run.data.params["trainer.lr"] == "0.001"
    assert run.data.params["batch_size"] == "16"
    assert run.data.params["seed"] == "1234"
    assert run.data.params["model_config_path"] == "configs/model.yaml"
    assert run.data.params["experiment_config_path"] == "configs/experiment.yaml"

    # key_metrics: numeric entries only (strings dropped).
    assert run.data.metrics["mae"] == pytest.approx(0.42)
    assert run.data.metrics["rmse"] == pytest.approx(0.75)
    assert "note" not in run.data.metrics

    # Stepped metrics: split-prefixed names with a non-trivial history.
    assert run.data.metrics["train_loss"] == pytest.approx(0.5)
    assert run.data.metrics["val_loss"] == pytest.approx(0.6)
    train_loss_history = client.get_metric_history(run_id, "train_loss")
    assert len(train_loss_history) >= 2
    assert any(point.step == 1 for point in train_loss_history)

    # Tags: dedup, schema, provenance, execution, and final status.
    assert run.data.tags["glucofoundry_run_id"] == "run-0001"
    assert run.data.tags["schema_version"] == manifest["schema_version"]
    assert run.data.tags["workflow_name"] == "mlflow_adapter_test"
    assert run.data.tags["workflow_version"] == "v1"
    assert run.data.tags["status"] == "success"
    assert "git_commit" in run.data.tags

    assert run.info.status == "FINISHED"


def test_sync_projects_the_compute_block(tmp_path) -> None:
    budget_ref = {"study_name": "tft_iob", "storage": "s.journal", "trial_number": 7}
    manifest = _manifest(
        # HPO trials also log the count as a key metric.
        key_metrics={"rmse": 0.75, "n_parameters": 120},
        compute=build_compute_block(
            parameters={
                "total": 120,
                "trainable": 20,
                "method": "torch",
                "reason": None,
            },
            timings={"fit_seconds": 12.5, "evaluate_seconds": 3.0},
            compute_proxy={
                "kind": "forward_flops_per_episode",
                "value": 2048,
                "method": "flop counter",
            },
            hpo_budget_ref=budget_ref,
            hardware={"gpu_available": True, "gpu_count": 1, "gpu_names": ["RTX"]},
        ),
    )
    tracking_uri = f"file:{tmp_path}"
    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    data = client.get_run(run_id).data
    assert data.metrics["n_parameters"] == 120
    assert data.metrics["n_trainable_parameters"] == 20
    assert data.metrics["fit_seconds"] == pytest.approx(12.5)
    assert data.metrics["evaluate_seconds"] == pytest.approx(3.0)
    assert data.metrics["forward_flops_per_episode"] == 2048
    assert len(client.get_metric_history(run_id, "n_parameters")) == 1

    assert data.params["compute.parameter_count_method"] == "torch"
    assert "compute.parameter_count_reason" not in data.params
    assert data.params["compute.hardware.gpu_names"] == "['RTX']"
    assert data.params["compute.compute_proxy.method"] == "flop counter"
    for key, value in budget_ref.items():
        assert data.params[f"compute.hpo_budget_ref.{key}"] == str(value)


def test_sync_is_idempotent_by_glucofoundry_run_id(tmp_path) -> None:
    manifest = _manifest()
    tracking_uri = f"file:{tmp_path}"

    first = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)
    second = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)

    assert first == second

    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(
        experiment_names=["mlflow_adapter_test"],
        filter_string="tags.glucofoundry_run_id = 'run-0001'",
        output_format="list",
    )
    assert len(runs) == 1


def test_sync_sets_failed_status_for_failed_manifest(tmp_path) -> None:
    manifest = _manifest(status="failed", failure_message="boom")
    tracking_uri = f"file:{tmp_path}"

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    run = MlflowClient().get_run(run_id)
    assert run.info.status == "FAILED"
    assert run.data.tags["status"] == "failed"


def test_registry_skipped_gracefully_on_file_store(tmp_path) -> None:
    """The file store lacks a registry; registration must not break the sync."""
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("weights", encoding="utf-8")
    manifest = _manifest(checkpoint_paths=[str(checkpoint)])

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=f"file:{tmp_path}/store")

    mlflow.set_tracking_uri(f"file:{tmp_path}/store")
    run = MlflowClient().get_run(run_id)
    # Run + artifacts still succeed even though the registry is unavailable.
    assert run.info.status == "FINISHED"


def test_sync_registers_model_with_sqlite_backend(tmp_path, monkeypatch) -> None:
    """A DB backend supports the Model Registry; a version should be created."""
    # chdir so the sqlite db and default local artifact store stay in tmp_path.
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("weights", encoding="utf-8")
    manifest = _manifest(checkpoint_paths=[str(checkpoint)])
    tracking_uri = f"sqlite:///{tmp_path}/mlruns.db"

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)
    assert run_id

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    registered = client.get_registered_model("mlflow_adapter_test")
    assert registered.name == "mlflow_adapter_test"
    versions = client.search_model_versions("name = 'mlflow_adapter_test'")
    assert len(versions) >= 1
    assert versions[0].run_id == run_id


def test_register_model_false_skips_registry(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("weights", encoding="utf-8")
    manifest = _manifest(checkpoint_paths=[str(checkpoint)])
    tracking_uri = f"sqlite:///{tmp_path}/mlruns.db"

    sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri, register_model=False)

    mlflow.set_tracking_uri(tracking_uri)
    assert mlflow.search_registered_models() == []


def test_interrupted_status_maps_to_killed(tmp_path) -> None:
    """A manifest status of 'interrupted' must surface as MLflow KILLED."""
    manifest = _manifest(status="interrupted")
    tracking_uri = f"file:{tmp_path}"

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    run = MlflowClient().get_run(run_id)
    assert run.info.status == "KILLED"
    assert run.data.tags["status"] == "interrupted"


def test_stepped_metric_keeps_step_zero(tmp_path) -> None:
    """A record with step=0 and a truthy epoch must log at step 0, not epoch."""
    manifest = _manifest(
        metrics_history=[
            {"step": 0, "epoch": 5, "split": "train", "metric": "loss", "value": 0.9},
        ],
        key_metrics={},
    )
    tracking_uri = f"file:{tmp_path}"

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    history = MlflowClient().get_metric_history(run_id, "train_loss")
    assert [p.step for p in history] == [0]


def test_resync_does_not_duplicate_metric_points(tmp_path) -> None:
    """Re-syncing the same manifest must not append duplicate metric points."""
    manifest = _manifest()
    tracking_uri = f"file:{tmp_path}"

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    first = len(MlflowClient().get_metric_history(run_id, "train_loss"))

    resynced = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)
    second = len(MlflowClient().get_metric_history(run_id, "train_loss"))

    assert resynced == run_id
    assert second == first


def test_resolve_tracking_uri_falls_back_to_artifacts_root(
    tmp_path, monkeypatch
) -> None:
    from src.workflows.tracking.mlflow_adapter import _resolve_tracking_uri

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("GLUCOFOUNDRY_ARTIFACTS_ROOT", str(tmp_path))
    manifest = _manifest()  # no artifact_root set

    resolved = _resolve_tracking_uri(manifest, None)

    assert resolved == str(tmp_path / "mlruns")


def test_filter_literal_quoting() -> None:
    from src.workflows.tracking.mlflow_adapter import _filter_literal

    assert _filter_literal("plain") == "'plain'"
    assert _filter_literal("o'brien") == '"o\'brien"'
    assert _filter_literal('say "hi"') == "'say \"hi\"'"


def test_filter_literal_rejects_mixed_quotes() -> None:
    from src.workflows.tracking.mlflow_adapter import _filter_literal

    with pytest.raises(ValueError, match="both"):
        _filter_literal('o\'brien said "hi"')


def test_sync_handles_run_id_with_single_quote(tmp_path) -> None:
    """A run_id containing a single quote must not break the dedup filter."""
    manifest = _manifest(run_id="o'brien_trial0")
    tracking_uri = f"file:{tmp_path}"

    first = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)
    second = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)

    assert first == second
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(
        experiment_names=["mlflow_adapter_test"], output_format="list"
    )
    assert len(runs) == 1


def test_checkpoint_not_uploaded_twice(tmp_path, monkeypatch) -> None:
    """With register_model, the checkpoint lives under model/ and not at root."""
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("weights", encoding="utf-8")
    manifest = _manifest(checkpoint_paths=[str(checkpoint)])
    tracking_uri = f"file:{tmp_path}/store"

    run_id = sync_manifest_to_mlflow(manifest, tracking_uri=tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    names = [a.path for a in MlflowClient().list_artifacts(run_id)]
    assert "model" in names
    assert "model.pt" not in names


def test_allow_file_store_for_windows_drive_letter(monkeypatch) -> None:
    """A Windows drive-letter path parses with scheme 'c' but is a file store."""
    from src.workflows.tracking.mlflow_adapter import _allow_file_store_if_needed

    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    _allow_file_store_if_needed(r"C:\Users\x\mlruns")
    assert os.environ.get("MLFLOW_ALLOW_FILE_STORE") == "true"


def test_allow_file_store_not_set_for_db_backend(monkeypatch) -> None:
    from src.workflows.tracking.mlflow_adapter import _allow_file_store_if_needed

    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    _allow_file_store_if_needed("sqlite:///x.db")
    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ
