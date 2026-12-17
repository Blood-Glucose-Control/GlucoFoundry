# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Integration test: the HPO engine's opt-in MLflow tracking callback (#148).

Exercises the generic, guarded Optuna callback wired into
:func:`src.workflows.hpo.engine.cmd_run`: with ``GLUCOFOUNDRY_MLFLOW`` set, a
sweep emits one study-level parent run plus one nested run per completed trial.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("optuna")

import mlflow  # noqa: E402

from experiments.example.hpo.ridge.study import SPEC  # noqa: E402
from src.workflows.hpo.engine import (  # noqa: E402
    policy_qualified_study_name,
    run_main,
)


def test_hpo_sweep_syncs_parent_and_nested_trial_runs(tmp_path, monkeypatch) -> None:
    tracking_uri = f"file:{tmp_path}/mlruns"
    monkeypatch.setenv("GLUCOFOUNDRY_MLFLOW", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")

    rc = run_main(
        SPEC,
        [
            "run",
            "--n-trials",
            "3",
            "--smoke",
            "--storage",
            f"{tmp_path}/s.journal",
            "--storage-backend",
            "journal",
            "--study-name",
            "example_ridge_track",
            "--output-root",
            str(tmp_path / "models"),
        ],
    )
    assert rc == 0

    mlflow.set_tracking_uri(tracking_uri)
    study_name = policy_qualified_study_name("example_ridge_track")
    assert (
        tmp_path / "models" / study_name / "trial_0" / "training_metadata.json"
    ).is_file()
    runs = mlflow.search_runs(experiment_names=[study_name], output_format="list")
    by_gf_id = {r.data.tags["glucofoundry_run_id"]: r for r in runs}

    # Exactly one study-level parent run, with no MLflow parent of its own.
    parent = by_gf_id[study_name]
    assert "mlflow.parentRunId" not in parent.data.tags

    # Three trial runs, each nested under the parent run.
    nested = [
        r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id
    ]
    assert len(nested) == 3
    assert {r.data.tags["glucofoundry_run_id"] for r in nested} == {
        f"{study_name}_trial{i}" for i in range(3)
    }

    # Trial params + the primary metric are projected onto the nested runs.
    sample = nested[0]
    assert "alpha" in sample.data.params
    assert "rmse" in sample.data.metrics


def test_hpo_sweep_is_noop_without_flag(tmp_path, monkeypatch) -> None:
    """Without GLUCOFOUNDRY_MLFLOW the sweep logs nothing to MLflow."""
    tracking_uri = f"file:{tmp_path}/mlruns"
    monkeypatch.delenv("GLUCOFOUNDRY_MLFLOW", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")

    rc = run_main(
        SPEC,
        [
            "run",
            "--n-trials",
            "2",
            "--smoke",
            "--storage",
            f"{tmp_path}/s.journal",
            "--storage-backend",
            "journal",
            "--study-name",
            "example_ridge_noflag",
            "--output-root",
            str(tmp_path / "models"),
        ],
    )
    assert rc == 0

    mlflow.set_tracking_uri(tracking_uri)
    assert (
        mlflow.search_runs(
            experiment_names=[policy_qualified_study_name("example_ridge_noflag")],
            output_format="list",
        )
        == []
    )


def test_trial_status_maps_pruned_to_interrupted() -> None:
    """Pruned trials are a normal outcome, not failures."""
    from optuna.trial import TrialState

    from src.workflows.hpo.engine import _trial_status

    assert _trial_status(TrialState.COMPLETE) == "success"
    assert _trial_status(TrialState.PRUNED) == "interrupted"
    assert _trial_status(TrialState.FAIL) == "failed"
