# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Search-budget recording and the global trial cap in the HPO engine."""

from __future__ import annotations

import json

import pytest

optuna = pytest.importorskip("optuna")

from src.workflows.hpo.budget import (  # noqa: E402
    BUDGET_PLAN_ATTR,
    WORKER_ATTR_PREFIX,
    summarize_budget,
)
from src.workflows.hpo.engine import StudySpec, cmd_budget, cmd_run  # noqa: E402


def _spec(fail_on: int | None = None) -> StudySpec:
    def build_objective(config, data, bounds, gpu_label, metric_names, is_multi):
        def objective(trial):
            x = trial.suggest_float("x", 0.0, 1.0)
            if fail_on is not None and trial.number == fail_on:
                raise RuntimeError("boom")
            return x

        return objective

    return StudySpec(
        default_config={},
        build_bounds=lambda config: None,
        build_objective=build_objective,
        build_data=lambda config: None,
    )


def _config(tmp_path, **overrides):
    config = {
        "study_name": "budget_test",
        "storage": str(tmp_path / "study.journal"),
        "storage_backend": "journal",
        "primary_metric": "loss",
        "direction": "minimize",
        "sampler": {"type": "random", "seed": 0},
    }
    config.update(overrides)
    return config


def _load(config):
    from src.workflows.hpo.engine import _build_storage

    return optuna.load_study(
        study_name=config["study_name"], storage=_build_storage(config)
    )


def test_worker_records_trials_plan_and_hardware(tmp_path) -> None:
    config = _config(tmp_path)
    assert cmd_run(_spec(fail_on=1), config, n_trials=3, gpu_label="0") == 0

    study = _load(config)
    assert study.user_attrs[BUDGET_PLAN_ATTR] == {
        "max_trials": None,
        "worker_timeout_s": None,
    }
    workers = [
        v for k, v in study.user_attrs.items() if k.startswith(WORKER_ATTR_PREFIX)
    ]
    assert len(workers) == 1
    assert workers[0]["trial_numbers"] == [0, 1, 2]
    assert workers[0]["n_trials_requested"] == 3
    assert workers[0]["gpu_label"] == "0"
    assert "gpu_available" in workers[0]["hardware"]

    summary = summarize_budget(study)
    assert summary["n_trials_counted"] == 3  # failed trials consume budget too
    assert summary["n_trials_by_state"] == {"complete": 2, "fail": 1}
    assert summary["n_worker_runs"] == 1
    assert summary["trial_seconds_total"] >= 0.0


def test_max_trials_caps_across_workers(tmp_path) -> None:
    config = _config(tmp_path, max_trials=5)
    cmd_run(_spec(), config, n_trials=3, gpu_label="0")
    cmd_run(_spec(), config, n_trials=3, gpu_label="1")  # stops at the cap
    cmd_run(_spec(), config, n_trials=3, gpu_label="2")  # nothing left to run

    study = _load(config)
    summary = summarize_budget(study)
    assert summary["n_trials_counted"] == 5
    assert summary["max_trials_exceeded_by"] == 0
    assert summary["n_worker_runs"] == 2


def test_max_trials_alone_terminates_worker(tmp_path) -> None:
    config = _config(tmp_path, max_trials=2)
    assert cmd_run(_spec(), config, n_trials=0, gpu_label="") == 0
    assert summarize_budget(_load(config))["n_trials_counted"] == 2


def test_workers_must_agree_on_the_plan(tmp_path) -> None:
    cmd_run(_spec(), _config(tmp_path, max_trials=4), n_trials=1, gpu_label="")
    with pytest.raises(ValueError, match="planned with"):
        cmd_run(_spec(), _config(tmp_path, max_trials=8), n_trials=1, gpu_label="")


def test_budget_command_prints_json(tmp_path, capsys) -> None:
    config = _config(tmp_path)
    cmd_run(_spec(), config, n_trials=2, gpu_label="")
    capsys.readouterr()
    assert cmd_budget(config) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["study_name"] == "budget_test"
    assert record["n_trials_counted"] == 2


def test_set_overrides_parse_nested_yaml_values():
    from src.workflows.hpo.engine import parse_set_overrides

    assert parse_set_overrides(
        ["input_set=iob", "data.validation.seed=7", "data.datasets=[a, b]"]
    ) == {
        "input_set": "iob",
        "data": {"validation": {"seed": 7}, "datasets": ["a", "b"]},
    }
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_set_overrides(["input_set"])
    with pytest.raises(ValueError, match="empty key"):
        parse_set_overrides(["data..seed=1"])
