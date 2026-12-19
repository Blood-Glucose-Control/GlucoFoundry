# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Search-budget recording and the global trial cap in the HPO engine."""

from __future__ import annotations

import json

import pytest

optuna = pytest.importorskip("optuna")

from src.workflows.hpo.budget import (  # noqa: E402
    BUDGET_PLAN_ATTR,
    CLAIM_INFIX,
    WORKER_ATTR_PREFIX,
    budget_plan,
    record_plan,
    summarize_budget,
)
from src.workflows.hpo.engine import StudySpec, cmd_budget, cmd_run  # noqa: E402


def _spec(fail_on: int | None = None, built: list | None = None) -> StudySpec:
    def build_data(config):
        if built is not None:
            built.append("data")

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
        build_data=build_data,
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
    with pytest.raises(ValueError, match="recorded with"):
        cmd_run(_spec(), _config(tmp_path, max_trials=8), n_trials=1, gpu_label="")


def test_full_study_exits_before_building_data(tmp_path) -> None:
    config = _config(tmp_path, max_trials=2)
    built: list = []
    cmd_run(_spec(built=built), config, n_trials=5, gpu_label="")
    assert built == ["data"]
    assert cmd_run(_spec(built=built), config, n_trials=5, gpu_label="") == 0
    assert built == ["data"]  # the surplus worker loaded nothing


def test_refused_worker_exits_before_building_data(tmp_path) -> None:
    built: list = []
    cmd_run(_spec(), _config(tmp_path, max_trials=4), n_trials=1, gpu_label="")
    with pytest.raises(ValueError, match="recorded with"):
        cmd_run(
            _spec(built=built),
            _config(tmp_path, max_trials=8),
            n_trials=1,
            gpu_label="",
        )
    assert built == []


@pytest.mark.parametrize(
    ("key", "value"),
    [("max_trials", 0), ("max_trials", -3), ("timeout", 0), ("timeout", -1.0)],
)
def test_non_positive_limits_are_rejected(tmp_path, key, value) -> None:
    with pytest.raises(ValueError, match=f"{key} must be positive"):
        budget_plan({key: value})
    with pytest.raises(ValueError, match="must be positive"):
        cmd_run(_spec(), _config(tmp_path, **{key: value}), n_trials=1, gpu_label="")
    assert budget_plan({}) == {"max_trials": None, "worker_timeout_s": None}


def _claims(study) -> list:
    prefix = f"{BUDGET_PLAN_ATTR}{CLAIM_INFIX}"
    return [v for k, v in study.user_attrs.items() if k.startswith(prefix)]


def test_a_worker_that_cannot_terminate_does_not_create_the_study(tmp_path) -> None:
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="worker terminates"):
        cmd_run(_spec(), config, n_trials=0, gpu_label="")
    # A later worker with a real limit is not bound by the rejected one's plan.
    assert cmd_run(_spec(), {**config, "max_trials": 2}, n_trials=0, gpu_label="") == 0
    assert len(_load(config).trials) == 2


def test_racing_workers_with_different_plans_cannot_both_proceed() -> None:
    # Worker B has written its claim but not yet re-read the claims when worker
    # A starts, so neither sees a recorded plan.
    plan_a, plan_b = budget_plan({"max_trials": 4}), budget_plan({"max_trials": 8})
    study = optuna.create_study(study_name="race")
    study.set_user_attr(f"{BUDGET_PLAN_ATTR}{CLAIM_INFIX}worker-b", plan_b)

    with pytest.raises(ValueError, match="started with different"):
        record_plan(study, plan_a)
    # B now re-reads and sees A's claim: refused too, and no plan is recorded.
    with pytest.raises(ValueError, match="started with different"):
        record_plan(study, plan_b)
    assert BUDGET_PLAN_ATTR not in study.user_attrs


def test_racing_workers_with_the_same_plan_proceed() -> None:
    plan = budget_plan({"max_trials": 4})
    study = optuna.create_study(study_name="race")
    study.set_user_attr(f"{BUDGET_PLAN_ATTR}{CLAIM_INFIX}worker-b", plan)
    record_plan(study, plan)
    assert study.user_attrs[BUDGET_PLAN_ATTR] == plan
    # Later workers compare with the recorded plan and add no claims.
    record_plan(study, plan)
    assert len(_claims(study)) == 2
    with pytest.raises(ValueError, match="max_trials: 4, this worker: 8"):
        record_plan(study, budget_plan({"max_trials": 8}))


def test_concurrent_workers_never_proceed_with_different_plans(tmp_path) -> None:
    import threading

    from src.workflows.hpo.engine import _build_storage

    config = _config(tmp_path)
    optuna.create_study(study_name="race", storage=_build_storage(config))
    plans = [budget_plan({"max_trials": 4 if i % 2 else 8}) for i in range(8)]
    barrier = threading.Barrier(len(plans))
    proceeded: list = []

    def worker(plan) -> None:
        study = optuna.load_study(study_name="race", storage=_build_storage(config))
        barrier.wait()
        try:
            record_plan(study, plan)
        except ValueError:
            return
        proceeded.append(plan)

    threads = [threading.Thread(target=worker, args=(plan,)) for plan in plans]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len({p["max_trials"] for p in proceeded}) <= 1
    recorded = _load({**config, "study_name": "race"}).user_attrs.get(BUDGET_PLAN_ATTR)
    if proceeded:
        assert recorded == proceeded[0]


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


@pytest.mark.parametrize(
    "items",
    [
        ["data.validation.seed=7", "data=null"],
        ["data=null", "data.validation.seed=7"],
        ["data.validation.seed=7", "data={datasets: [a]}"],
    ],
)
def test_set_overrides_reject_a_key_that_is_both_nested_and_a_value(items):
    from src.workflows.hpo.engine import parse_set_overrides

    with pytest.raises(ValueError, match="conflicts"):
        parse_set_overrides(items)


def test_set_overrides_repeated_key_takes_the_last_value():
    from src.workflows.hpo.engine import parse_set_overrides

    assert parse_set_overrides(["input_set=iob", "input_set=glucose"]) == {
        "input_set": "glucose"
    }


def test_search_space_size():
    from src.workflows.hpo.budget import search_space_size

    study = optuna.create_study()
    assert search_space_size(study)["n_dimensions"] == 0

    def finite(trial):
        trial.suggest_categorical("a", [1, 2, 3])
        trial.suggest_int("b", 128, 512, step=128)
        trial.suggest_float("c", 0.0, 1.0, step=0.25)
        trial.suggest_int("d", 1, 8, log=True)
        return 0.0

    study.optimize(finite, n_trials=2)
    space = search_space_size(study)
    assert space["dimensions"] == {"a": 3, "b": 4, "c": 5, "d": 8}
    assert space["n_configurations"] == 480 and space["n_continuous"] == 0

    def mixed(trial):
        trial.suggest_categorical("a", [1, 2, 3])
        trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        return 0.0

    mixed_study = optuna.create_study()
    mixed_study.optimize(mixed, n_trials=1)
    space = search_space_size(mixed_study)
    assert space["n_configurations"] is None
    assert space["dimensions"]["lr"] == "continuous"
