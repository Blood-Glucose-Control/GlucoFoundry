# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The nocturnal study's stages: what each command gets, and where it writes.

The programs the stages start are replaced by stand-ins that leave behind what
the real ones do. The sweep's study is a real Optuna study.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
import pytest
import yaml

from experiments.nocturnal.figures import FIGURES
from experiments.nocturnal.hpo.naive_baseline.study import SPEC
from experiments.nocturnal.study import prepare, stages
from experiments.nocturnal.study.__main__ import load, main
from src.workflows.hpo.engine import create_study
from src.workflows.study import runner
from src.workflows.study.state import Inspector, State
from src.workflows.study.tasks import Task, TaskError

_CONFIG: dict[str, Any] = {
    "name": "test",
    "datasets": ["brown_2019", "lynch_2022"],
    "forecast_length": 96,
    "episode_context_length": 288,
    "patient_limit": 3,
    "tuning": {"max_trials": 2},
    "evaluation": {"anchor": "00:00", "robustness_anchors": ["23:00"], "dilate": False},
    "analysis": {"reference_model": "naive_baseline", "n_boot": 100},
    "models": [
        {"model": "naive_baseline", "search_space": {"context_max": 128}},
        {
            "model": "chronos2",
            "input_sets": ["glucose", "iob"],
            "tune": False,
            "settings": {"context_length": 128, "training_mode": "zero_shot"},
        },
    ],
}


def _value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


class Programs:
    """Stands in for every program a stage starts."""

    def __init__(self) -> None:
        self.commands: list[tuple[str, list[str], dict[str, str]]] = []
        #: Programs that end with an error, by module.
        self.broken: dict[str, str] = {}
        self.trials: list[optuna.trial.TrialState] = [
            optuna.trial.TrialState.COMPLETE,
            optuna.trial.TrialState.FAIL,
        ]
        self.data = "content 1"
        #: Datasets without a night that starts at an anchor.
        self.empty: set[tuple[str, str]] = set()

    def run(self, *commands, env=None) -> None:
        for command in commands:
            argv = [str(part) for part in command]
            module = argv[argv.index("-m") + 1]
            self.commands.append((module, argv, dict(env or {})))
            self._leave_files(module, argv)

    def _leave_files(self, module: str, argv: list[str]) -> None:
        if module == "experiments.nocturnal.study.prepare":
            if "data" in argv:
                report = {"snapshot": "s1", "content": self.data}
                Path(argv[-1]).write_text(json.dumps(report))
        elif module.startswith("experiments.nocturnal.hpo."):
            self._sweep(Path(_value(argv, "--config")))
        elif module == "experiments.nocturnal.analyse":
            Path(_value(argv, "--output-dir")).mkdir(parents=True)
        elif module == "experiments.nocturnal.figures":
            folder = Path(_value(argv, "--output-dir"))
            folder.mkdir(parents=True, exist_ok=True)
            if _value(argv, "--figure") != "covariates":  # not drawn: no data
                (folder / f"{_value(argv, '--figure')}.png").touch()
        else:
            out = Path(_value(argv, "--output-dir"))
            out.mkdir(parents=True)
            message = self.broken.get(module)
            manifest = {"failure_message": message}
            (out / "run_manifest.json").write_text(json.dumps(manifest))
            if message:
                raise TaskError("the program ended with exit code 1")
            if module == "src.workflows.forecasting.pipeline":
                (out / "model.pt").touch()
            else:
                night = (_value(argv, "--dataset"), _value(argv, "--anchor"))
                summary = {"total_episodes": 0 if night in self.empty else 5}
                (out / "results_summary.json").write_text(json.dumps(summary))

    def _sweep(self, config_path: Path) -> None:
        config = {**SPEC.default_config, **yaml.safe_load(config_path.read_text())}
        study = create_study(SPEC, config)
        kwargs = {
            "context_length": 128,
            "forecast_length": 96,
            "model_name": "Average",
            "covariate_cols": [],
        }
        for state in self.trials[len(study.trials) :]:
            complete = state == optuna.trial.TrialState.COMPLETE
            study.add_trial(
                optuna.trial.create_trial(
                    state=state,
                    value=0.5 if complete else None,
                    user_attrs={"model_kwargs": kwargs, "fitted": True},
                )
            )

    def of(self, module: str) -> list[tuple[list[str], dict[str, str]]]:
        return [(argv, env) for name, argv, env in self.commands if module in name]


class Bench:
    def __init__(self, tmp_path: Path, programs: Programs):
        self.path = tmp_path / "study.yaml"
        self.programs = programs
        self.config = json.loads(json.dumps(_CONFIG))
        self.write()

    def write(self) -> None:
        self.path.write_text(yaml.safe_dump(self.config))

    def run(self, *argv: str) -> int:
        self.programs.commands.clear()
        return main([*argv, "--config", str(self.path)])

    def run_all(self) -> None:
        for stage in stages.STAGES:
            assert self.run(stage) == 0, stage

    def states(self, stage: str) -> dict[str, State]:
        inspect = Inspector()
        return {t.name: inspect(t).state for t in load(self.path).stage(stage).tasks}

    def task(self, stage: str, name: str) -> Task:
        tasks = load(self.path).stage(stage).tasks
        return next(task for task in tasks if task.name == name)


@pytest.fixture
def bench(tmp_path: Path, monkeypatch) -> Bench:
    programs = Programs()
    monkeypatch.setenv("GLUCOFOUNDRY_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setattr(stages, "model_python", lambda model: f"python-of-{model}")
    monkeypatch.setattr(stages, "current_snapshot", lambda _dataset: "s1")
    monkeypatch.setattr(runner.Attempt, "run", programs.run)
    return Bench(tmp_path, programs)


def test_every_stage_finds_what_the_one_before_left(bench: Bench) -> None:
    bench.run_all()
    for stage in stages.STAGES:
        assert set(bench.states(stage).values()) == {State.FINISHED}, stage
    # Nothing is left, so nothing runs.
    for stage in stages.STAGES:
        assert bench.run(stage) == 0
        assert bench.programs.commands == []


def test_a_stage_out_of_order_does_nothing(bench: Bench, capsys) -> None:
    assert bench.run("tune") == 1
    assert bench.programs.commands == []
    assert "prepare model/naive_baseline is not started" in capsys.readouterr().out


def test_tune_gives_the_sweep_the_studys_settings(bench: Bench) -> None:
    bench.run("prepare")
    assert bench.run("tune", "--gpu", "0", "1") == 0
    workers = bench.programs.of("hpo.naive_baseline.study")
    # One worker per GPU, on one Optuna study.
    assert len(workers) == 2
    argv, _ = workers[0]
    assert argv[0] == "python-of-naive_baseline"
    assert _value(argv, "--n-trials") == "0"
    sweep = yaml.safe_load(Path(_value(argv, "--config")).read_text())
    assert sweep["max_trials"] == 2
    assert sweep["search_space"] == {"context_max": 128}
    assert sweep["data"]["patient_limit"] == 3
    assert sweep["data"]["validation"]["seed"] == 1042
    # The fixed model has no sweep.
    assert list(bench.states("tune")) == ["naive_baseline/glucose"]


def test_a_sweep_that_is_not_full_goes_on(bench: Bench) -> None:
    bench.run("prepare")
    full = bench.programs.trials
    bench.programs.trials = full[:1]
    assert bench.run("tune") == 1
    task = bench.task("tune", "naive_baseline/glucose")
    assert Inspector()(task).reason == "only 1 of 2 trials ran"
    bench.programs.trials = full
    assert bench.run("tune") == 0
    record = Inspector()(task).record
    assert record is not None and record.values["best_trial"] == 0


def test_a_sweep_without_a_good_trial_fails(bench: Bench) -> None:
    bench.run("prepare")
    bench.programs.trials = [optuna.trial.TrialState.FAIL] * 2
    assert bench.run("tune") == 1
    reason = Inspector()(bench.task("tune", "naive_baseline/glucose")).reason
    assert reason.startswith("none of the 2 trials succeeded")


def test_export_writes_one_config_per_arm(bench: Bench) -> None:
    for stage in ("prepare", "tune", "export"):
        bench.run(stage)
    folder = load(bench.path).stage("export").tasks[0].folder.parents[1]
    tuned = yaml.safe_load((folder / "naive_baseline/glucose/model.yaml").read_text())
    assert tuned["model_name"] == "Average"
    fixed = yaml.safe_load((folder / "chronos2/iob/model.yaml").read_text())
    assert fixed["covariate_cols"] == ["iob"]
    assert fixed["forecast_length"] == 96


def test_only_models_that_are_fitted_are_retrained(bench: Bench) -> None:
    for stage in ("prepare", "tune", "export", "retrain"):
        assert bench.run(stage) == 0
    [(argv, env)] = bench.programs.of("forecasting.pipeline")
    assert _value(argv, "--model-type") == "naive_baseline"
    assert _value(argv, "--patient-limit") == "3"
    assert argv[argv.index("--datasets") + 1 :][:2] == ["brown_2019", "lynch_2022"]
    assert env["RUN_ID"].startswith("test_retrain_naive_baseline_glucose_")


def test_evaluate_scores_the_trained_model_on_the_same_episodes(bench: Bench) -> None:
    for stage in ("prepare", "tune", "export", "retrain"):
        bench.run(stage)
    trained = bench.task("retrain", "naive_baseline/glucose")
    record = Inspector()(trained).record
    assert record is not None
    assert bench.run("evaluate", "--gpu", "1") == 0
    runs = bench.programs.of("run_evaluation")
    assert len(runs) == 3 * 2 * 2  # arms, datasets, anchors
    for argv, env in runs:
        assert _value(argv, "--episode-context-length") == "288"
        assert _value(argv, "--patient-limit") == "3"
        assert _value(argv, "--cuda-device") == "1"
        assert {"--strict-covariates", "--probabilistic", "--no-dilate"} <= set(argv)
        if _value(argv, "--model") == "naive_baseline":
            checkpoint = record.output(trained.folder, "checkpoint")
            assert _value(argv, "--checkpoint") == str(checkpoint)
            assert env["PARENT_RUN_ID"] == record.values["run_id"]
        else:
            assert "--checkpoint" not in argv
            assert "PARENT_RUN_ID" not in env


def test_the_manifest_says_why_a_run_failed(bench: Bench) -> None:
    for stage in ("prepare", "tune", "export"):
        bench.run(stage)
    bench.programs.broken = {"src.workflows.forecasting.pipeline": "out of memory"}
    assert bench.run("retrain") == 1
    reason = Inspector()(bench.task("retrain", "naive_baseline/glucose")).reason
    assert reason == "out of memory"


def test_only_the_anchor_analysis_gets_every_anchor(bench: Bench) -> None:
    bench.run_all()
    bench.config["analysis"]["n_boot"] = 50
    bench.write()
    bench.run("analyse")
    runs = {
        argv[argv.index("-m") + 2]: [part for part in argv if "/run_" in part]
        for argv, _ in bench.programs.of("nocturnal.analyse")
    }
    assert len(runs["anchors"]) == 12
    assert len(runs["models"]) == 6
    assert all("/0000/" in run for run in runs["models"])


def test_evaluations_without_a_night_are_left_out(bench: Bench) -> None:
    bench.programs.empty = {("brown_2019", "23:00")}
    bench.run_all()
    bench.config["analysis"]["n_boot"] = 50
    bench.write()
    bench.run("analyse", "--analysis", "anchors")
    ((argv, _),) = bench.programs.of("nocturnal.analyse")
    runs = [part for part in argv if "/run_" in part]
    assert len(runs) == 9
    assert not [run for run in runs if "/brown_2019/2300/" in run]
    log = (bench.task("analyse", "anchors").folder / "log.txt").read_text()
    assert "no valid night in chronos2/iob/brown_2019/2300" in log


def test_midnight_alone_is_enough_for_most_tables_and_figures(bench: Bench) -> None:
    for stage in ("prepare", "tune", "export", "retrain"):
        bench.run(stage)
    bench.run("evaluate", "--anchor", "0000")
    assert bench.run("analyse") == 1
    left = {
        name
        for name, state in bench.states("analyse").items()
        if state is State.NOT_STARTED
    }
    assert left == {"anchors", "figures/anchors"}


def test_a_figure_without_data_is_finished_too(bench: Bench) -> None:
    bench.run_all()
    states = bench.states("analyse")
    assert states["figures/covariates"] is State.FINISHED
    figures = bench.task("analyse", "anchors").folder.parents[1] / "figures"
    assert {path.stem for path in figures.iterdir()} == set(FIGURES) - {"covariates"}


def test_a_change_makes_only_what_depends_on_it_outdated(bench: Bench) -> None:
    bench.run_all()
    bench.config["evaluation"]["dilate"] = True
    bench.write()
    outdated = {
        stage
        for stage in stages.STAGES
        if State.OUTDATED in bench.states(stage).values()
    }
    assert outdated == {"evaluate", "analyse"}


def test_a_changed_sweep_is_not_continued(bench: Bench, capsys) -> None:
    bench.run_all()
    bench.config["tuning"]["max_trials"] = 3
    bench.write()
    assert bench.run("tune") == 1
    assert bench.programs.commands == []
    assert "settings changed: max_trials" in capsys.readouterr().out


def test_a_rebuilt_cache_with_the_same_data_changes_nothing_else(
    bench: Bench, monkeypatch
) -> None:
    bench.run_all()
    monkeypatch.setattr(stages, "current_snapshot", lambda _dataset: "s2")
    assert bench.states("prepare")["data/brown_2019"] is State.OUTDATED
    bench.run("prepare")
    monkeypatch.setattr(stages, "current_snapshot", lambda _dataset: "s1")
    assert set(bench.states("tune").values()) == {State.FINISHED}
    monkeypatch.setattr(stages, "current_snapshot", lambda _dataset: "s2")
    bench.programs.data = "content 2"
    bench.run("prepare")
    monkeypatch.setattr(stages, "current_snapshot", lambda _dataset: "s1")
    assert set(bench.states("tune").values()) == {State.OUTDATED}


def test_a_missing_environment_says_how_to_build_it(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(stages, "_REPOSITORY", tmp_path)
    with pytest.raises(TaskError, match="setup_model_env.sh moirai`"):
        stages.model_python("moirai2")


def test_the_data_check_describes_both_splits(monkeypatch) -> None:
    import pandas as pd

    def frame(patient: str, glucose: list[float | None]) -> pd.DataFrame:
        return pd.DataFrame({"patient_id": patient, "bg_mM": glucose, "other": 1})

    class _Registry:
        holdout = [5.0, None]

        def __init__(self, **_kwargs):
            pass

        def load_dataset_with_split(self, _dataset):
            return frame("a", [6.0, 7.0]), frame("b", self.holdout)

    monkeypatch.setattr(prepare, "DatasetRegistry", _Registry)
    monkeypatch.setattr(prepare, "current_snapshot", lambda _dataset: "s1")
    report = prepare.check_data("d", "configs")
    assert report["training"]["rows"] == 2
    assert report["holdout"]["share_of_rows_with"] == {"bg_mM": 0.5}
    assert prepare.check_data("d", "configs") == report
    _Registry.holdout = [5.0, 5.1]
    assert prepare.check_data("d", "configs")["content"] != report["content"]
