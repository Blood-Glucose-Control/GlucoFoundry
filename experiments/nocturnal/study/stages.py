# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The stages of the nocturnal study, from raw data to scored forecasts.

Each function named after a stage makes that stage's tasks from the study
config. What a task does is the command the stage stands for: the model
family's sweep, ``export_best``, the forecasting workflow, ``run_evaluation``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import optuna
import yaml

from experiments.nocturnal.analyse import ANALYSES
from experiments.nocturnal.covariates import run_model_label
from experiments.nocturnal.episodes import anchor_label, parse_anchor
from experiments.nocturnal.figures import FIGURES
from experiments.nocturnal.hpo._shared.objective import (
    config_accepts_covariates,
    config_has_covariate_dim,
)
from experiments.nocturnal.hpo.export_best import (
    build_export,
    evaluation_flags,
    select_trial,
    write_export,
)
from experiments.nocturnal.study.config import Arm, StudyConfig
from experiments.nocturnal.study.prepare import current_snapshot
from src.config.schemas import MODEL_REGISTRY
from src.experiments.registry import experiments_root
from src.workflows.forecasting.modeling import load_model_config_from_yaml
from src.workflows.hpo.budget import counted_trials, summarize_budget
from src.workflows.hpo.engine import _build_storage
from src.workflows.study.runner import Attempt
from src.workflows.study.tasks import Result, Stage, Study, Task, TaskError

_REPOSITORY = experiments_root().parent

#: The virtual environment of each model that does not have one of its own
#: name, as ``scripts/setup_model_env.sh`` builds them.
_SHARED_VENVS = {
    **dict.fromkeys(
        (
            "chronos2",
            "deepar",
            "gbm",
            "naive_baseline",
            "patchtst",
            "statistical",
            "tft",
            "tide",
        ),
        "autogluon",
    ),
    "moirai2": "moirai",
    "tsmixer": "darts",
}

STAGES = {
    "prepare": "check the environments and the data, and build the data caches",
    "tune": "search each model's settings on a validation split",
    "export": "write the best settings of each search as a model config",
    "retrain": "train each model with its best settings on all training data",
    "evaluate": "score each trained model on the holdout",
    "analyse": "write the study's tables and figures",
}


def model_python(model: str) -> Path:
    """The interpreter of *model*'s environment.

    Raises:
        TaskError: When the environment has not been built.
    """
    venv = _SHARED_VENVS.get(model, model)
    python = _REPOSITORY / ".venvs" / venv / "bin" / "python"
    if not python.exists():
        raise TaskError(
            f"{model} has no environment; build it with "
            f"`source scripts/setup_model_env.sh {venv}`"
        )
    return python


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _emptied(folder: Path) -> Path:
    """*folder* without the tables of an earlier run."""
    if folder.is_dir():
        shutil.rmtree(folder)
    return folder


def _run_with_manifest(
    attempt: Attempt, run_dir: Path, command: Sequence[object], env: Mapping[str, str]
) -> None:
    """Run a command that writes a run manifest, and fail with its message."""
    path = run_dir / "run_manifest.json"
    try:
        attempt.run(command, env=env)
    except TaskError as exc:
        if path.is_file():
            message = json.loads(path.read_text(encoding="utf-8"))["failure_message"]
            if message:
                raise TaskError(message) from exc
        raise


class NocturnalStages:
    """Makes the tasks of one study. Later stages refer to earlier ones' tasks."""

    def __init__(self, config: StudyConfig):
        self.config = config
        self.schema = config.schema

    def _folder(self, stage: str, *names: str) -> Path:
        return self.config.results.joinpath(stage, *names)

    def _weights(self, arm: Arm) -> Path:
        return self.config.trained_models / arm.model / arm.input_set

    def study(self) -> Study:
        self.data = {d: self._data_task(d) for d in self.schema.datasets}
        models = dict.fromkeys(arm.model for arm in self.config.arms)
        self.environments = {m: self._environment_task(m) for m in models}
        tuned = [arm for arm in self.config.arms if arm.tune]
        self.tuned = {arm.name: self._tune_task(arm) for arm in tuned}
        self.exported = {a.name: self._export_task(a) for a in self.config.arms}
        self.trained = {a.name: self._retrain_task(a) for a in self.config.arms}
        self.evaluated = [
            self._evaluate_task(arm, dataset, anchor)
            for anchor in self.schema.evaluation.anchors
            for arm in self.config.arms
            for dataset in self.schema.datasets
        ]
        self.analysed = {name: self._analysis_task(name) for name in ANALYSES}
        tasks: dict[str, list[Task]] = {
            "prepare": [*self.data.values(), *self.environments.values()],
            "tune": list(self.tuned.values()),
            "export": list(self.exported.values()),
            "retrain": list(self.trained.values()),
            "evaluate": self.evaluated,
            "analyse": [
                *self.analysed.values(),
                *(self._figure_task(name) for name in FIGURES),
            ],
        }
        stages = [Stage(name, STAGES[name], tasks[name]) for name in STAGES]
        return Study(self.schema.name, stages)

    # -- prepare ---------------------------------------------------------------

    def _data_task(self, dataset: str) -> Task:
        def work(attempt: Attempt) -> Result:
            report = attempt.folder / "data.json"
            attempt.run(
                [sys.executable, "-m", "experiments.nocturnal.study.prepare"]
                + ["data", dataset, self.schema.holdout_config_dir, report]
            )
            values = json.loads(report.read_text(encoding="utf-8"))
            return Result(values, {"report": report}, version=values["content"])

        def rebuilt(values: Mapping[str, Any]) -> str:
            if current_snapshot(dataset) == values["snapshot"]:
                return ""
            return "the data cache was rebuilt since"

        holdout = Path(self.schema.holdout_config_dir, f"{dataset}.yaml")
        return Task(
            stage="prepare",
            name=f"data/{dataset}",
            folder=self._folder("prepare", "data", dataset),
            work=work,
            settings={"holdout_config": _file_digest(_REPOSITORY / holdout)},
            labels={"dataset": dataset},
            outdated_by=rebuilt,
        )

    def _environment_task(self, model: str) -> Task:
        def work(attempt: Attempt) -> Result:
            attempt.run(
                [model_python(model), "-m", "experiments.nocturnal.study.prepare"]
                + ["model", model]
            )
            # The same version each time: checking an environment again does
            # not make the work done in it outdated.
            return Result(version="ready")

        return Task(
            stage="prepare",
            name=f"model/{model}",
            folder=self._folder("prepare", "model", model),
            work=work,
            labels={"model": model},
        )

    # -- tune ------------------------------------------------------------------

    def _sweep_config(self, arm: Arm) -> dict[str, Any]:
        """The family's sweep config, apart from where it writes."""
        seeds, tuning = self.schema.seeds, self.schema.tuning
        return {
            "study_name": f"{self.schema.name}_{arm.model}_{arm.input_set}",
            "max_trials": arm.max_trials,
            "input_set": arm.input_set,
            "search_space": arm.search_space,
            "model_settings": arm.settings,
            "sampler": {"type": "tpe", "seed": seeds.sampler},
            "data": {
                "datasets": self.schema.datasets,
                "holdout_config_dir": self.schema.holdout_config_dir,
                "forecast_length": self.schema.forecast_length,
                "patient_limit": self.schema.patient_limit,
                "validation": {**tuning.validation, "seed": seeds.validation_split},
            },
        }

    def _tune_task(self, arm: Arm) -> Task:
        sweep = self._sweep_config(arm)

        def work(attempt: Attempt) -> Result:
            journal = attempt.folder / "optuna.journal"
            config = attempt.folder / "sweep.yaml"
            output_root = self.config.trained_models / "trials" / arm.name
            where = {"storage": str(journal), "output_root": str(output_root)}
            config.write_text(yaml.safe_dump({**sweep, **where}, sort_keys=False))
            worker = [
                *(model_python(arm.model), "-m"),
                *(f"experiments.nocturnal.hpo.{arm.model}.study", "run"),
                # Until the study has max_trials, whoever ran them.
                *("--config", config, "--n-trials", 0),
            ]
            attempt.run(*[worker for _ in attempt.gpus])

            storage = _build_storage({"storage": str(journal)})
            study = optuna.load_study(study_name=sweep["study_name"], storage=storage)
            counted = counted_trials(study)
            if counted < arm.max_trials:
                raise TaskError(f"only {counted} of {arm.max_trials} trials ran")
            trials = summarize_budget(study)["n_trials_by_state"]
            try:
                best = study.best_trial
            except ValueError:
                raise TaskError(
                    f"none of the {counted} trials succeeded, and the budget is "
                    f"spent. Find the cause in the log, then delete "
                    f"{attempt.folder} to search again"
                ) from None
            values = {"trials": trials, "best_trial": best.number, "wql": best.value}
            return Result(values, {"journal": journal})

        return Task(
            stage="tune",
            name=arm.name,
            folder=self._folder("tune", arm.model, arm.input_set),
            work=work,
            settings=sweep,
            needs=(self.environments[arm.model], *self.data.values()),
            labels={"model": arm.model, "input_set": arm.input_set},
            redo_when_outdated=False,
        )

    # -- export ----------------------------------------------------------------

    def _export_task(self, arm: Arm) -> Task:
        def work(attempt: Attempt) -> Result:
            config = attempt.folder / "model.yaml"
            if arm.tune:
                facts = self._export_best(attempt, arm, config)
            else:
                facts = self._export_fixed(arm, config)
            values = {
                "fitted": bool(facts["fitted"]),
                "evaluation_flags": evaluation_flags(facts),
            }
            version = _file_digest(config)
            return Result(values, {"config": config}, version=version)

        return Task(
            stage="export",
            name=arm.name,
            folder=self._folder("export", arm.model, arm.input_set),
            work=work,
            # The settings of a tuned arm are those of its sweep.
            settings={} if arm.tune else self._fixed_settings(arm),
            needs=(self.tuned[arm.name],) if arm.tune else (),
            labels={"model": arm.model, "input_set": arm.input_set},
        )

    def _export_best(self, attempt: Attempt, arm: Arm, out: Path) -> dict[str, Any]:
        journal = str(attempt.output(self.tuned[arm.name], "journal"))
        study = optuna.load_study(
            study_name=self._sweep_config(arm)["study_name"],
            storage=_build_storage({"storage": journal}),
        )
        export = build_export(study, select_trial(study), storage=journal)
        write_export(export, out)
        return export["provenance"]

    def _fixed_settings(self, arm: Arm) -> dict[str, Any]:
        """The model config of an arm without a sweep, completed as a trial's."""
        settings = {**arm.settings, "forecast_length": self.schema.forecast_length}
        if config_accepts_covariates(arm.model):
            settings["covariate_cols"] = arm.covariate_cols
        if config_has_covariate_dim(arm.model):
            settings["past_covariate_dim"] = len(arm.covariate_cols)
        return settings

    def _export_fixed(self, arm: Arm, out: Path) -> dict[str, Any]:
        settings = self._fixed_settings(arm)
        out.write_text(
            f"# {arm.name} of the study {self.schema.name}: fixed settings, no sweep.\n"
            + yaml.safe_dump(settings, sort_keys=True),
            encoding="utf-8",
        )
        full = load_model_config_from_yaml(str(out), model_type=arm.model)
        pretrained = MODEL_REGISTRY[arm.model].zero_shot
        return {
            "model_type": arm.model,
            "context_length": full["context_length"],
            "forecast_length": self.schema.forecast_length,
            "covariate_cols": arm.covariate_cols,
            # As the sweeps decide it (hpo/_shared/objective.py: should_fit).
            "fitted": not pretrained or settings.get("training_mode") == "fine_tune",
        }

    # -- retrain ---------------------------------------------------------------

    def _retrain_task(self, arm: Arm) -> Task:
        exported = self.exported[arm.name]

        def work(attempt: Attempt) -> Result:
            if not attempt.values(exported)["fitted"]:
                attempt.log.write("a pretrained model used as it is; no training\n")
                return Result({"run_id": None}, version="pretrained")
            # Named as the workflow names its own run folders, so it writes here.
            run_dir = self._weights(arm) / f"RID{attempt.stamp}_forecasting_workflow"
            run_dir = run_dir.with_name(f"study_{run_dir.name}")
            run_id = "_".join(
                (self.schema.name, "retrain", arm.model, arm.input_set, attempt.stamp)
            )
            command = [
                *(model_python(arm.model), "-m", "src.workflows.forecasting.pipeline"),
                *("--model-type", arm.model, "--datasets", *self.schema.datasets),
                *("--config-dir", self.schema.holdout_config_dir),
                *("--model-config", attempt.output(exported, "config")),
                # Only the training: the evaluate stage does the scoring.
                *("--skip-steps", 4, 6, 7, "--output-dir", run_dir),
            ]
            if self.schema.patient_limit:
                command += ["--patient-limit", self.schema.patient_limit]
            _run_with_manifest(attempt, run_dir, command, {"RUN_ID": run_id})
            return Result({"run_id": run_id}, {"checkpoint": run_dir / "model.pt"})

        return Task(
            stage="retrain",
            name=arm.name,
            folder=self._folder("retrain", arm.model, arm.input_set),
            work=work,
            settings={
                "datasets": self.schema.datasets,
                "patient_limit": self.schema.patient_limit,
            },
            needs=(
                self.environments[arm.model],
                *self.data.values(),
                exported,
            ),
            labels={"model": arm.model, "input_set": arm.input_set},
        )

    # -- evaluate --------------------------------------------------------------

    def _evaluate_task(self, arm: Arm, dataset: str, anchor: str) -> Task:
        evaluation = self.schema.evaluation
        exported, trained = self.exported[arm.name], self.trained[arm.name]
        label = anchor_label(parse_anchor(anchor))

        def work(attempt: Attempt) -> Result:
            run_dir = attempt.folder / f"run_{attempt.stamp}"
            command = [
                *(
                    model_python(arm.model),
                    "-m",
                    "experiments.nocturnal.run_evaluation",
                ),
                *attempt.values(exported)["evaluation_flags"],
                *("--model-config", attempt.output(exported, "config")),
                *("--dataset", dataset, "--anchor", anchor),
                *("--config-dir", self.schema.holdout_config_dir),
                *("--episode-context-length", self.schema.episode_context_length),
                *("--probabilistic", "--cuda-device", attempt.gpus[0]),
                *("--output-dir", run_dir),
            ]
            if not evaluation.dilate:
                command.append("--no-dilate")
            if self.schema.patient_limit:
                command += ["--patient-limit", self.schema.patient_limit]
            run_id = "_".join(
                (self.schema.name, "evaluate", arm.model, arm.input_set)
                + (dataset, label, attempt.stamp)
            )
            env = {"RUN_ID": run_id}
            training = attempt.values(trained)["run_id"]
            if training:
                checkpoint = attempt.output(trained, "checkpoint")
                command += ["--checkpoint", checkpoint]
                env["PARENT_RUN_ID"] = training
            _run_with_manifest(attempt, run_dir, command, env)
            summary = run_dir / "results_summary.json"
            nights = json.loads(summary.read_text(encoding="utf-8"))["total_episodes"]
            return Result({"run_id": run_id, "nights": nights}, {"run": run_dir})

        return Task(
            stage="evaluate",
            name=f"{arm.name}/{dataset}/{label}",
            folder=self._folder("evaluate", arm.model, arm.input_set, dataset, label),
            work=work,
            settings={
                "episode_context_length": self.schema.episode_context_length,
                "patient_limit": self.schema.patient_limit,
                "dilate": evaluation.dilate,
            },
            needs=(
                self.environments[arm.model],
                self.data[dataset],
                exported,
                trained,
            ),
            labels={
                "model": arm.model,
                "input_set": arm.input_set,
                "dataset": dataset,
                "anchor": label,
            },
        )

    # -- analyse ---------------------------------------------------------------

    def _reference(self) -> str:
        """The label the tables give the study's reference model."""
        model = self.schema.analysis.reference_model
        arm = next(arm for arm in self.config.arms if arm.model == model)
        label = run_model_label({"model": arm.model, "input_set": arm.input_set})
        assert label is not None
        return label

    def _analysis_task(self, analysis: str) -> Task:
        main_anchor = anchor_label(parse_anchor(self.schema.evaluation.anchor))
        settings = {
            "reference": self._reference(),
            "baseline_anchor": main_anchor,
            "n_boot": self.schema.analysis.n_boot,
            "seed": self.schema.seeds.bootstrap,
        }
        # The rest pool the runs by model and dataset, so they get one anchor.
        needs = [
            task
            for task in self.evaluated
            if analysis == "anchors" or task.labels["anchor"] == main_anchor
        ]

        def work(attempt: Attempt) -> Result:
            # Such as the meal anchor in a dataset without carbohydrate data.
            empty = [task for task in needs if not attempt.values(task)["nights"]]
            for task in empty:
                attempt.log.write(f"left out: no valid night in {task.name}\n")
            scored = [task for task in needs if task not in empty]
            if not scored:
                raise TaskError("no evaluation has a valid night")
            tables = _emptied(self.config.results / "tables" / analysis)
            flags = [
                part
                for name, value in settings.items()
                for part in (f"--{name.replace('_', '-')}", value)
            ]
            attempt.run(
                [sys.executable, "-m", "experiments.nocturnal.analyse", analysis]
                + ["--output-dir", tables, *flags]
                + [attempt.output(needed, "run") for needed in scored]
            )
            return Result(outputs={"tables": tables})

        return Task(
            stage="analyse",
            name=analysis,
            folder=self._folder("analyse", analysis),
            work=work,
            settings=settings,
            needs=needs,
            labels={"analysis": analysis},
        )

    def _figure_task(self, figure: str) -> Task:
        folder = self.config.results / "figures"

        def work(attempt: Attempt) -> Result:
            for earlier in folder.glob(f"{figure}.*"):
                earlier.unlink()
            attempt.run(
                [sys.executable, "-m", "experiments.nocturnal.figures"]
                + [self.config.results / "tables", "--output-dir", folder]
                + ["--figure", figure]
            )
            # None when the tables have no data for it; the log says so.
            return Result(
                outputs={path.suffix[1:]: path for path in folder.glob(f"{figure}.*")}
            )

        return Task(
            stage="analyse",
            name=f"figures/{figure}",
            folder=self._folder("analyse", "figures", figure),
            work=work,
            needs=[self.analysed[name] for name in FIGURES[figure][1]],
            labels={"analysis": "figures"},
        )
