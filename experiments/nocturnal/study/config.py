# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The study config: one file that every stage of the nocturnal study reads.

It lists the models, their input sets, the datasets, the tuning budget, the
window lengths and the seeds. Two sets of values are not described here but
handed on as written, so a change to them needs no change to this module:

- ``search_space`` goes to the model family's sweep, which knows its own
  bounds (``experiments/nocturnal/hpo/<model>/search_space.py``);
- ``settings`` goes to the model's own config schema.

:func:`load_study_config` checks the whole file before any stage starts, so a
misspelt bound or an input set a model cannot use fails in a second and not
after a sweep.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Optional

import optuna
from optuna.storages import InMemoryStorage
from pydantic import Field, ValidationInfo, field_validator, model_validator

from experiments.nocturnal.episodes import anchor_label, parse_anchor
from experiments.nocturnal.hpo._shared.covariates import (
    INPUT_SET_COLUMNS,
    covariates_for_input_set,
)
from experiments.nocturnal.hpo._shared.data import ValidationSplitConfig
from src.config.schemas import MODEL_REGISTRY, build_model_runtime_config
from src.config.schemas.base import BaseConfigSchema
from src.config.schemas.loader import load_yaml_as_schema
from src.data.versioning.dataset_registry import DatasetRegistry
from src.experiments.registry import get_experiment_paths

EXPERIMENT = "nocturnal"
_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
#: Settings the study decides itself, so ``settings`` must not name them.
_STUDY_OWNED_SETTINGS = ("covariate_cols", "forecast_length", "past_covariate_dim")


def _unique(values: list[str], what: str) -> list[str]:
    repeated = sorted({v for v in values if values.count(v) > 1})
    if repeated:
        raise ValueError(f"{what} listed more than once: {repeated}")
    return values


class SeedsSchema(BaseConfigSchema):
    """Every seed the study can set. Training itself takes none."""

    #: Which training patients make the sweeps' validation split.
    validation_split: int = Field(default=ValidationSplitConfig().seed)
    #: The Optuna sampler. The engine adds the worker's process id, so parallel
    #: workers differ and a sweep is not repeatable trial for trial.
    sampler: Optional[int] = Field(default=None)
    #: The analyses' bootstrap.
    bootstrap: int = Field(default=0, ge=0)


class TuningSchema(BaseConfigSchema):
    """The search budget, the same for every input set of a model."""

    #: Finished trials (complete, pruned or failed) per model and input set.
    max_trials: int = Field(gt=0)
    #: ``ValidationSplitConfig`` settings other than the seed.
    validation: dict[str, Any] = Field(default_factory=dict)

    @field_validator("validation")
    @classmethod
    def _known_split_settings(cls, value: dict[str, Any]) -> dict[str, Any]:
        if "seed" in value:
            raise ValueError("set the split's seed as seeds.validation_split")
        ValidationSplitConfig.from_config(value)
        return value


class EvaluationSchema(BaseConfigSchema):
    """How the final models are scored on the holdout."""

    #: The anchor of the main results.
    anchor: str = Field(default="00:00", min_length=1)
    #: More anchors, scored only for the anchor robustness analysis.
    robustness_anchors: list[str] = Field(default_factory=list)
    #: DILATE shape metrics; their cost grows with the square of the horizon.
    dilate: bool = Field(default=True)

    @model_validator(mode="after")
    def _distinct_anchors(self) -> "EvaluationSchema":
        labels = [anchor_label(parse_anchor(a)) for a in self.anchors]
        _unique(labels, "anchors")
        return self

    @property
    def anchors(self) -> list[str]:
        return [self.anchor, *self.robustness_anchors]


class AnalysisSchema(BaseConfigSchema):
    """Settings the analyses share."""

    #: Every other model is compared with this one, on its first input set.
    reference_model: str = Field(min_length=1)
    n_boot: int = Field(default=10000, gt=0)


class ModelSchema(BaseConfigSchema):
    """One model of the study, with one arm per input set."""

    model: str = Field(min_length=1)
    input_sets: list[str] = Field(default=["glucose"], min_length=1)
    #: ``false``: no sweep. The arm uses ``settings`` as they are, and is
    #: trained only if they ask for it.
    tune: bool = Field(default=True)
    max_trials: Optional[int] = Field(default=None, gt=0)
    search_space: dict[str, Any] = Field(default_factory=dict)
    #: Model settings, by the names of the model's own config schema. With a
    #: sweep they are fixed for every trial.
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        if value not in MODEL_REGISTRY:
            raise ValueError(
                f"unknown model {value!r}; choose from {sorted(MODEL_REGISTRY)}"
            )
        return value

    @field_validator("input_sets")
    @classmethod
    def _known_input_sets(cls, value: list[str], info: ValidationInfo) -> list[str]:
        for input_set in _unique(value, "input_sets"):
            if "model" in info.data:
                covariates_for_input_set(input_set, info.data["model"])
        return value

    @field_validator("settings")
    @classmethod
    def _no_study_owned_settings(cls, value: dict[str, Any]) -> dict[str, Any]:
        owned = sorted(set(value) & set(_STUDY_OWNED_SETTINGS))
        if owned:
            raise ValueError(
                f"{owned} follow from the study's forecast_length and input_sets"
            )
        return value

    @model_validator(mode="after")
    def _tuned_or_fixed(self) -> "ModelSchema":
        if not self.tune:
            unread = [n for n in ("max_trials", "search_space") if getattr(self, n)]
            if unread:
                raise ValueError(f"{unread} mean nothing with tune: false")
            build_model_runtime_config(self.model, dict(self.settings))
            return self
        if not _sweep_module(self.model, "study.py").is_file():
            raise ValueError(
                f"{self.model} has no sweep under experiments/nocturnal/hpo; "
                "give its settings and tune: false"
            )
        point = _sample_point(self.model, self.search_space)
        tuned = sorted(set(self.settings) & set(point))
        if tuned:
            raise ValueError(
                f"settings {tuned} are chosen by the sweep of {self.model}; "
                "narrow them in search_space"
            )
        build_model_runtime_config(self.model, {**self.settings, **point})
        return self


class StudyConfigSchema(BaseConfigSchema):
    """The study config file."""

    #: Names the study's folders, so two studies never share one.
    name: str
    datasets: list[str] = Field(min_length=1)
    holdout_config_dir: str = Field(default="configs/data/holdout_10pct", min_length=1)
    forecast_length: int = Field(gt=0)
    #: History an episode needs. At least the longest context any model may
    #: use, so that every model is scored on the same episodes.
    episode_context_length: int = Field(gt=0)
    #: Keep only the first N patients of each dataset, in tuning, training and
    #: evaluation. For smoke runs.
    patient_limit: Optional[int] = Field(default=None, gt=0)
    seeds: SeedsSchema = Field(default_factory=SeedsSchema)
    tuning: TuningSchema
    evaluation: EvaluationSchema = Field(default_factory=EvaluationSchema)
    analysis: AnalysisSchema
    models: list[ModelSchema] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _folder_name(cls, value: str) -> str:
        if not _NAME_RE.fullmatch(value):
            raise ValueError("use lower-case letters, digits, '-' and '_'")
        return value

    @field_validator("datasets")
    @classmethod
    def _distinct_datasets(cls, value: list[str]) -> list[str]:
        return _unique(value, "datasets")

    @model_validator(mode="after")
    def _consistent(self) -> "StudyConfigSchema":
        names = [entry.model for entry in self.models]
        # Runs are labelled by model and input set, so a second entry for a
        # model would be pooled with the first in every table.
        _unique(names, "models")
        if self.analysis.reference_model not in names:
            raise ValueError(
                f"analysis.reference_model {self.analysis.reference_model!r} is "
                "not one of the study's models"
            )
        for entry in self.models:
            longest = max_context_length(entry)
            if longest > self.episode_context_length:
                raise ValueError(
                    f"{entry.model} may use a context of {longest} steps, more "
                    f"than episode_context_length {self.episode_context_length}; "
                    "models would be scored on different episodes"
                )
        return self


def _sweep_module(model: str, filename: str) -> Path:
    return get_experiment_paths(EXPERIMENT).root / "hpo" / model / filename


def _bounds(model: str, search_space: dict[str, Any]) -> Any:
    """The family's search-space bounds with *search_space* applied."""
    study = importlib.import_module(f"experiments.nocturnal.hpo.{model}.study")
    try:
        return study.SPEC.build_bounds({"search_space": search_space})
    except TypeError as exc:
        raise ValueError(f"search_space of {model}: {exc}") from exc


def _sample_point(model: str, search_space: dict[str, Any]) -> dict[str, Any]:
    """One configuration as a trial of the family's sweep would draw it."""
    verbosity = optuna.logging.get_verbosity()
    # Optuna announces every new study, and this one is thrown away.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        trial = optuna.create_study(storage=InMemoryStorage()).ask()
    finally:
        optuna.logging.set_verbosity(verbosity)
    return _bounds(model, search_space).suggest(trial)


def max_context_length(entry: ModelSchema) -> int:
    """The longest context *entry* can end up with."""
    if not entry.tune:
        config = build_model_runtime_config(entry.model, dict(entry.settings))
        return int(config["context_length"])
    bounds = _bounds(entry.model, entry.search_space)
    if hasattr(bounds, "context_max"):
        return int(bounds.context_max)
    return max(int(c) for c in bounds.context_choices)


@dataclass(frozen=True)
class Arm:
    """One model with one input set: what one sweep tunes and one model is."""

    model: str
    input_set: str
    tune: bool
    max_trials: int
    search_space: dict[str, Any]
    settings: dict[str, Any]

    @property
    def name(self) -> str:
        return f"{self.model}/{self.input_set}"

    @property
    def covariate_cols(self) -> list[str]:
        return list(INPUT_SET_COLUMNS[self.input_set])


@dataclass(frozen=True)
class StudyConfig:
    """A checked study config, and where its outputs go."""

    path: Path
    schema: StudyConfigSchema

    @cached_property
    def arms(self) -> list[Arm]:
        """Every arm of the study, in the order of the file."""
        return [
            Arm(
                model=entry.model,
                input_set=input_set,
                tune=entry.tune,
                max_trials=entry.max_trials or self.schema.tuning.max_trials,
                search_space=dict(entry.search_space),
                settings=dict(entry.settings),
            )
            for entry in self.schema.models
            for input_set in entry.input_sets
        ]

    @property
    def results(self) -> Path:
        """``results/studies/<name>``: everything but model weights."""
        root = get_experiment_paths(EXPERIMENT).results
        return root / "studies" / self.schema.name

    @property
    def trained_models(self) -> Path:
        """``trained_models/studies/<name>``: model weights."""
        root = get_experiment_paths(EXPERIMENT).trained_models
        return root / "studies" / self.schema.name


def load_study_config(path: str | Path) -> StudyConfig:
    """Read and check a study config.

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: When a value is wrong, naming where.
    """
    path = Path(path)
    schema = load_yaml_as_schema(path, StudyConfigSchema)
    registry = DatasetRegistry(holdout_config_dir=schema.holdout_config_dir)
    missing = [d for d in schema.datasets if registry.get_holdout_config(d) is None]
    if missing:
        raise ValueError(
            f"{path}: no holdout config in {schema.holdout_config_dir} for {missing}"
        )
    return StudyConfig(path=path, schema=schema)
