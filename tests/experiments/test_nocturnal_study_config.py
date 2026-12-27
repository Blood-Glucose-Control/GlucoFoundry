"""The nocturnal study config: the shipped files load, and mistakes are named (#246)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from experiments.nocturnal.study.config import (
    ModelSchema,
    load_study_config,
    max_context_length,
)
from src.experiments.registry import get_experiment_paths

STUDIES = get_experiment_paths("nocturnal").configs / "studies"
SHIPPED = sorted(STUDIES.glob("*.yaml"))

MINIMAL: Dict[str, Any] = {
    "name": "mini",
    "datasets": ["brown_2019"],
    "forecast_length": 96,
    "episode_context_length": 512,
    "tuning": {"max_trials": 3},
    "analysis": {"reference_model": "naive_baseline"},
    "models": [
        {"model": "naive_baseline", "max_trials": 2},
        {"model": "tft", "input_sets": ["glucose", "iob"]},
    ],
}


def _write(tmp_path: Path, change: Any = None) -> Path:
    config = copy.deepcopy(MINIMAL)
    if change is not None:
        change(config)
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_shipped_configs_load(path):
    config = load_study_config(path)
    assert config.schema.name == path.stem


def test_smoke_covers_every_model_of_the_study():
    models = {
        path.stem: {arm.model for arm in load_study_config(path).arms}
        for path in SHIPPED
    }
    assert models["smoke"] == models["nocturnal"]


def test_an_arm_per_model_and_input_set(tmp_path):
    config = load_study_config(_write(tmp_path))
    assert [(arm.name, arm.max_trials) for arm in config.arms] == [
        ("naive_baseline/glucose", 2),
        ("tft/glucose", 3),
        ("tft/iob", 3),
    ]
    assert config.arms[2].covariate_cols == ["iob"]


def test_outputs_follow_the_artifacts_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GLUCOFOUNDRY_ARTIFACTS_ROOT", str(tmp_path / "scratch"))
    config = load_study_config(_write(tmp_path))
    root = tmp_path / "scratch" / "nocturnal"
    assert config.results == root / "results" / "studies" / "mini"
    assert config.trained_models == root / "trained_models" / "studies" / "mini"


def _model(**entry: Any):
    def change(config: Dict[str, Any]) -> None:
        config["models"][1] = {"model": "tft", **entry}

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(datasets=["no_such_data"]), "no holdout config"),
        (lambda c: c.update(datasets=["brown_2019"] * 2), "more than once"),
        (lambda c: c.update(name="../up"), "name"),
        (lambda c: c.update(learning_rate=1), "learning_rate"),
        (lambda c: c.update(episode_context_length=256), "context of 512"),
        (lambda c: c["analysis"].update(reference_model="ttm"), "'ttm'"),
        (lambda c: c["models"].append({"model": "tft"}), "models listed more than"),
        (lambda c: c["tuning"].update(validation={"seed": 1}), "validation_split"),
        (lambda c: c["tuning"].update(validation={"seeed": 1}), "seeed"),
        (
            lambda c: c.update(evaluation={"robustness_anchors": ["00:00"]}),
            "anchors listed more than once",
        ),
        (_model(model="nope"), "unknown model"),
        (_model(model="ttm"), "no sweep"),
        (_model(model="tide", input_sets=["iob"]), "glucose-only"),
        (_model(input_sets=["iob", "iob"]), "more than once"),
        (_model(search_space={"hiden_dim_choices": [16]}), "hiden_dim_choices"),
        (_model(settings={"max_epoch": 1}), "max_epoch"),
        (_model(settings={"learning_rate": 0.1}), "chosen by the sweep"),
        (_model(settings={"covariate_cols": ["iob"]}), "input_sets"),
        (_model(tune=False, max_trials=3), "mean nothing"),
        (_model(tune=False, settings={"max_epoch": 1}), "max_epoch"),
    ],
)
def test_mistakes_are_named(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_study_config(_write(tmp_path, change))


def test_a_model_without_a_sweep_can_be_given_its_settings():
    entry = ModelSchema(model="ttm", tune=False, settings={"context_length": 512})
    assert max_context_length(entry) == 512
