# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""What a nocturnal evaluation's run manifest records."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from experiments.nocturnal import run_evaluation
from src.models.parameters import ParameterCount


class _Model:
    config = SimpleNamespace(covariate_cols=[])
    supports_probabilistic_forecast = True

    def parameter_count(self) -> ParameterCount:
        return ParameterCount(1234, 1234, "hook")


def test_a_failed_evaluation_still_records_the_parameter_count(
    tmp_path: Path, monkeypatch
) -> None:
    def _fail(*_args, **_kwargs):
        raise RuntimeError("no holdout data")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # main() sets it; restore after
    monkeypatch.setattr(
        run_evaluation,
        "create_model_and_config",
        lambda *_a, **_k: (_Model(), _Model.config),
    )
    monkeypatch.setattr(run_evaluation, "DatasetRegistry", _fail)
    out = tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv", ["run_evaluation", "--model", "tft", "--output-dir", str(out)]
    )
    assert run_evaluation.main() == 1
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["compute"]["n_parameters"] == 1234


def test_a_new_model_is_built_from_only_what_the_yaml_writes(
    tmp_path: Path, monkeypatch
) -> None:
    """The factory fills in the rest, so a YAML that sets no batch size leaves
    a zero-shot model at the inference batch size."""
    seen: dict = {}

    def _create(*_args, **settings):
        seen.update(settings)
        raise RuntimeError("stop here")

    model_yaml = tmp_path / "ttm.yaml"
    model_yaml.write_text("num_epochs: 3\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # main() sets it; restore after
    monkeypatch.setattr(run_evaluation, "create_model_and_config", _create)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_evaluation", "--model", "ttm", "--model-config", str(model_yaml)]
        + ["--output-dir", str(tmp_path / "run")],
    )

    assert run_evaluation.main() == 1

    assert seen["num_epochs"] == 3
    assert "batch_size" not in seen


def test_the_predict_batch_check_builds_from_only_what_the_yaml_writes(
    tmp_path: Path, monkeypatch
) -> None:
    from src.workflows.evaluation import validate_predict_batch

    seen: dict = {}

    def _create(*_args, **settings):
        seen.update(settings)
        raise RuntimeError("stop here")

    model_yaml = tmp_path / "ttm.yaml"
    model_yaml.write_text("num_epochs: 3\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # main() sets it; restore after
    monkeypatch.setattr(validate_predict_batch, "create_model_and_config", _create)
    monkeypatch.setattr(
        sys, "argv", ["prog", "--model", "ttm", "--model-config", str(model_yaml)]
    )

    with pytest.raises(RuntimeError, match="stop here"):
        validate_predict_batch.main()

    assert seen["num_epochs"] == 3
    assert "batch_size" not in seen


def _with_holdout(monkeypatch, holdout: pd.DataFrame) -> None:
    """Let the evaluation run on *holdout*, with a model that loads nothing."""

    class _Registry:
        def __init__(self, **_kwargs):
            pass

        def load_holdout_data_only(self, _dataset):
            return holdout

        def get_patient_demographics(self, _dataset):
            return pd.DataFrame(), pd.DataFrame()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # main() sets it; restore after
    monkeypatch.setattr(
        run_evaluation,
        "create_model_and_config",
        lambda *_a, **_k: (_Model(), _Model.config),
    )
    monkeypatch.setattr(run_evaluation, "DatasetRegistry", _Registry)


def _run(monkeypatch, out: Path, *more: str) -> int:
    argv = ["run_evaluation", "--model", "tft", "--output-dir", str(out), *more]
    monkeypatch.setattr(sys, "argv", argv)
    return run_evaluation.main()


def test_the_patient_limit_reaches_the_evaluation_and_the_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    seen: dict = {}

    def _evaluate(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop here")

    _with_holdout(
        monkeypatch, pd.DataFrame({"patient_id": ["b", "a", "b", "c"], "bg_mM": 6.0})
    )
    monkeypatch.setattr(run_evaluation, "evaluate_nocturnal_forecasting", _evaluate)
    out = tmp_path / "run"
    assert _run(monkeypatch, out, "--patient-limit", "2") == 1
    assert seen["holdout_data"]["patient_id"].tolist() == ["b", "a", "b"]
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["resolved_runtime_config"]["patient_limit"] == 2


def test_a_holdout_without_a_valid_night_is_recorded_as_that(
    tmp_path: Path, monkeypatch
) -> None:
    """Such as the meal anchor for a dataset without carbohydrate data."""
    times = pd.date_range("2024-01-01", periods=600, freq="5min")
    holdout = pd.DataFrame({"datetime": times, "patient_id": "a", "bg_mM": 6.0})
    _with_holdout(monkeypatch, holdout)
    out = tmp_path / "run"
    assert _run(monkeypatch, out, "--anchor", "meal", "--probabilistic") == 0
    summary = json.loads((out / "results_summary.json").read_text())
    assert (summary["total_episodes"], summary["anchor"]) == (0, "meal")
    # Nothing to analyse, so nothing that looks as if there were.
    assert not (out / "episodes.parquet").exists()
    assert not (out / "forecasts.npz").exists()
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["status"] == "success"
