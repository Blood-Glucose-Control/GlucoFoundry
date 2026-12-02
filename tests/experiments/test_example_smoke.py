# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""End-to-end smoke tests for the self-contained ``example`` experiment.

These run on the base dependencies (no model-family venv, no downloads) and
guard the reproducibility path exercised by ``reproducibility.yml``. The example
now builds the base-dependency ``src/models/baselines`` family (a zero-shot
``naive_last`` baseline and a trained ``linear`` Ridge) through the model
registry.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from experiments.example.data import TARGET_COL, make_synthetic_cgm
from experiments.example.episodes import build_episodes
from experiments.example.eval import evaluate
from experiments.example.run import main as run_main
from src.models.base.registry import ModelRegistry
from src.models.baselines import BaselinesConfig


def _build_baseline(model_name: str) -> object:
    """Build a ``baselines`` variant through the registry (CPU, base deps)."""
    return ModelRegistry.get("baselines")(
        BaselinesConfig(
            model_name=model_name,
            context_length=64,
            forecast_length=12,
            target_col=TARGET_COL,
            use_cpu=True,
        )
    )


def test_build_episodes_shapes_and_stride() -> None:
    data = make_synthetic_cgm(num_patients=2, days=1, seed=0)
    one_patient = data[data["patient_id"] == "p00"]

    units, metadata = build_episodes(one_patient, context_length=64, forecast_length=12)
    assert units, "expected at least one window"
    assert units[0]["context"].shape == (64,)
    assert units[0]["target"].shape == (12,)
    assert metadata["num_units"] == len(units)

    dense, _ = build_episodes(
        one_patient, context_length=64, forecast_length=12, stride=12
    )
    assert len(dense) > len(units), "smaller stride should yield more windows"


def test_linear_baseline_trains_and_predicts(tmp_path: Path) -> None:
    data = make_synthetic_cgm(num_patients=2, days=2, seed=0)
    model = _build_baseline("linear")
    model.fit(data, output_dir=str(tmp_path / "train"))

    context = data[data["patient_id"] == "p00"].head(64)
    prediction = model.predict(
        pd.DataFrame({TARGET_COL: context[TARGET_COL].to_numpy()})
    )
    assert prediction.shape == (12,)
    assert all(math.isfinite(float(v)) for v in prediction)


def test_evaluate_returns_finite_metrics() -> None:
    data = make_synthetic_cgm(num_patients=2, days=1, seed=0)
    model = _build_baseline("naive_last")
    metrics = evaluate(model, data, context_length=64, forecast_length=12)
    assert metrics["num_units"] > 0
    assert metrics["rmse"] >= 0.0 and metrics["mae"] >= 0.0
    assert math.isfinite(metrics["rmse"]) and math.isfinite(metrics["mae"])


def test_smoke_run_writes_artifacts_for_both_models(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GLUCOFOUNDRY_ARTIFACTS_ROOT", str(tmp_path))
    exit_code = run_main(["--seed", "0", "--num-patients", "2", "--days", "2"])
    assert exit_code == 0

    results_root = tmp_path / "example" / "results" / "example_forecasting"
    metrics_files = sorted(results_root.rglob("metrics.json"))
    models = {json.loads(f.read_text(encoding="utf-8"))["model"] for f in metrics_files}
    assert models == {"naive_last", "linear"}

    for metrics_file in metrics_files:
        payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        assert payload["dataset"] == "synthetic"
        assert payload["num_units"] > 0
        assert math.isfinite(payload["rmse"]) and math.isfinite(payload["mae"])
        assert (metrics_file.parent / "predictions.csv").is_file()

    summary_path = results_root / "summary.csv"
    assert summary_path.is_file()
    assert len(pd.read_csv(summary_path)) == 2

    assert (results_root / "64ctx_12fh" / "forecast_comparison.png").is_file()


def test_hpo_study_runs_to_completion(tmp_path: Path, monkeypatch) -> None:
    from experiments.example.hpo.ridge.study import SPEC
    from src.workflows.hpo.engine import run_main as hpo_run_main

    monkeypatch.setenv("GLUCOFOUNDRY_ARTIFACTS_ROOT", str(tmp_path))
    storage = tmp_path / "example_ridge.journal"
    exit_code = hpo_run_main(
        SPEC,
        [
            "run",
            "--n-trials",
            "4",
            "--storage",
            str(storage),
            "--storage-backend",
            "journal",
            "--study-name",
            "example_ridge_test",
            "--smoke",
        ],
    )
    assert exit_code == 0
    assert storage.is_file()
