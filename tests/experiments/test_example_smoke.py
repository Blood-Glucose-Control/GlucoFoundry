# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""End-to-end smoke tests for the self-contained ``example`` experiment.

These run on the base dependencies (no model-family venv, no downloads) and
guard the reproducibility path exercised by ``reproducibility.yml``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from experiments.example.baselines import carry_forward
from experiments.example.data import make_synthetic_cgm
from experiments.example.episodes import build_episodes
from experiments.example.eval import evaluate
from experiments.example.run import main as run_main


def test_build_episodes_shapes() -> None:
    data = make_synthetic_cgm(num_patients=2, days=1, seed=0)
    one_patient = data[data["patient_id"] == "p00"]
    units, metadata = build_episodes(one_patient, context_length=64, forecast_length=12)
    assert units, "expected at least one window"
    assert units[0]["context"].shape == (64,)
    assert units[0]["target"].shape == (12,)
    assert metadata["num_units"] == len(units)


def test_evaluate_returns_finite_metrics() -> None:
    data = make_synthetic_cgm(num_patients=2, days=1, seed=0)
    metrics = evaluate(carry_forward, data, context_length=64, forecast_length=12)
    assert metrics["num_units"] > 0
    assert metrics["rmse"] >= 0.0 and metrics["mae"] >= 0.0
    assert math.isfinite(metrics["rmse"]) and math.isfinite(metrics["mae"])


def test_smoke_run_writes_artifacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GLUCOFOUNDRY_ARTIFACTS_ROOT", str(tmp_path))
    exit_code = run_main(["--seed", "0", "--num-patients", "2", "--days", "1"])
    assert exit_code == 0

    metrics_files = list((tmp_path / "example" / "results").rglob("metrics.json"))
    assert metrics_files, "smoke run must produce a metrics.json artifact"

    payload = json.loads(metrics_files[0].read_text(encoding="utf-8"))
    assert payload["model"] == "carry_forward"
    assert payload["dataset"] == "synthetic"
    assert payload["num_units"] > 0

    run_dir = metrics_files[0].parent
    assert (run_dir / "predictions.csv").is_file()
    assert (
        tmp_path / "example" / "results" / "example_forecasting" / "summary.csv"
    ).is_file()
