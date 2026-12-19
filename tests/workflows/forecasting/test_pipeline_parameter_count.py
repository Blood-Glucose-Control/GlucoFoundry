# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The forecasting workflow records the parameter count of its final model."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.models.parameters import ParameterCount
from src.workflows.forecasting import pipeline


class _Loaded:
    def parameter_count(self) -> ParameterCount:
        return ParameterCount(1234, 1234, "hook")


def _manifest_compute(tmp_path: Path, monkeypatch, skip_steps: str) -> dict:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "model.pt").write_text("checkpoint")
    monkeypatch.setattr(pipeline, "_is_existing_run_directory", lambda _p: True)
    monkeypatch.setattr(
        pipeline.ModelFactory, "create_finetune_config", lambda **_k: object()
    )
    monkeypatch.setattr(pipeline, "step6_load_checkpoint", lambda **_k: _Loaded())
    args = pipeline.build_cli_parser().parse_args(
        [
            "--model-type",
            "tft",
            "--datasets",
            "lynch_2022",
            "--output-dir",
            str(run_dir),
            "--skip-steps",
            *skip_steps.split(),
        ]
    )
    assert pipeline.run_with_args(args) == 0
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    return manifest["compute"]


def test_a_checkpoint_loaded_without_training_is_counted(tmp_path, monkeypatch):
    compute = _manifest_compute(tmp_path, monkeypatch, "1 2 3 4 5 7")
    assert compute["n_parameters"] == 1234
    assert compute["parameter_count_method"] == "hook"
    assert compute["parameter_count_reason"] is None


def test_a_run_without_a_model_records_no_count(tmp_path, monkeypatch):
    compute = _manifest_compute(tmp_path, monkeypatch, "1 2 3 4 5 6 7")
    assert compute["n_parameters"] is None
    assert compute["parameter_count_reason"] == "not recorded"


def test_resumed_training_is_timed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "step3_load_training_data",
        lambda *_a, **_k: pd.DataFrame({"bg_mM": [5.0]}),
    )
    monkeypatch.setattr(
        pipeline,
        "step7_resume_training",
        lambda **kwargs: (kwargs["model"], {}, Path("model.pt")),
    )
    compute = _manifest_compute(tmp_path, monkeypatch, "1 2 4 5")
    assert compute["timings"]["resumed_fit_seconds"] >= 0
    assert "fit_seconds" not in compute["timings"]
