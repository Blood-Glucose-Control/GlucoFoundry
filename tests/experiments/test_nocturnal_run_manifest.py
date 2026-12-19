# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""What a nocturnal evaluation's run manifest records."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
