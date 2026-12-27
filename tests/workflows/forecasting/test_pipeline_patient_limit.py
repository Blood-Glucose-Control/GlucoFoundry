# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""``--patient-limit`` keeps the first patients of each dataset for training."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.workflows.forecasting import pipeline


class _Registry:
    def __init__(self, **_kwargs):
        pass

    def load_training_data_only(self, dataset):
        ids = [f"{dataset}_{i}" for i in (1, 0, 2) for _ in range(3)]
        return pd.DataFrame({"patient_id": ids, "bg_mM": range(len(ids))})

    def get_split_metadata(self):
        return {}


def _run(tmp_path, monkeypatch, *flags: str) -> tuple[pd.DataFrame, dict]:
    """The frame the training step gets, and the run's recorded settings."""
    trained: list[pd.DataFrame] = []

    def _train(**kwargs):
        trained.append(kwargs["combined_data"])
        return None, {}, tmp_path / "model.pt"

    monkeypatch.setattr(pipeline, "DatasetRegistry", _Registry)
    monkeypatch.setattr(pipeline, "_is_existing_run_directory", lambda _p: True)
    monkeypatch.setattr(pipeline, "step5_train_model", _train)
    argv = ["--model-type", "tft", "--datasets", "d1", "d2", "--skip-steps"]
    argv += ["1", "2", "4", "6", "7", "--output-dir", str(tmp_path / "run"), *flags]
    assert pipeline.main(argv) == 0
    manifest = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    return trained[0], manifest["resolved_runtime_config"]


def test_keeps_the_first_patients_of_each_dataset(tmp_path, monkeypatch):
    frame, settings = _run(tmp_path, monkeypatch, "--patient-limit", "2")
    assert list(frame["patient_id"].unique()) == ["d1_1", "d1_0", "d2_1", "d2_0"]
    assert settings["patient_limit"] == 2


def test_trains_on_everyone_without_it(tmp_path, monkeypatch):
    frame, settings = _run(tmp_path, monkeypatch)
    assert frame["patient_id"].nunique() == 6
    assert settings["patient_limit"] is None


def test_rejects_a_limit_below_one(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="patient_limit"):
        _run(tmp_path, monkeypatch, "--patient-limit", "0")
