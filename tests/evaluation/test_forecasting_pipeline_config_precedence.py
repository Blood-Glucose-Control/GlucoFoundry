"""Tests for forecasting pipeline config precedence behavior."""
# pyright: reportMissingImports=false

from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pytest

from src.workflows.forecasting import pipeline


class FakeModel:
    config = None

    def fit(self, train_data, output_dir):
        del train_data, output_dir
        return {"loss": 0.1}

    def save(self, save_path):
        Path(save_path).write_text("ok", encoding="utf-8")


def _train(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    num_epochs: Optional[int],
    batch_size: Optional[int],
) -> dict[str, Any]:
    """Run step 5 with a YAML of 35 epochs and batch size 256; its settings."""
    monkeypatch.setattr(
        pipeline, "runtime_get_gpu_info", lambda _logger: {"gpu_available": False}
    )
    monkeypatch.setattr(
        pipeline, "create_model", lambda _model_type, _settings: FakeModel()
    )
    monkeypatch.setattr(pipeline, "phase_evaluate_and_plot", lambda **_kwargs: None)
    combined = pd.DataFrame(
        {
            "patient_id": [1],
            "id": [1],
            "datetime": [pd.Timestamp("2025-01-01")],
            "bg_mM": [6.0],
        }
    )

    _, settings, _, _ = pipeline.step5_train_model(
        model_type="ttm",
        combined_data=combined,
        dataset_names=["demo"],
        training_columns=list(combined.columns),
        config_dir="configs/data/holdout_10pct",
        output_dir=tmp_path.as_posix(),
        num_epochs=num_epochs,
        batch_size=batch_size,
        model_config_overrides={"num_epochs": 35, "batch_size": 256},
    )
    return settings


def test_step5_keeps_the_yaml_settings_when_no_cli_override_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _train(monkeypatch, tmp_path, num_epochs=None, batch_size=None)

    assert (settings["num_epochs"], settings["batch_size"]) == (35, 256)


def test_step5_cli_overrides_replace_the_yaml_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _train(monkeypatch, tmp_path, num_epochs=2, batch_size=16)

    assert (settings["num_epochs"], settings["batch_size"]) == (2, 16)


def test_step5_sets_the_device_flags_for_this_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _train(monkeypatch, tmp_path, num_epochs=None, batch_size=None)

    assert (settings["use_cpu"], settings["fp16"]) == (True, False)


def test_device_flags_are_left_out_for_a_model_without_them() -> None:
    settings = pipeline._model_settings("tft", None, gpu_available=True)

    assert settings == {}
