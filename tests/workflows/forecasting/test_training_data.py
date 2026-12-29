"""The workflow hands ``fit()`` the glucose that was recorded (#338)."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest

from experiments.nocturnal.hpo._shared import data as sweep_data
from experiments.nocturnal.hpo._shared import objective as sweep_objective
from experiments.nocturnal.hpo._shared.data import PATIENT_COL, TIME_COL
from src.models.base import BaseTimeSeriesFoundationModel, ModelConfig, TrainingBackend
from src.workflows.forecasting import pipeline

STEPS = 700
SHORT_GAP = slice(100, 109)  # 45 minutes
LONG_GAP = slice(300, 340)
RECORDED = ("bg_mM", "hr_bpm", "step_count", "calories", "iob")


def _dataset(name: str) -> pd.DataFrame:
    """Two participants, with gaps in glucose and in everything else."""
    frames = []
    for number in (1, 2):
        frame = pd.DataFrame(
            {
                "patient_id": f"{name}_{number}",
                "datetime": pd.date_range("2024-01-01", periods=STEPS, freq="5min"),
                "bg_mM": 7 + number + np.sin(np.arange(STEPS) / 20),
                "hr_bpm": 60.0 + np.arange(STEPS) % 40,
                "step_count": np.arange(STEPS) % 7 * 1.0,
                "calories": 1.0 + np.arange(STEPS) % 3,
                "iob": np.arange(STEPS) % 50 / 10,
            }
        )
        for column in RECORDED:
            values = frame[column].to_numpy(copy=True)
            values[SHORT_GAP] = values[LONG_GAP] = np.nan
            # So one participant ends without a value and the next starts without.
            values[:5] = values[-5:] = np.nan
            frame[column] = values
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class _Registry:
    def __init__(self, holdout_config_dir: str) -> None:
        pass

    def load_training_data_only(self, dataset_name: str) -> pd.DataFrame:
        return _dataset(dataset_name)

    def get_split_metadata(self) -> dict:
        return {}


@pytest.fixture(autouse=True)
def made_up_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "DatasetRegistry", _Registry)
    monkeypatch.setattr(sweep_data, "DatasetRegistry", _Registry)


def test_the_workflow_fills_nothing() -> None:
    combined = pipeline.step3_load_training_data(["d1", "d2"], "unused")

    expected = pd.concat([_dataset("d1"), _dataset("d2")], ignore_index=True)
    for column in RECORDED:
        np.testing.assert_array_equal(combined[column], expected[column])


class _Recorder(BaseTimeSeriesFoundationModel):
    """A model that keeps the series it was given to train on."""

    training_backend = TrainingBackend.CUSTOM
    supports_zero_shot = False

    def _initialize_model(self) -> None:
        self.series: dict[tuple[str, pd.Timestamp], pd.DataFrame] = {}

    def _prepare_training_data(self, data):
        raise NotImplementedError

    def _train_model(self, data, output_dir, **kwargs):
        for series in data.train + data.early_stopping:
            start = series.frame.index[0]
            self.series[series.patient_id, start] = series.frame[["bg_mM", "iob"]]
        return {"train_metrics": {}}

    def _predict(self, data, quantile_levels=None, **kwargs):
        raise NotImplementedError

    def _save_checkpoint(self, output_dir):
        pass

    def _load_checkpoint(self, model_dir):
        pass


def _recorder() -> _Recorder:
    return _Recorder(ModelConfig(context_length=100, forecast_length=20))


def _workflow_series(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> dict:
    model = _recorder()
    monkeypatch.setattr(pipeline, "create_model", lambda *a, **k: model)
    monkeypatch.setattr(pipeline, "phase_evaluate_and_plot", lambda **k: None)
    table = pipeline.step3_load_training_data(["d1"], "unused")
    pipeline.step5_train_model("tft", table, ["d1"], [], "unused", str(tmp_path))
    return model.series


def _sweep_series(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> dict:
    model = _recorder()
    monkeypatch.setattr(sweep_objective, "build_trial_model", lambda *a, **k: model)
    monkeypatch.setattr(
        sweep_objective,
        "evaluate_nocturnal_forecasting",
        lambda **k: {"overall_wql": 0.0},
    )
    config = {
        "datasets": ["d1"],
        # One participant for validation, the other one whole.
        "validation": {"patient_percentage": 0.5, "temporal_percentage": 0},
    }
    data = sweep_data.build_data({"data": config})

    class _Bounds:
        def suggest(self, trial):
            return {"context_length": 100}

    objective = sweep_objective.NocturnalObjective(
        data, _Bounds(), tmp_path, model_type="tft", forecast_length=20
    )
    objective(optuna.create_study().ask())
    return model.series


def test_the_workflow_and_a_sweep_train_on_the_same_series(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    workflow = _workflow_series(monkeypatch, tmp_path / "workflow")
    sweep = _sweep_series(monkeypatch, tmp_path / "sweep")

    table = _dataset("d1").set_index([PATIENT_COL, TIME_COL])["bg_mM"]
    (participant,) = {patient_id for patient_id, _ in sweep}
    times = table[participant].index
    # The short gap is filled, the long one splits the record.
    assert set(sweep) == {(participant, times[5]), (participant, times[340])}
    for key, frame in sweep.items():
        pd.testing.assert_frame_equal(workflow[key], frame)
