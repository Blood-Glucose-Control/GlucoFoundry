"""``fit()`` prepares the training data, the same way for every model (#338, #339)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.models.base import BaseTimeSeriesFoundationModel, ModelConfig, TrainingBackend


class _Recorder(BaseTimeSeriesFoundationModel):
    """A model that keeps what it was given to train on."""

    training_backend = TrainingBackend.CUSTOM
    supports_zero_shot = False

    def _initialize_model(self) -> None:
        self.received: Any = None
        self.extra: dict[str, Any] = {}

    def _prepare_training_data(self, data):
        raise NotImplementedError

    def _train_model(self, data, output_dir, **kwargs):
        self.received, self.extra = data, kwargs
        return {"train_metrics": {}}

    def _predict(self, data, quantile_levels=None, **kwargs):
        return np.zeros(self.config.forecast_length)

    def _save_checkpoint(self, output_dir):
        pass

    def _load_checkpoint(self, model_dir):
        pass


def _model(**settings) -> _Recorder:
    settings = {"context_length": 6, "forecast_length": 4, **settings}
    return _Recorder(ModelConfig(**settings))


def _table(people: int = 10, steps: int = 60) -> pd.DataFrame:
    """Glucose is the step number; steps 20 to 24 are missing (25 minutes)."""
    glucose = np.arange(steps, dtype=float)
    glucose[20:25] = np.nan
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": f"p{i}",
                    "datetime": pd.date_range("2024-01-01", periods=steps, freq="5min"),
                    "bg_mM": glucose,
                    "iob": 1.0,
                }
            )
            for i in range(people)
        ],
        ignore_index=True,
    )


def test_fit_hands_the_model_gap_free_series(tmp_path) -> None:
    model = _model()

    model.fit(_table(), output_dir=str(tmp_path))

    assert len(model.received.train) == 9
    assert len(model.received.early_stopping) == 1
    for series in model.received.train + model.received.early_stopping:
        assert series.frame["bg_mM"].tolist() == pytest.approx(list(range(60)))
        assert "iob" in series.frame


def test_fit_uses_the_gap_limit_of_the_config(tmp_path) -> None:
    model = _model(imputation_threshold_mins=20, early_stopping_participants=0)

    model.fit(_table(people=1), output_dir=str(tmp_path))

    assert [len(s.frame) for s in model.received.train] == [20, 35]


def test_a_series_must_be_long_enough_for_the_model(tmp_path) -> None:
    settings = {"imputation_threshold_mins": 0, "early_stopping_participants": 0}
    needs_30 = _model(context_length=26, **settings)
    told_to_keep_36 = _model(min_segment_length=36, **settings)

    needs_30.fit(_table(people=1), output_dir=str(tmp_path))

    assert [len(s.frame) for s in needs_30.received.train] == [35]
    with pytest.raises(ValueError, match="needs 36"):
        told_to_keep_36.fit(_table(people=1), output_dir=str(tmp_path))


def test_a_series_shorter_than_the_model_needs_cannot_be_asked_for(tmp_path) -> None:
    """It would give no windows, and some models would then train on nothing."""
    model = _model(context_length=26, min_segment_length=29)

    with pytest.raises(ValueError, match="min_segment_length is 29.*needs 30"):
        model.fit(_table(), output_dir=str(tmp_path))
    assert model.received is None


def test_two_models_hold_out_the_same_participants(tmp_path) -> None:
    held_out = []
    for context_length in (6, 40):
        model = _model(context_length=context_length, early_stopping_participants=0.3)
        model.fit(_table(), output_dir=str(tmp_path))
        held_out.append({s.patient_id for s in model.received.early_stopping})

    assert held_out[0] == held_out[1]
    assert len(held_out[0]) == 3


def test_the_seed_chooses_who_is_held_out(tmp_path) -> None:
    held_out = []
    for seed in (1, 2):
        model = _model(early_stopping_participants=0.3, early_stopping_seed=seed)
        model.fit(_table(), output_dir=str(tmp_path))
        held_out.append(model.received.early_stopping_participants)

    assert held_out[0] != held_out[1]


def test_fit_reads_the_columns_and_the_interval_the_config_names(tmp_path) -> None:
    table = _table(people=1).rename(
        columns={"patient_id": "who", "datetime": "when", "bg_mM": "glucose"}
    )
    table["when"] = pd.date_range("2024-01-01", periods=60, freq="15min")
    model = _model(
        patient_col="who", time_col="when", target_col="glucose", interval_mins=15
    )

    model.fit(table, output_dir=str(tmp_path))

    # Five missing steps are now 75 minutes, which is over the limit.
    assert [len(s.frame) for s in model.received.train] == [20, 35]


def test_fit_leaves_the_callers_table_alone(tmp_path) -> None:
    """A sweep trains every trial from one table."""
    table = _table()
    before = table.copy(deep=True)

    _model().fit(table, output_dir=str(tmp_path))

    pd.testing.assert_frame_equal(table, before)


def test_fit_passes_other_arguments_on(tmp_path) -> None:
    model = _model()

    model.fit(_table(), output_dir=str(tmp_path), resume_from_checkpoint="here")

    assert model.extra == {"resume_from_checkpoint": "here"}


@pytest.mark.parametrize("data", [{"p0": _table()}, [1.0, 2.0], (1, 2), None])
def test_fit_takes_a_table_and_nothing_else(tmp_path, data) -> None:
    model = _model()

    with pytest.raises(TypeError, match="DataFrame"):
        model.fit(data, output_dir=str(tmp_path))
    assert not model.is_fitted


def test_fit_says_what_the_model_trains_on(tmp_path, capsys) -> None:
    """Printed, because the forecasting workflow silences the loggers in ``src``."""
    table = pd.concat([_table(), _table(1, 8).assign(patient_id="short")])

    _model().fit(table, output_dir=str(tmp_path))

    printed = capsys.readouterr().err
    assert "50 steps filled" in printed
    assert "8 steps dropped" in printed


def test_the_metadata_says_what_the_model_trained_on(tmp_path) -> None:
    model = _model()

    model.fit(_table(), output_dir=str(tmp_path))

    saved = json.loads((tmp_path / "training_metadata.json").read_text())
    assert saved["training_data"] == {
        "participants": 9,
        "series": 9,
        "steps": 9 * 60,
        # Of all ten participants.
        "filled_steps": 10 * 5,
        "dropped_steps": 0,
        "early_stopping_series": 1,
        "early_stopping_participants": model.received.early_stopping_participants,
    }
