"""TTM trains on the series that ``fit()`` hands it (#338, #339)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config.schemas.model_configs import TTMModelConfigSchema
from src.data.preprocessing.gap_handling import TrainingData, build_training_data

CONTEXT, FORECAST = 16, 4
WINDOW = CONTEXT + FORECAST


def _table(steps: dict[str, int], **columns) -> pd.DataFrame:
    """A participant's glucose counts up from 0, so a value is its step."""
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "patient_id": patient_id,
                    "datetime": pd.date_range("2024-01-01", periods=n, freq="5min"),
                    "bg_mM": np.arange(n, dtype=float),
                }
            )
            for patient_id, n in steps.items()
        ],
        ignore_index=True,
    ).assign(**columns)


def _training_data(table: pd.DataFrame, held_out: float = 0, **settings):
    return build_training_data(
        table,
        early_stopping_participants=held_out,
        **{"min_length": WINDOW, **settings},
    )


@pytest.fixture
def forecaster(monkeypatch: pytest.MonkeyPatch):
    """A forecaster without weights."""
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    monkeypatch.setattr(TTMForecaster, "_initialize_model", lambda self: None)

    def build(**settings) -> TTMForecaster:
        return TTMForecaster(
            TTMConfig(context_length=CONTEXT, forecast_length=FORECAST, **settings)
        )

    return build


def _first_steps(model, loader) -> dict[str, list[int]]:
    """The first step of every window, for each series."""
    (scaler,) = model.preprocessor.target_scaler_dict.values()
    steps: dict[str, list[int]] = {}
    for window in loader.dataset:
        first = scaler.inverse_transform(window["past_values"][:1, :1].numpy())
        steps.setdefault(window["id"][0], []).append(round(float(first[0, 0])))
    return steps


def test_a_series_shorter_than_a_window_is_not_padded(forecaster) -> None:
    """The library fills it up with zeros unless told not to."""
    data = _training_data(_table({"a": WINDOW + 2, "b": WINDOW - 1}), min_length=1)
    model = forecaster()

    train, _, _ = model._prepare_training_data(data)

    assert _first_steps(model, train) == {"a_seg_0": [0, 1, 2]}


def test_the_scaling_comes_from_the_participants_it_learns_from(forecaster) -> None:
    table = _table({"a": 40, "b": 40, "c": 40, "d": 40})
    data = _training_data(table, held_out=0.25)
    held_out = table["patient_id"].isin(data.early_stopping_participants)
    table.loc[held_out, "bg_mM"] += 1000
    data = _training_data(table, held_out=0.25)
    model = forecaster()

    model._prepare_training_data(data)

    (scaler,) = model.preprocessor.target_scaler_dict.values()
    assert scaler.mean_[0] == pytest.approx(table.loc[~held_out, "bg_mM"].mean())


def test_it_trains_on_every_window_by_default(forecaster) -> None:
    data = _training_data(_table({"a": 40, "b": 60}))
    model = forecaster()

    train, _, _ = model._prepare_training_data(data)

    assert model.config.fewshot_percent == 100
    assert TTMModelConfigSchema().fewshot_percent == 100
    assert _first_steps(model, train) == {
        "a_seg_0": list(range(40 - WINDOW + 1)),
        "b_seg_0": list(range(60 - WINDOW + 1)),
    }


def test_fewshot_percent_keeps_the_last_windows_of_each_participant(forecaster) -> None:
    """Counted over all of a participant's series, not in each of them."""
    table = _table({"a": 200, "b": 59})
    gap = (table["patient_id"] == "a") & table["bg_mM"].between(150, 169)
    data = _training_data(table[~gap])
    model = forecaster(fewshot_percent=20)

    train, early_stopping, _ = model._prepare_training_data(data)

    # a: 131 windows, then 11 after the gap. 20% of 142 is 29, rounded up.
    # b: 40 windows, so 8.
    assert _first_steps(model, train) == {
        "a_seg_0": list(range(131 - 18, 131)),
        "a_seg_1": list(range(170, 181)),
        "b_seg_0": list(range(32, 40)),
    }
    assert early_stopping is None


def test_fewshot_percent_leaves_the_held_out_participants_whole(forecaster) -> None:
    data = _training_data(_table({"a": 40, "b": 40}), held_out=0.5)
    model = forecaster(fewshot_percent=10)

    train, early_stopping, _ = model._prepare_training_data(data)

    assert len(train.dataset) == 3
    assert len(early_stopping.dataset) == 40 - WINDOW + 1


@pytest.mark.parametrize("fewshot_percent", [0, 101])
def test_fewshot_percent_has_to_leave_something(fewshot_percent: int) -> None:
    from src.models.ttm import TTMConfig

    with pytest.raises(ValueError, match="fewshot_percent"):
        TTMConfig(fewshot_percent=fewshot_percent)
    with pytest.raises(ValueError, match="fewshot_percent"):
        TTMModelConfigSchema(fewshot_percent=fewshot_percent)


def test_forecasts_are_grouped_by_participant(forecaster) -> None:
    """The preprocessor is saved for predict(), whose data has no series_id."""
    model = forecaster(patient_col="subject", time_col="time")
    table = _table({"a": 40}).rename(
        columns={"patient_id": "subject", "datetime": "time"}
    )

    model._prepare_training_data(
        _training_data(table, patient_col="subject", time_col="time")
    )

    assert model.preprocessor.id_columns == ["subject"]
    assert model.preprocessor.timestamp_column == "time"


def test_a_missing_covariate_is_marked_as_not_observed(forecaster) -> None:
    table = _table({"a": WINDOW}, iob=np.arange(WINDOW, dtype=float))
    table.loc[3, "iob"] = np.nan
    model = forecaster(covariate_cols=["iob"])

    train, _, _ = model._prepare_training_data(_training_data(table))

    (window,) = list(train.dataset)
    observed = window["past_observed_mask"].numpy().astype(bool)
    assert observed[:, 0].all()
    assert np.flatnonzero(~observed[:, 1]).tolist() == [3]


def test_split_config_is_gone() -> None:
    from src.models.ttm import TTMConfig

    split = {"train": 0.8, "val": 0.1, "test": 0.1}
    with pytest.raises(TypeError, match="split_config"):
        TTMConfig(split_config=split)
    with pytest.raises(ValueError, match="split_config"):
        TTMModelConfigSchema(split_config=split)


@pytest.fixture
def record_evaluations(monkeypatch: pytest.MonkeyPatch) -> list[Counter]:
    """How many windows of each series every evaluation used."""
    transformers = pytest.importorskip("transformers")
    evaluations: list[Counter] = []
    evaluate = transformers.Trainer.evaluate

    def record(self, eval_dataset=None, **kwargs):
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        evaluations.append(Counter(window["id"][0] for window in dataset))
        return evaluate(self, eval_dataset=eval_dataset, **kwargs)

    monkeypatch.setattr(transformers.Trainer, "evaluate", record)
    return evaluations


@pytest.mark.parametrize("held_out", [0.5, 0])
def test_the_trained_model_is_scored_on_the_held_out_participants(
    monkeypatch: pytest.MonkeyPatch,
    record_evaluations: list[Counter],
    tmp_path: Path,
    held_out: float,
) -> None:
    from tsfm_public.models.tinytimemixer import (
        TinyTimeMixerConfig,
        TinyTimeMixerForPrediction,
    )

    from src.models.ttm import TTMConfig
    from src.models.ttm import model as ttm_model
    from src.models.ttm.model import TTMForecaster

    monkeypatch.setattr(
        ttm_model,
        "get_model",
        lambda **kwargs: TinyTimeMixerForPrediction(
            TinyTimeMixerConfig(
                context_length=CONTEXT,
                prediction_length=FORECAST,
                patch_length=4,
                patch_stride=4,
                d_model=8,
                decoder_d_model=8,
                num_layers=1,
                decoder_num_layers=1,
            )
        ),
    )
    model = TTMForecaster(
        TTMConfig(
            context_length=CONTEXT,
            forecast_length=FORECAST,
            num_epochs=1,
            early_stopping_participants=held_out,
            use_cpu=True,
            fp16=False,
            dataloader_num_workers=0,
        )
    )
    trained_on: list[TrainingData] = []
    prepare = model._prepare_training_data
    monkeypatch.setattr(
        model,
        "_prepare_training_data",
        lambda data: trained_on.append(data) or prepare(data),
    )

    collected: list = []
    score = model._compute_trainer_metrics
    monkeypatch.setattr(
        model,
        "_compute_trainer_metrics",
        lambda result: collected.append(result.predictions) or score(result),
    )

    metrics = model.fit(_table({"a": 40, "b": 40}), output_dir=str(tmp_path))

    (data,) = trained_on
    if held_out:
        (series,) = data.early_stopping
        assert record_evaluations == [Counter({series.series_id: 40 - WINDOW + 1})]
        assert np.isfinite(metrics["test_metrics"]["eval_loss"])
        # Not the hidden states, which need far more memory than the forecasts.
        (forecasts,) = collected
        assert np.shape(forecasts) == (40 - WINDOW + 1, FORECAST, 1)
    else:
        assert record_evaluations == []
        assert metrics["test_metrics"] == {}
