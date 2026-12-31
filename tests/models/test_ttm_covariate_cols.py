"""TTM reads ``covariate_cols`` and ``target_col`` like every other model (#242)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing.gap_handling import TrainingData, build_training_data

#: Small enough for the four rows of a panel.
SMALL = {"context_length": 2, "forecast_length": 1}


def _panel(**covariates: list[float]) -> pd.DataFrame:
    n = 4
    return pd.DataFrame(
        {
            "patient_id": ["p1"] * n,
            "datetime": pd.date_range("2024-01-01", periods=n, freq="5min"),
            "bg_mM": [5.0, 6.0, 7.0, 8.0],
            **covariates,
        }
    )


def _forecaster(monkeypatch: pytest.MonkeyPatch, **config_kwargs):
    from src.models.ttm.config import TTMConfig
    from src.models.ttm.model import TTMForecaster

    def _no_weights(self: TTMForecaster) -> None:
        self.model = object()

    monkeypatch.setattr(TTMForecaster, "_initialize_model", _no_weights)
    return TTMForecaster(TTMConfig(**config_kwargs))


def test_ttm_column_specifiers_come_from_covariate_cols_and_target_col(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, covariate_cols=["iob", "cob"], target_col="bg_mM")
    specifiers = model._create_column_specifiers(
        _panel(iob=[0.1, 0.2, 0.3, 0.4], cob=[1.0, 2.0, 3.0, 4.0])
    )
    assert specifiers["target_columns"] == ["bg_mM"]
    assert specifiers["observable_columns"] == ["iob", "cob"]


def _record_zero_shot_columns(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace the zero-shot pipeline; return the columns each one was built with."""
    from src.models.ttm.model import TTMForecaster

    built: list[dict] = []

    def _build(self, *, model, column_specifiers, id_columns, target_columns):
        built.append(
            {
                "id": id_columns,
                "target": target_columns,
                "covariates": column_specifiers["observable_columns"],
            }
        )
        return lambda data: data

    monkeypatch.setattr(TTMForecaster, "_build_zero_shot_pipeline", _build)
    return built


IOB = [0.1, 0.2, 0.3, 0.4]


@pytest.mark.parametrize("predict", ["predict", "predict_batch"])
def test_zero_shot_ttm_uses_a_covariate_the_first_batch_had_no_values_for(
    monkeypatch: pytest.MonkeyPatch, predict: str
) -> None:
    """The first batch does not decide the columns of the later ones (#265)."""
    model = _forecaster(
        monkeypatch, covariate_cols=["iob"], training_mode="zero_shot", num_epochs=0
    )
    built = _record_zero_shot_columns(monkeypatch)

    getattr(model, predict)(_panel(iob=[np.nan] * 4).assign(episode_id="e1"))
    getattr(model, predict)(_panel(iob=IOB).assign(episode_id="e2"))

    assert [columns["covariates"] for columns in built] == [["iob"], ["iob"]]


def test_zero_shot_ttm_reads_the_patient_column_from_each_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, training_mode="zero_shot", num_epochs=0)
    built = _record_zero_shot_columns(monkeypatch)

    model.predict(_panel().drop(columns="patient_id"))
    model.predict(_panel())

    assert [columns["id"] for columns in built] == [[], ["patient_id"]]


@pytest.mark.parametrize("predict", ["predict", "predict_batch"])
def test_zero_shot_ttm_fails_on_a_listed_covariate_column_the_data_lacks(
    monkeypatch: pytest.MonkeyPatch, predict: str
) -> None:
    model = _forecaster(
        monkeypatch,
        covariate_cols=["iob", "cob"],
        training_mode="zero_shot",
        num_epochs=0,
    )
    built = _record_zero_shot_columns(monkeypatch)

    with pytest.raises(ValueError, match=r"\['cob'\] not in the data to predict"):
        getattr(model, predict)(_panel(iob=IOB).assign(episode_id="e1"))
    assert built == []


@pytest.mark.parametrize("predict", ["predict", "predict_batch"])
def test_fitted_ttm_fails_on_a_covariate_column_the_data_lacks(
    monkeypatch: pytest.MonkeyPatch, predict: str
) -> None:
    """A fitted model needs the covariates it was fitted with."""
    model = _forecaster(monkeypatch, covariate_cols=["iob"], **SMALL)
    model._prepare_training_data(_training_data(_panel(iob=IOB)))
    model.is_fitted = True

    with pytest.raises(ValueError, match=r"\['iob'\] not in the data to predict"):
        getattr(model, predict)(_panel().assign(episode_id="e1"))


def _training_data(panel: pd.DataFrame) -> TrainingData:
    return build_training_data(panel, min_length=3, early_stopping_participants=0)


def test_ttm_fit_uses_exactly_the_listed_covariates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, covariate_cols=["iob", "cob"], **SMALL)

    model._prepare_training_data(
        _training_data(_panel(iob=IOB, cob=[1.0, 2.0, 3.0, 4.0]))
    )

    assert model.config.covariate_cols == ["iob", "cob"]
    assert model.preprocessor is not None
    assert list(model.preprocessor.observable_columns) == ["iob", "cob"]


@pytest.mark.parametrize(
    "covariates",
    [{}, {"step_count": [np.nan] * 4}],
    ids=["missing", "all-NaN"],
)
def test_ttm_fit_fails_on_a_listed_covariate_the_data_lacks(
    monkeypatch: pytest.MonkeyPatch, covariates: dict
) -> None:
    """Covariates are an explicit choice, so a missing one is a mistake."""
    model = _forecaster(monkeypatch, covariate_cols=["iob", "step_count"])

    with pytest.raises(ValueError, match="step_count"):
        model._prepare_training_data(_training_data(_panel(iob=IOB, **covariates)))
    assert model.config.covariate_cols == ["iob", "step_count"]


def test_ttm_continues_training_only_with_the_fitted_covariates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, covariate_cols=["iob"], **SMALL)
    data = _training_data(_panel(iob=IOB, cob=[1.0, 2.0, 3.0, 4.0]))
    model._prepare_training_data(data)

    model.config.covariate_cols = ["iob", "cob"]
    with pytest.raises(ValueError, match="fitted with covariates"):
        model._prepare_training_data(data)
