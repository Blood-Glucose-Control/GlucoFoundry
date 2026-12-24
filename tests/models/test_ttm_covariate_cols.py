"""TTM reads ``covariate_cols`` and ``target_col`` like every other model (#242)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tsfm_public")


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


@pytest.mark.parametrize("field", ["input_features", "target_features"])
def test_ttm_config_rejects_the_old_names(field: str) -> None:
    from src.models.ttm.config import TTMConfig

    with pytest.raises(TypeError, match=field):
        TTMConfig(**{field: ["iob"]})


def test_ttm_column_specifiers_come_from_covariate_cols_and_target_col(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, covariate_cols=["iob", "cob"], target_col="bg_mM")
    specifiers = model._create_column_specifiers(
        _panel(iob=[0.1, 0.2, 0.3, 0.4], cob=[1.0, 2.0, 3.0, 4.0])
    )
    assert specifiers["target_columns"] == ["bg_mM"]
    assert specifiers["observable_columns"] == ["iob", "cob"]


def test_ttm_warns_about_requested_covariates_the_data_lacks(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    model = _forecaster(
        monkeypatch, covariate_cols=["iob", "step_count", "cob"], target_col="bg_mM"
    )
    with caplog.at_level(logging.WARNING):
        specifiers = model._create_column_specifiers(
            _panel(iob=[0.1, 0.2, 0.3, 0.4], cob=[np.nan] * 4)
        )
    assert specifiers["observable_columns"] == ["iob"]
    assert "step_count" in caplog.text and "cob" in caplog.text


def _stub_dataset_building(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.models.ttm.model import TTMForecaster

    monkeypatch.setattr(
        TTMForecaster,
        "_build_training_datasets",
        lambda self, *, data, preprocessor: ([], None, None),
    )
    monkeypatch.setattr(
        TTMForecaster, "_build_data_loader", lambda self, dataset, *, shuffle: None
    )
    monkeypatch.setattr(TTMForecaster, "_log_dataset_sizes", lambda self, *a: None)


def test_ttm_fit_uses_exactly_the_listed_covariates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, covariate_cols=["iob", "cob"])
    _stub_dataset_building(monkeypatch)

    model._prepare_training_data(
        _panel(iob=[0.1, 0.2, 0.3, 0.4], cob=[1.0, 2.0, 3.0, 4.0])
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
    _stub_dataset_building(monkeypatch)

    with pytest.raises(ValueError, match="step_count"):
        model._prepare_training_data(_panel(iob=[0.1, 0.2, 0.3, 0.4], **covariates))
    assert model.config.covariate_cols == ["iob", "step_count"]


def test_ttm_fit_fails_clearly_for_dict_input_without_a_covariate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, covariate_cols=["iob", "cob"])
    patients = {
        "p1": _panel(iob=[0.1, 0.2, 0.3, 0.4], cob=[1.0, 2.0, 3.0, 4.0]),
        "p2": _panel(iob=[0.1, 0.2, 0.3, 0.4]),
    }

    with pytest.raises(ValueError, match="cob.*p2"):
        model._prepare_training_data(patients)


def _patient(**covariates: list[float]) -> pd.DataFrame:
    """One patient's frame as dict input carries it: indexed by time."""
    return _panel(**covariates).set_index("datetime")


def test_ttm_fit_fails_for_dict_input_with_an_all_nan_covariate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combining the patients fills an empty step_count with zeros, so the
    check has to read the frames as given."""
    model = _forecaster(monkeypatch, covariate_cols=["step_count"])
    _stub_dataset_building(monkeypatch)
    patients = {
        "p1": _patient(step_count=[np.nan] * 4),
        "p2": _patient(step_count=[np.nan] * 4),
    }

    with pytest.raises(ValueError, match="step_count.*all-NaN"):
        model._prepare_training_data(patients)


def test_ttm_dict_input_accepts_a_covariate_only_some_patients_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same rule as one DataFrame: all-NaN means across the whole training set."""
    model = _forecaster(monkeypatch, covariate_cols=["step_count"])
    patients = {
        "p1": _patient(step_count=[np.nan] * 4),
        "p2": _patient(step_count=[1.0, 2.0, 3.0, 4.0]),
    }

    data = model._normalize_training_input(patients)

    assert set(data["id"]) == {"p1", "p2"}


def test_ttm_fit_reads_its_columns_from_the_training_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An earlier zero-shot predict on data without a covariate does not
    decide what fitting uses."""
    model = _forecaster(monkeypatch, covariate_cols=["iob"])
    _stub_dataset_building(monkeypatch)
    model._get_or_create_column_specifiers(_panel())
    assert model.column_specifiers["observable_columns"] == []

    model._prepare_training_data(_panel(iob=[0.1, 0.2, 0.3, 0.4]))

    assert list(model.preprocessor.observable_columns) == ["iob"]


def test_ttm_continues_training_only_with_the_fitted_covariates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _forecaster(monkeypatch, covariate_cols=["iob"])
    _stub_dataset_building(monkeypatch)
    data = _panel(iob=[0.1, 0.2, 0.3, 0.4], cob=[1.0, 2.0, 3.0, 4.0])
    model._prepare_training_data(data)

    model.config.covariate_cols = ["iob", "cob"]
    with pytest.raises(ValueError, match="fitted with covariates"):
        model._prepare_training_data(data)
