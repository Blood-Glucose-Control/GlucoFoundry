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


def test_ttm_fit_records_the_covariates_it_was_fitted_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The saved config lists the channels the checkpoint really has.

    The evaluator reads a checkpoint's covariates from its saved config, as
    for every other model, so fitting must leave only the covariates present
    in the training data there.
    """
    from src.models.ttm.model import TTMForecaster

    model = _forecaster(monkeypatch, covariate_cols=["iob", "step_count"])
    monkeypatch.setattr(
        TTMForecaster,
        "_build_training_datasets",
        lambda self, *, data, preprocessor: ([], None, None),
    )
    monkeypatch.setattr(
        TTMForecaster, "_build_data_loader", lambda self, dataset, *, shuffle: None
    )
    monkeypatch.setattr(TTMForecaster, "_log_dataset_sizes", lambda self, *a: None)

    model._prepare_training_data(_panel(iob=[0.1, 0.2, 0.3, 0.4]))

    assert model.config.covariate_cols == ["iob"]
    assert model.preprocessor is not None
    assert list(model.preprocessor.observable_columns) == ["iob"]
