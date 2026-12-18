# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Covariate presence recorded by the nocturnal evaluator (#179)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal.eval import evaluate_nocturnal_forecasting
from experiments.nocturnal.storage import write_nocturnal_results


class _LastValueModel:
    """Repeats the last context glucose; records the columns it was given."""

    def __init__(self) -> None:
        self.config = SimpleNamespace()
        self.seen_columns: list[str] = []

    def predict_batch(self, panel_df, episode_col):
        self.seen_columns = list(panel_df.columns)
        return {
            str(ep): np.full(4, frame["bg_mM"].iloc[-1])
            for ep, frame in panel_df.groupby(episode_col)
        }


def _holdout() -> pd.DataFrame:
    # Two patients, three nights each at 5-minute resolution. Patient a has
    # IOB everywhere; patient b has IOB only on its last night.
    frames = []
    index = pd.date_range("2026-01-01 12:00", "2026-01-04 06:00", freq="5min")
    for patient in ("a", "b"):
        frame = pd.DataFrame(
            {"bg_mM": 6.0 + np.sin(np.arange(len(index)) / 20)}, index=index
        )
        frame["iob"] = 1.0
        if patient == "b":
            frame.loc[:"2026-01-03 12:00", "iob"] = np.nan
        frame["cob"] = np.nan
        frame["patient_id"] = patient
        frames.append(frame.rename_axis("datetime").reset_index())
    return pd.concat(frames, ignore_index=True)


def test_records_requested_covariates_present_per_episode(tmp_path) -> None:
    model = _LastValueModel()
    results = evaluate_nocturnal_forecasting(
        model=model,
        holdout_data=_holdout(),
        context_length=12,
        forecast_length=4,
        covariate_cols=["iob", "cob"],
        compute_dilate=False,
    )

    episodes = pd.DataFrame(results["per_episode"])
    by_patient = episodes.groupby("patient_id")["covariates_present"].agg(list)
    assert set(by_patient["a"]) == {"iob"}  # cob is all-NaN
    assert sorted(by_patient["b"]) == ["", "", "iob"]
    assert results["covariate_coverage"] == pytest.approx({"iob": 4 / 6, "cob": 0.0})
    assert {"iob", "cob"} <= set(model.seen_columns)

    write_nocturnal_results(results, tmp_path, {"model": "stub"})
    summary = json.loads((tmp_path / "results_summary.json").read_text())
    assert summary["covariate_coverage"] == pytest.approx({"iob": 4 / 6, "cob": 0.0})
    stored = pd.read_parquet(tmp_path / "episodes.parquet")
    assert "covariates_present" in stored.columns


def test_glucose_only_run_records_no_covariates() -> None:
    model = _LastValueModel()
    results = evaluate_nocturnal_forecasting(
        model=model,
        holdout_data=_holdout(),
        context_length=12,
        forecast_length=4,
        covariate_cols=[],
        compute_dilate=False,
    )

    assert set(pd.DataFrame(results["per_episode"])["covariates_present"]) == {""}
    assert results["covariate_coverage"] == {}
    assert "iob" not in model.seen_columns
