# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Which gaps in glucose the nocturnal evaluation accepts (#338, #339)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal import run_evaluation
from experiments.nocturnal.eval import evaluate_nocturnal_forecasting
from experiments.nocturnal.storage import write_nocturnal_results


class _LastValueModel:
    """Repeats the last context glucose.

    Its own limit is what it trained with, which says nothing about the nights
    it is scored on.
    """

    config = SimpleNamespace(covariate_cols=[], imputation_threshold_mins=5)
    supports_probabilistic_forecast = True

    def predict_batch(self, panel_df, episode_col, **_kwargs):
        return {
            str(ep): np.full(72, frame["bg_mM"].iloc[-1])
            for ep, frame in panel_df.groupby(episode_col)
        }


def _holdout() -> pd.DataFrame:
    """Four nights: whole, a 45-minute gap, a 50-minute gap, one across midnight."""
    times = pd.date_range("2026-01-01 12:00", "2026-01-05 11:55", freq="5min")
    glucose = pd.Series(6.0 + np.sin(np.arange(len(times)) / 20), index=times)
    glucose["2026-01-03 02:00":"2026-01-03 02:40"] = np.nan
    glucose["2026-01-04 02:00":"2026-01-04 02:45"] = np.nan
    glucose["2026-01-04 23:50":"2026-01-05 00:10"] = np.nan
    return pd.DataFrame({"datetime": times, "patient_id": "a", "bg_mM": glucose.values})


def _evaluate(**settings) -> dict:
    return evaluate_nocturnal_forecasting(
        _LastValueModel(),
        _holdout(),
        context_length=144,
        forecast_length=72,
        compute_dilate=False,
        **settings,
    )


def _nights(results: dict) -> list[str]:
    return [episode["anchor"][:10] for episode in results["per_episode"]]


def test_the_evaluation_decides_which_nights_are_scored() -> None:
    assert _nights(_evaluate()) == ["2026-01-02", "2026-01-03"]
    assert _nights(_evaluate(episode_imputation_threshold_mins=50)) == [
        "2026-01-02",
        "2026-01-03",
        "2026-01-04",
    ]
    assert _nights(_evaluate(episode_imputation_threshold_mins=0)) == ["2026-01-02"]


def test_the_limit_is_saved_with_the_results(tmp_path: Path) -> None:
    results = _evaluate(episode_imputation_threshold_mins=30)

    write_nocturnal_results(results, tmp_path, {"model": "stub"})

    summary = json.loads((tmp_path / "results_summary.json").read_text())
    assert summary["episode_imputation_threshold_mins"] == 30


def test_it_says_how_many_nights_were_left_out(caplog) -> None:
    with caplog.at_level("INFO", logger="experiments.nocturnal.eval"):
        _evaluate()

    assert "2 of 4 nights" in caplog.text
    assert "1 with a gap that cannot be filled (limit: 45 minutes)" in caplog.text
    assert "1 without a reading at the forecast start" in caplog.text


@pytest.mark.parametrize(
    ("flags", "limit", "nights"),
    [([], 45, 2), (["--episode-imputation-threshold-mins", "50"], 50, 3)],
)
def test_the_command_sets_the_limit(
    flags: list[str], limit: int, nights: int, tmp_path: Path, monkeypatch
) -> None:
    class _Registry:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def load_holdout_data_only(self, _name: str) -> pd.DataFrame:
            return _holdout()

        def get_patient_demographics(self, _name: str):
            return pd.DataFrame(), pd.DataFrame()

    model = _LastValueModel()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # main() sets it; restore after
    monkeypatch.setattr(run_evaluation, "DatasetRegistry", _Registry)
    monkeypatch.setattr(
        run_evaluation,
        "create_model_and_config",
        lambda *_a, **_k: (model, model.config),
    )
    monkeypatch.setattr(run_evaluation, "plot_best_worst_episodes", lambda **_k: None)
    command = ["run_evaluation", "--model", "tft", "--output-dir", str(tmp_path)]
    command += ["--context-length", "144", "--no-dilate"]
    monkeypatch.setattr(sys, "argv", command + flags)

    assert run_evaluation.main() == 0

    summary = json.loads((tmp_path / "results_summary.json").read_text())
    assert summary["episode_imputation_threshold_mins"] == limit
    assert summary["total_episodes"] == nights
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    recorded = manifest["resolved_runtime_config"]
    assert recorded["episode_imputation_threshold_mins"] == limit
