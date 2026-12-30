# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Every analysis that loads a list of runs refuses a run in an old format.

A run from before the current results format stops the analysis with an
``OldRunError`` that names the run. It is never skipped: a skipped run leaves
a comparison short of data with only a log line to say so.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal._forecast_artifacts import (
    ForecastArtifactError,
    read_forecast_run,
)
from experiments.nocturnal._old_runs import OldRunError, refuse_old_run
from experiments.nocturnal.alarm_analysis import load_alarm_episodes
from experiments.nocturnal.anchor_robustness import load_anchor_metrics
from experiments.nocturnal.covariate_uplift import load_arm_runs
from experiments.nocturnal.error_analysis import load_regime_stats
from experiments.nocturnal.risk_aggregation import load_episode_risk
from experiments.nocturnal.significance import load_episode_metrics
from experiments.nocturnal.sleep_robustness import load_sleep_metrics
from src.utils.unit import GLUCOSE_CONVERSION_POLICY

CURRENT_SUMMARY = {
    "model": "A",
    "dataset": "d1",
    "input_set": "glucose",
    "cov_bucket": "none",
    "anchor": "0000",
    "configured_covariates": [],
}

LOADERS: dict[str, Callable[[list[Path]], Any]] = {
    "significance": lambda runs: load_episode_metrics(runs, metric="rmse"),
    "sleep_robustness": lambda runs: load_sleep_metrics(runs, metric="rmse"),
    "risk_aggregation": lambda runs: load_episode_risk(runs),
    "anchor_robustness": lambda runs: load_anchor_metrics(runs, metric="rmse"),
    "error_analysis": lambda runs: load_regime_stats(runs),
    "alarm_analysis": lambda runs: load_alarm_episodes(runs),
    "covariate_uplift": lambda runs: load_arm_runs(runs),
    "read_forecast_run": lambda runs: [read_forecast_run(run) for run in runs],
}


def _write_run(
    root: Path, name: str, summary: dict | None, *, artifacts: bool = True
) -> Path:
    """A run directory in the current format; *summary* ``None`` writes none."""
    run = root / name
    run.mkdir()
    if summary is not None:
        (run / "results_summary.json").write_text(json.dumps(summary))
    if not artifacts:
        return run
    (run / "run_manifest.json").write_text(
        json.dumps({"loader_glucose_conversion_policy": GLUCOSE_CONVERSION_POLICY})
    )
    episode_ids = ["p1::ep0", "p1::ep1", "p2::ep0", "p2::ep1"]
    actuals = np.array([[5.0, 5.5], [6.0, 6.5], [4.0, 3.5], [7.0, 7.5]])
    predictions = actuals + 0.5
    np.savez_compressed(
        run / "forecasts.npz",
        predictions=predictions,
        actuals=actuals,
        episode_ids=np.asarray(episode_ids, dtype=str),
        quantile_forecasts=np.stack(
            [predictions - 1.0, predictions, predictions + 1.0], axis=1
        ),
        quantile_levels=np.array([0.1, 0.5, 0.9]),
    )
    pd.DataFrame(
        {
            "episode_id": episode_ids,
            "patient_id": ["p1", "p1", "p2", "p2"],
            "anchor": [f"2026-01-0{i + 1}T00:00:00" for i in range(4)],
            "rmse": [0.5, 0.5, 0.5, 0.5],
            "quiet_night": [True, False, True, False],
            "covariates_present": ["", "", "", ""],
        }
    ).to_parquet(run / "episodes.parquet", index=False)
    return run


def _without(*fields: str) -> dict:
    return {k: v for k, v in CURRENT_SUMMARY.items() if k not in fields}


@pytest.mark.parametrize("name", LOADERS)
def test_a_current_run_loads(tmp_path: Path, name: str) -> None:
    run = _write_run(tmp_path, "current", CURRENT_SUMMARY)

    LOADERS[name]([run])


@pytest.mark.parametrize("name", LOADERS)
def test_a_run_without_input_set_stops_the_analysis(tmp_path: Path, name: str) -> None:
    current = _write_run(tmp_path, "current", CURRENT_SUMMARY)
    old = _write_run(tmp_path, "old", _without("input_set"))

    with pytest.raises(OldRunError, match="input_set") as error:
        LOADERS[name]([current, old])

    assert str(old) in str(error.value)
    assert "Re-run the evaluation" in str(error.value)


@pytest.mark.parametrize("name", LOADERS)
def test_a_single_file_run_stops_the_analysis(tmp_path: Path, name: str) -> None:
    current = _write_run(tmp_path, "current", CURRENT_SUMMARY)
    old = _write_run(tmp_path, "old", None, artifacts=False)
    (old / "nocturnal_results.json").write_text("{}")

    with pytest.raises(OldRunError, match="nocturnal_results.json") as error:
        LOADERS[name]([current, old])

    assert str(old) in str(error.value)


@pytest.mark.parametrize("name", LOADERS)
def test_an_old_run_stops_the_analysis_even_with_its_other_files_missing(
    tmp_path: Path, name: str
) -> None:
    # Without this the run would be skipped as "missing artifacts".
    old = _write_run(tmp_path, "old", _without("input_set"), artifacts=False)

    with pytest.raises(OldRunError, match="input_set"):
        LOADERS[name]([old])


def test_error_analysis_refuses_an_old_run_before_its_policy_check(
    tmp_path: Path,
) -> None:
    # An old run has no run_manifest.json either, so the conversion-policy
    # check would otherwise leave it out first.
    old = _write_run(tmp_path, "old", _without("input_set"))
    (old / "run_manifest.json").unlink()

    with pytest.raises(OldRunError, match="input_set"):
        load_regime_stats([old])


def test_anchor_robustness_refuses_a_run_without_anchor(tmp_path: Path) -> None:
    # The anchor is not guessed from '..._a2230'.
    old = _write_run(
        tmp_path, "2026-01-01_120000_d1_zeroshot_a2230", _without("anchor")
    )

    with pytest.raises(OldRunError, match="anchor"):
        load_anchor_metrics([old], metric="rmse")


@pytest.mark.parametrize("name", [n for n in LOADERS if n != "anchor_robustness"])
def test_only_anchor_robustness_needs_the_anchor(tmp_path: Path, name: str) -> None:
    run = _write_run(tmp_path, "run", _without("anchor"))

    LOADERS[name]([run])


def test_covariate_uplift_refuses_a_run_without_configured_covariates(
    tmp_path: Path,
) -> None:
    current = _write_run(tmp_path, "current", CURRENT_SUMMARY)
    old = _write_run(tmp_path, "old", _without("configured_covariates"))

    with pytest.raises(OldRunError, match="configured_covariates") as error:
        load_arm_runs([current, old])

    assert str(old) in str(error.value)


@pytest.mark.parametrize("name", [n for n in LOADERS if n != "covariate_uplift"])
def test_only_covariate_uplift_needs_the_configured_covariates(
    tmp_path: Path, name: str
) -> None:
    run = _write_run(tmp_path, "run", _without("configured_covariates"))

    LOADERS[name]([run])


@pytest.mark.parametrize("name", LOADERS)
@pytest.mark.parametrize("missing", ["model", "dataset"])
def test_a_summary_without_model_or_dataset_is_not_an_old_run(
    tmp_path: Path, name: str, missing: str
) -> None:
    """Such a summary is damaged, not old: the loaders leave it out as before."""
    run = _write_run(tmp_path, "unlabelled", _without(missing, "input_set"))

    try:
        LOADERS[name]([run])
    except ForecastArtifactError as error:
        assert error.reason == "missing_labels"


def test_refuse_old_run_ignores_a_folder_that_is_not_a_run(tmp_path: Path) -> None:
    refuse_old_run(tmp_path)


def test_refuse_old_run_leaves_an_unreadable_summary_to_the_caller(
    tmp_path: Path,
) -> None:
    (tmp_path / "results_summary.json").write_text("{not json")

    refuse_old_run(tmp_path)


def test_current_results_win_over_a_leftover_single_file(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "run", CURRENT_SUMMARY)
    (run / "nocturnal_results.json").write_text("{}")

    refuse_old_run(run)
