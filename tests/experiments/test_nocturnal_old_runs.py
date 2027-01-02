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
from types import SimpleNamespace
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
from experiments.nocturnal.covariates import check_covariate_inputs
from experiments.nocturnal.episodes import SleepEvidenceConfig
from experiments.nocturnal.error_analysis import load_regime_stats
from experiments.nocturnal.eval import evaluate_nocturnal_forecasting
from experiments.nocturnal.risk_aggregation import load_episode_risk
from experiments.nocturnal.significance import load_episode_metrics
from experiments.nocturnal.sleep_robustness import load_sleep_metrics
from experiments.nocturnal.storage import write_nocturnal_results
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
    root: Path,
    name: str,
    summary: dict | None,
    *,
    artifacts: bool = True,
    without_columns: tuple[str, ...] = (),
    without_arrays: tuple[str, ...] = (),
) -> Path:
    """A run directory in the current format; *summary* ``None`` writes none.

    *without_columns* and *without_arrays* leave a column out of
    ``episodes.parquet`` or an array out of ``forecasts.npz``.
    """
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
    arrays = {
        "predictions": predictions,
        "actuals": actuals,
        "episode_ids": np.asarray(episode_ids, dtype=str),
        "quantile_forecasts": np.stack(
            [predictions - 1.0, predictions, predictions + 1.0], axis=1
        ),
        "quantile_levels": np.array([0.1, 0.5, 0.9]),
    }
    np.savez_compressed(
        run / "forecasts.npz",
        **{k: v for k, v in arrays.items() if k not in without_arrays},
    )
    episodes = pd.DataFrame(
        {
            "episode_id": episode_ids,
            "patient_id": ["p1", "p1", "p2", "p2"],
            "anchor": [f"2026-01-0{i + 1}T00:00:00" for i in range(4)],
            "rmse": [0.5, 0.5, 0.5, 0.5],
            "context_last_bg": [5.0, 6.0, 4.0, 7.0],
            "context_roc": [0.0, 0.01, -0.02, 0.0],
            "quiet_night": [True, False, True, False],
            "covariates_present": ["", "", "", ""],
        }
    )
    episodes.drop(columns=list(without_columns)).to_parquet(
        run / "episodes.parquet", index=False
    )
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


# The episode columns each analysis needs that the evaluation always writes.
# The three that attach anchors or demographics align the table to the
# forecasts by episode_id.
EPISODE_COLUMNS = {
    "sleep_robustness": ("quiet_night",),
    "covariate_uplift": ("episode_id", "covariates_present"),
    "error_analysis": ("episode_id", "context_last_bg", "context_roc"),
    "alarm_analysis": ("episode_id",),
}
COLUMN_CASES = [(n, c) for n, columns in EPISODE_COLUMNS.items() for c in columns]
ALL_EPISODE_COLUMNS = sorted({c for _n, c in COLUMN_CASES})


@pytest.mark.parametrize(("name", "column"), COLUMN_CASES)
def test_a_run_without_an_episode_column_stops_the_analysis(
    tmp_path: Path, name: str, column: str
) -> None:
    current = _write_run(tmp_path, "current", CURRENT_SUMMARY)
    old = _write_run(tmp_path, "old", CURRENT_SUMMARY, without_columns=(column,))

    with pytest.raises(OldRunError, match=column) as error:
        LOADERS[name]([current, old])

    assert str(old) in str(error.value)
    assert "episodes.parquet" in str(error.value)
    assert "Re-run the evaluation" in str(error.value)


@pytest.mark.parametrize(
    ("name", "column"),
    [
        (name, column)
        for name in LOADERS
        for column in ALL_EPISODE_COLUMNS
        if column not in EPISODE_COLUMNS.get(name, ())
    ],
)
def test_an_analysis_only_needs_its_own_episode_columns(
    tmp_path: Path, name: str, column: str
) -> None:
    run = _write_run(tmp_path, "run", CURRENT_SUMMARY, without_columns=(column,))

    LOADERS[name]([run])


@pytest.mark.parametrize("name", LOADERS)
def test_a_run_that_scored_no_episode_is_not_an_old_run(
    tmp_path: Path, name: str
) -> None:
    """The evaluation then writes a table with no columns, and no forecasts."""
    run = _write_run(tmp_path, "empty", CURRENT_SUMMARY, artifacts=False)
    pd.DataFrame([]).to_parquet(run / "episodes.parquet", index=False)

    try:
        LOADERS[name]([run])
    except ForecastArtifactError as error:
        assert error.reason == "missing_artifacts"


def test_an_empty_quiet_night_column_is_not_an_old_run(tmp_path: Path) -> None:
    """Data without insulin gives no sleep evidence: the column is all null."""
    run = _write_run(tmp_path, "run", CURRENT_SUMMARY, without_columns=("quiet_night",))
    episodes = pd.read_parquet(run / "episodes.parquet")
    episodes["quiet_night"] = None
    episodes.to_parquet(run / "episodes.parquet", index=False)

    loaded = load_sleep_metrics([run], metric="rmse")

    assert len(loaded) == 4
    assert loaded["quiet_night"].isna().all()


ARCHIVE_READERS = [
    "risk_aggregation",
    "error_analysis",
    "alarm_analysis",
    "covariate_uplift",
    "read_forecast_run",
]


@pytest.mark.parametrize("name", ARCHIVE_READERS)
def test_a_forecast_archive_without_episode_ids_stops_the_analysis(
    tmp_path: Path, name: str
) -> None:
    current = _write_run(tmp_path, "current", CURRENT_SUMMARY)
    old = _write_run(tmp_path, "old", CURRENT_SUMMARY, without_arrays=("episode_ids",))

    with pytest.raises(OldRunError, match="episode_ids") as error:
        LOADERS[name]([current, old])

    assert str(old) in str(error.value)
    assert "forecasts.npz" in str(error.value)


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


class _LastValueModel:
    """Repeats the last context glucose for four steps."""

    config = SimpleNamespace()

    def predict_batch(self, panel_df: pd.DataFrame, episode_col: str) -> dict:
        return {
            str(ep): np.full(4, frame["bg_mM"].iloc[-1])
            for ep, frame in panel_df.groupby(episode_col)
        }


def _evaluated_run(root: Path, *, insulin: bool, sleep: bool = True) -> Path:
    """A run written by the evaluation's own functions, on made-up data."""
    index = pd.date_range("2026-01-01 12:00", "2026-01-04 06:00", freq="5min")
    frames = []
    for patient in ("a", "b"):
        frame = pd.DataFrame(
            {"bg_mM": 6.0 + np.sin(np.arange(len(index)) / 20)}, index=index
        )
        if insulin:
            frame["dose_units"] = 0.0
            # A bolus after midnight on the second night: not a quiet night.
            frame.loc["2026-01-03 00:10", "dose_units"] = 4.0
        frame["patient_id"] = patient
        frames.append(frame.rename_axis("datetime").reset_index())
    results = evaluate_nocturnal_forecasting(
        model=_LastValueModel(),
        holdout_data=pd.concat(frames, ignore_index=True),
        context_length=12,
        forecast_length=4,
        covariate_cols=[],
        compute_dilate=False,
        # run_evaluation.py always asks for the sleep signal; other callers of
        # the evaluation may not.
        sleep_evidence=SleepEvidenceConfig() if sleep else None,
    )
    run = root / ("with_insulin" if insulin else "without_insulin")
    run.mkdir()
    covariates = check_covariate_inputs("ttm", SimpleNamespace(), [], ["bg_mM"])
    metadata = {
        "model": "A",
        "dataset": "d1",
        "anchor": "0000",
        "cov_bucket": "zero_shot",
        **covariates.record(),
    }
    write_nocturnal_results(results, run, metadata)
    (run / "run_manifest.json").write_text(
        json.dumps({"loader_glucose_conversion_policy": GLUCOSE_CONVERSION_POLICY})
    )
    return run


@pytest.mark.parametrize("name", LOADERS)
@pytest.mark.parametrize("insulin", [True, False])
@pytest.mark.parametrize("sleep", [True, False])
def test_a_run_the_evaluation_writes_is_read_by_every_analysis(
    tmp_path: Path, name: str, insulin: bool, sleep: bool
) -> None:
    """The checks ask for nothing the current evaluation does not write."""
    run = _evaluated_run(tmp_path, insulin=insulin, sleep=sleep)

    loaded = LOADERS[name]([run])

    if name == "risk_aggregation":
        return  # The run is deterministic, so it has no risk rows.
    if name == "covariate_uplift":
        runs, skipped = loaded
        assert len(runs) == 1 and not skipped
    elif name == "error_analysis":
        assert len(loaded.episodes) == 6 and loaded.skipped_runs.empty
    elif name == "read_forecast_run":
        assert len(loaded[0].episode_ids) == 6
    else:
        assert len(loaded) == 6


def test_the_evaluation_writes_quiet_night_even_without_insulin(
    tmp_path: Path,
) -> None:
    with_insulin = pd.read_parquet(
        _evaluated_run(tmp_path, insulin=True) / "episodes.parquet"
    )
    without = pd.read_parquet(
        _evaluated_run(tmp_path, insulin=False) / "episodes.parquet"
    )

    assert sorted(with_insulin["quiet_night"].unique()) == [False, True]
    assert "quiet_night" in without.columns
    assert without["quiet_night"].isna().all()


def test_the_evaluation_writes_quiet_night_when_the_sleep_signal_is_not_requested(
    tmp_path: Path,
) -> None:
    """Without the column, sleep robustness would refuse a new run as an old one."""
    run = _evaluated_run(tmp_path, insulin=True, sleep=False)

    episodes = pd.read_parquet(run / "episodes.parquet")

    assert "quiet_night" in episodes.columns
    assert episodes["quiet_night"].isna().all()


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
