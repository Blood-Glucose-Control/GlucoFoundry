# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The analysis commands and the figures, on small made-up evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal import analyse, figures
from experiments.nocturnal.summarize import NocturnalSummarizer
from src.utils.unit import GLUCOSE_CONVERSION_POLICY

PATIENTS = ("p1", "p2", "p3", "p4", "p5")
NIGHTS = 6
STEPS = 24  # two hours
LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])

#: Every run: the model, its input set, and how far off each forecast is.
RUNS = (
    ("naive_baseline", "glucose", 3.0),
    ("chronos2", "glucose", 2.0),
    ("tft", "glucose", 1.5),
    ("tft", "iob", 1.0),
)


def _write_run(
    root: Path, model: str, input_set: str, error: float, dataset: str, anchor: str
) -> Path:
    """A run whose forecasts are all *error* too high, with a wide interval."""
    run = root / f"{model}_{input_set}_{dataset}_{anchor}"
    run.mkdir(parents=True)
    covariates = [] if input_set == "glucose" else input_set.split("_")
    patients = np.repeat(PATIENTS, NIGHTS)
    nights = np.tile(np.arange(NIGHTS), len(PATIENTS))
    n = len(patients)
    ids = [f"{patient}::ep{night:03d}" for patient, night in zip(patients, nights)]

    # Every second night goes low, so the alarm and risk tables have events.
    actuals = np.full((n, STEPS), 7.0)
    actuals[nights % 2 == 0, STEPS // 2 :] = 3.4
    # Not all nights the same, or there is nothing to estimate an interval from.
    off = error + 0.1 * nights[:, None]
    predictions = actuals + off
    spread = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    quantiles = predictions[:, None, :] + spread[None, :, None]
    np.savez(
        run / "forecasts.npz",
        predictions=predictions,
        actuals=actuals,
        episode_ids=np.array(ids),
        quantile_forecasts=quantiles,
        quantile_levels=LEVELS,
    )
    episodes = pd.DataFrame(
        {
            "episode_id": ids,
            "patient_id": patients,
            "anchor": [f"2024-01-{night + 1:02d}T00:00:00" for night in nights],
            "rmse": off[:, 0],
            "wql": off[:, 0] / 4,
            "context_last_bg": 7.0,
            "context_roc": 0.0,
            "covariates_present": ",".join(covariates),
            "quiet_night": nights < 4,
        }
    )
    episodes.to_parquet(run / "episodes.parquet", index=False)
    summary = {
        "model": model,
        "mode": "fine-tuned",
        "dataset": dataset,
        "anchor": anchor,
        "timestamp": "2024-02-01T00:00:00",
        "config": {"context_length": 128, "forecast_length": STEPS},
        "configured_covariates": covariates,
        "effective_covariates": covariates,
        "input_set": input_set,
        "cov_bucket": "bg_only" if input_set == "glucose" else "bg_iob",
        "overall_rmse": error,
        "overall_wql": error / 4,
        "overall_coverage_80": 0.7,
        "total_episodes": n,
        "per_patient": [],
    }
    (run / "results_summary.json").write_text(json.dumps(summary))
    (run / "run_manifest.json").write_text(
        json.dumps({"loader_glucose_conversion_policy": GLUCOSE_CONVERSION_POLICY})
    )
    return run


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[Path]]:
    """The runs by anchor."""
    root = tmp_path_factory.mktemp("runs")
    return {
        anchor: [
            _write_run(root, *run, dataset, anchor)
            for dataset in ("d1", "d2")
            for run in RUNS
        ]
        for anchor in ("0000", "2300")
    }


@pytest.fixture(scope="module")
def tables(runs: dict[str, list[Path]], tmp_path_factory: pytest.TempPathFactory):
    """The tables of every analysis, each made by its own command."""
    root = tmp_path_factory.mktemp("tables")
    for name in analyse.ANALYSES:
        chosen = [*runs["0000"], *(runs["2300"] if name == "anchors" else [])]
        argv = [name, "--output-dir", str(root / name), "--n-boot", "50"]
        assert analyse.main([*argv, *map(str, chosen)]) == 0
    return root


def _read(tables: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(tables / f"{name}.csv", dtype={"anchor": str})


def test_every_table_has_rows(tables: Path) -> None:
    empty = {
        str(path.relative_to(tables).with_suffix(""))
        for path in tables.rglob("*.csv")
        if len(path.read_text().splitlines()) < 2
    }
    # Nothing was left out, and the runs have no metadata on their patients.
    assert empty == {
        "covariates/skipped",
        "errors/skipped",
        "errors/by_cohort",
        "errors/cohort_comparisons",
        "errors/cohort_summary",
        "alarms/by_cohort",
    }


def test_every_analysis_writes_its_notes(tables: Path) -> None:
    for name in analyse.ANALYSES:
        assert isinstance(json.loads((tables / name / "notes.json").read_text()), dict)


def test_leaderboard_has_a_row_per_run_the_best_first(tables: Path) -> None:
    table = _read(tables, "leaderboard/leaderboard")
    assert len(table) == 2 * len(RUNS)
    first = table[table["dataset"] == "d1"].iloc[0]
    assert (first["input_set"], first["wql"]) == ("iob", 0.25)


def test_models_are_compared_with_the_reference(tables: Path) -> None:
    means = _read(tables, "models/rmse_by_model").set_index(["dataset", "model"])
    # An error of 1.5, and 0.1 more for each of the nights 0 to 5.
    assert means.loc[("d1", "tft"), "estimate"] == pytest.approx(1.75)
    against = _read(tables, "models/rmse_vs_reference")
    assert "naive_baseline" not in set(against["model"])
    ranks = _read(tables, "models/rmse_ranks")
    assert ranks["model"].tolist() == ["tft+iob", "tft", "chronos2", "naive_baseline"]


def test_another_reference_can_be_chosen(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    argv = ["models", "--output-dir", str(tmp_path), "--n-boot", "50"]
    argv += ["--reference", "tft+iob", *map(str, runs["0000"])]
    assert analyse.main(argv) == 0
    against = _read(tmp_path, "wql_vs_reference")
    assert set(against["model"]) == {"naive_baseline", "chronos2", "tft"}


def test_too_few_datasets_to_rank_is_a_note(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    one = [run for run in runs["0000"] if "_d1_" in run.name]
    argv = ["models", "--output-dir", str(tmp_path), "--n-boot", "50"]
    assert analyse.main([*argv, *map(str, one)]) == 0
    assert not (tmp_path / "wql_ranks.csv").exists()
    notes = json.loads((tmp_path / "notes.json").read_text())
    assert notes["wql_ranks"].startswith("not made: ")


def test_covariate_uplift_is_what_the_input_saved(tables: Path) -> None:
    table = _read(tables, "covariates/uplift")
    wql = table[table["metric"] == "wql"].set_index("dataset")
    assert wql["uplift"].to_dict() == pytest.approx({"d1": 0.125, "d2": 0.125})
    notes = json.loads((tables / "covariates" / "notes.json").read_text())
    assert notes["settings"]["n_boot"] == 50
    assert notes["glucose_ranking"]["trained"]["average_ranks"]["tft"] == 1


def test_anchors_are_compared_with_the_baseline(tables: Path) -> None:
    table = _read(tables, "anchors/wql_by_anchor")
    assert set(table["anchor"]) == {"0000", "2300"}
    stability = _read(tables, "anchors/wql_ranking_stability")
    # The made-up models are in the same order at both.
    assert stability["spearman"].tolist() == pytest.approx([1.0] * 4)


def test_a_run_without_a_scored_episode_is_left_out_of_the_leaderboard(
    runs: dict[str, list[Path]], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    failed = tmp_path / "failed"
    failed.mkdir()
    table = NocturnalSummarizer(tmp_path).summarize_runs([runs["0000"][0], failed])
    assert len(table) == 1
    assert str(failed) in caplog.text


def test_every_figure_is_drawn(tables: Path, tmp_path: Path) -> None:
    assert figures.main([str(tables), "--output-dir", str(tmp_path)]) == 0
    assert {path.name for path in tmp_path.iterdir()} == {
        f"{name}.{suffix}" for name in figures.FIGURES for suffix in ("png", "pdf")
    }


def test_one_figure_needs_only_its_own_tables(tables: Path, tmp_path: Path) -> None:
    (tmp_path / "models").symlink_to(tables / "models")
    out = tmp_path / "figures"
    argv = [str(tmp_path), "--output-dir", str(out), "--figure", "scores"]
    assert figures.main(argv) == 0
    assert {path.name for path in out.iterdir()} == {"scores.png", "scores.pdf"}


def test_a_figure_without_data_is_not_drawn(
    runs: dict[str, list[Path]], tables: Path, tmp_path: Path
) -> None:
    """One anchor, and no model with a covariate."""
    glucose = [run for run in runs["0000"] if "_glucose_" in run.name]
    for name in ("leaderboard", "models", "covariates", "errors", "anchors"):
        argv = [name, "--output-dir", str(tmp_path / name), "--n-boot", "50"]
        assert analyse.main([*argv, *map(str, glucose)]) == 0
    drawn = figures.draw(tmp_path, tmp_path / "figures")
    assert drawn == ["scores", "lead_time", "calibration"]
