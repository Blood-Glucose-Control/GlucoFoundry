# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for sleep-misalignment robustness analysis (nocturnal)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal._old_runs import OldRunError
from experiments.nocturnal.sleep_robustness import (
    load_sleep_metrics,
    metric_by_sleep_subset,
    ranking_stability,
    sleep_stability_summary,
)


def _sleep_episodes(
    quiet_levels: dict,
    awake_levels: dict,
    *,
    seed: int = 0,
    n_patients: int = 8,
    reps_quiet: int = 3,
    reps_awake: int = 3,
) -> pd.DataFrame:
    """Synthetic per-episode table with a ``quiet_night`` flag.

    ``quiet_levels`` / ``awake_levels`` map a model to its RMSE level on quiet /
    awake episodes (higher = worse). Episodes nest within patients (clustering);
    ``reps_quiet`` / ``reps_awake`` set how many of each stratum per patient, so
    the full cohort can be made to follow the dominant stratum.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for ds in ("d1", "d2"):
        for p in range(n_patients):
            pid = f"{ds}_p{p}"
            offset = rng.normal(0.0, 0.2)
            for quiet, levels, reps in (
                (True, quiet_levels, reps_quiet),
                (False, awake_levels, reps_awake),
            ):
                for name, level in levels.items():
                    for _ in range(reps):
                        rows.append(
                            {
                                "model": name,
                                "dataset": ds,
                                "patient_id": pid,
                                "quiet_night": quiet,
                                "rmse": level + offset + rng.normal(0.0, 0.1),
                            }
                        )
    return pd.DataFrame(rows)


def test_metric_by_sleep_subset_shape_and_bounds() -> None:
    df = _sleep_episodes({"A": 1.0, "B": 2.0}, {"A": 1.5, "B": 2.5})
    out = metric_by_sleep_subset(df, n_boot=200, random_state=0)
    assert len(out) == 12  # 3 subsets x 2 models x 2 datasets
    assert set(out["subset"]) == {"all", "quiet", "awake"}
    row = out[
        (out["subset"] == "quiet") & (out["model"] == "A") & (out["dataset"] == "d1")
    ].iloc[0]
    assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
    # The quiet subset keeps A better than its awake score.
    quiet_a = out[(out["subset"] == "quiet") & (out["model"] == "A")]["estimate"].mean()
    awake_a = out[(out["subset"] == "awake") & (out["model"] == "A")]["estimate"].mean()
    assert quiet_a < awake_a


def test_metric_by_sleep_subset_omits_empty_stratum() -> None:
    # No awake episodes at all -> the awake subset is simply absent.
    df = _sleep_episodes({"A": 1.0, "B": 2.0}, {}, reps_awake=0)
    out = metric_by_sleep_subset(df, n_boot=100, random_state=0)
    assert set(out["subset"]) == {"all", "quiet"}


def test_ranking_stability_stable_when_strata_agree() -> None:
    # Quiet and awake rank models the same way -> spearman ~1.
    out = ranking_stability(
        _sleep_episodes(
            {"A": 1.0, "B": 2.0, "C": 3.0},
            {"A": 1.1, "B": 2.1, "C": 3.1},
        )
    )
    assert len(out) == 2  # one row per dataset (quiet vs awake)
    assert set(out.columns) == {"dataset", "n_models", "spearman"}
    assert (out["n_models"] == 3).all()
    assert (out["spearman"] > 0.9).all()


def test_ranking_stability_flips_when_awake_reverses() -> None:
    # Awake reverses the quiet ranking -> spearman ~-1 (disjoint contrast).
    out = ranking_stability(
        _sleep_episodes(
            {"A": 1.0, "B": 2.0, "C": 3.0},
            {"A": 3.0, "B": 2.0, "C": 1.0},
        )
    )
    assert (out["spearman"] < -0.9).all()


def test_ranking_stability_single_model_is_nan() -> None:
    out = ranking_stability(_sleep_episodes({"A": 1.0}, {"A": 2.0}))
    assert (out["spearman"].isna()).all()
    assert (out["n_models"] == 1).all()


def test_ranking_stability_nan_quiet_flag_dropped() -> None:
    # Episodes with a missing quiet_night are dropped, not coerced to "quiet".
    df = _sleep_episodes({"A": 1.0, "B": 2.0}, {"A": 2.0, "B": 1.0})
    df["quiet_night"] = df["quiet_night"].astype("object")
    df.loc[df.index[:5], "quiet_night"] = np.nan
    out = ranking_stability(df)
    assert len(out) == 2  # still one row per dataset; no crash on NaN
    assert set(out["dataset"]) == {"d1", "d2"}


def test_metric_by_sleep_subset_requires_cluster_columns() -> None:
    # clustered_metric_cis needs model/dataset/patient_id -> validated up front.
    df = pd.DataFrame(
        {"quiet_night": [True, False], "rmse": [1.0, 2.0]}
    )  # missing model/dataset/patient_id
    with pytest.raises(ValueError, match="missing required columns"):
        metric_by_sleep_subset(df, metric="rmse")


def test_analysis_functions_require_quiet_and_metric_columns() -> None:
    df = pd.DataFrame(
        {"model": ["A"], "dataset": ["d1"], "patient_id": ["p1"], "rmse": [1.0]}
    )  # no quiet_night
    with pytest.raises(ValueError, match="missing required columns"):
        metric_by_sleep_subset(df, metric="rmse")
    with pytest.raises(ValueError, match="missing required columns"):
        ranking_stability(df, metric="rmse")


def test_sleep_stability_summary_stable() -> None:
    rs = ranking_stability(
        _sleep_episodes(
            {"A": 1.0, "B": 2.0, "C": 3.0},
            {"A": 1.1, "B": 2.1, "C": 3.1},  # same order on both strata
        )
    )
    summ = sleep_stability_summary(rs, threshold=0.9)
    assert len(summ) == 2  # 2 datasets
    assert list(summ.columns) == ["dataset", "n_models", "spearman", "stable"]
    assert summ["stable"].all()
    assert (summ["spearman"] > 0.9).all()


def test_sleep_stability_summary_unstable() -> None:
    rs = ranking_stability(
        _sleep_episodes(
            {"A": 1.0, "B": 2.0, "C": 3.0},
            {"A": 3.0, "B": 2.0, "C": 1.0},  # awake reverses the ranking
        )
    )
    summ = sleep_stability_summary(rs)
    assert (~summ["stable"]).all()
    assert (summ["spearman"] < 0).all()


def test_sleep_stability_summary_nan_is_not_stable() -> None:
    # An undefined (NaN) correlation can't be certified stable.
    rs = pd.DataFrame({"dataset": ["d1"], "n_models": [1], "spearman": [np.nan]})
    summ = sleep_stability_summary(rs)
    assert (~summ["stable"]).all()
    assert summ["spearman"].isna().all()


def test_sleep_stability_summary_requires_rank_columns() -> None:
    bad = pd.DataFrame({"dataset": ["d1"], "n_models": [2]})  # no 'spearman'
    with pytest.raises(ValueError, match="rank_stability is missing required columns"):
        sleep_stability_summary(bad)


def test_load_sleep_metrics_reads_and_skips(tmp_path) -> None:
    for name, quiet in (("run_a", True), ("run_b", False)):
        rd = tmp_path / name
        rd.mkdir()
        (rd / "results_summary.json").write_text(
            json.dumps({"model": "A", "dataset": "d1", "input_set": "glucose"})
        )
        pd.DataFrame(
            {
                "patient_id": ["p1", "p2"],
                "quiet_night": [quiet, not quiet],
                "rmse": [1.0, 1.1],
            }
        ).to_parquet(rd / "episodes.parquet")

    # A run that scored no episode has an episodes table with no columns, and a
    # deterministic run has no wql column. Both are left out.
    summary = json.dumps({"model": "A", "dataset": "d1", "input_set": "glucose"})
    empty = tmp_path / "run_empty"
    empty.mkdir()
    (empty / "results_summary.json").write_text(summary)
    pd.DataFrame([]).to_parquet(empty / "episodes.parquet")

    runs = [tmp_path / "run_a", tmp_path / "run_b", empty]
    out = load_sleep_metrics(runs, metric="rmse")
    assert list(out.columns) == [
        "model",
        "dataset",
        "patient_id",
        "quiet_night",
        "rmse",
    ]
    assert out["quiet_night"].dtype == bool
    assert len(out) == 4  # the empty run is skipped
    assert load_sleep_metrics(runs, metric="wql").empty


def test_load_sleep_metrics_refuses_a_run_without_the_sleep_signal(tmp_path) -> None:
    # The evaluation always writes quiet_night, so a table without the column
    # comes from an older version. It stops the load; it is not skipped.
    old = tmp_path / "run_old"
    old.mkdir()
    (old / "results_summary.json").write_text(
        json.dumps({"model": "A", "dataset": "d1", "input_set": "glucose"})
    )
    pd.DataFrame({"patient_id": ["p1"], "rmse": [9.0]}).to_parquet(
        old / "episodes.parquet"
    )

    with pytest.raises(OldRunError, match="quiet_night") as error:
        load_sleep_metrics([old], metric="rmse")

    assert str(old) in str(error.value)


def test_load_sleep_metrics_preserves_missing_quiet(tmp_path) -> None:
    # A missing quiet_night must stay missing (not be coerced to True/quiet), so
    # the downstream notna() filter can drop it.
    rd = tmp_path / "run_na"
    rd.mkdir()
    (rd / "results_summary.json").write_text(
        json.dumps({"model": "A", "dataset": "d1", "input_set": "glucose"})
    )
    pd.DataFrame(
        {
            "patient_id": ["p1", "p2", "p3"],
            "quiet_night": [True, None, False],
            "rmse": [1.0, 1.1, 1.2],
        }
    ).to_parquet(rd / "episodes.parquet")

    out = load_sleep_metrics([rd], metric="rmse")
    assert int(out["quiet_night"].isna().sum()) == 1  # the None is still missing
    assert bool(out["quiet_night"].dropna().isin([True, False]).all())
    # And the stratification excludes the unknown row rather than counting it quiet.
    rs = ranking_stability(out)
    assert len(rs) == 1


def test_load_sleep_metrics_empty_when_nothing_valid(tmp_path) -> None:
    out = load_sleep_metrics([tmp_path / "missing"], metric="rmse")
    assert out.empty
    assert list(out.columns) == [
        "model",
        "dataset",
        "patient_id",
        "quiet_night",
        "rmse",
    ]
