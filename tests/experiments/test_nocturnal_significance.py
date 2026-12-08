# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the nocturnal significance-analysis wiring."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal.significance import (
    clustered_metric_cis,
    cross_dataset_critical_difference,
    load_episode_metrics,
    paired_model_comparisons,
)


def _episodes_df(
    seed: int = 0,
    levels=(("A", 1.0), ("B", 2.0), ("C", 3.0)),
    datasets=("d1", "d2", "d3"),
    n_patients: int = 12,
    eps: int = 4,
) -> pd.DataFrame:
    """Synthetic per-episode table: A < B < C in RMSE on every dataset.

    ``anchor`` is shared across models within a (dataset, patient, episode) so the
    paired alignment has matching keys; the patient offset nests episodes within
    patients (clustering).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for ds in datasets:
        for p in range(n_patients):
            pid = f"{ds}_p{p}"
            patient_offset = rng.normal(0.0, 0.3)
            for e in range(eps):
                anchor = f"{ds}_p{p}_e{e}"
                for name, level in levels:
                    rows.append(
                        {
                            "model": name,
                            "dataset": ds,
                            "patient_id": pid,
                            "anchor": anchor,
                            "rmse": level + patient_offset + rng.normal(0.0, 0.2),
                        }
                    )
    return pd.DataFrame(rows)


def test_clustered_metric_cis_shape_and_bounds() -> None:
    df = _episodes_df(seed=1)
    out = clustered_metric_cis(df, n_boot=300, random_state=0)
    assert len(out) == 9  # 3 models x 3 datasets
    a_d1 = out[(out["model"] == "A") & (out["dataset"] == "d1")].iloc[0]
    c_d1 = out[(out["model"] == "C") & (out["dataset"] == "d1")].iloc[0]
    assert a_d1["n_patients"] == 12
    assert a_d1["n"] == 12 * 4
    assert a_d1["ci_low"] <= a_d1["estimate"] <= a_d1["ci_high"]
    assert a_d1["estimate"] < c_d1["estimate"]


def test_clustered_metric_cis_single_patient_gives_nan_ci() -> None:
    df = pd.DataFrame(
        {
            "model": ["A", "A"],
            "dataset": ["d1", "d1"],
            "patient_id": ["p1", "p1"],
            "anchor": ["e0", "e1"],
            "rmse": [1.0, 1.2],
        }
    )
    out = clustered_metric_cis(df, n_boot=100, random_state=0)
    row = out.iloc[0]
    assert row["n_patients"] == 1
    assert row["estimate"] == pytest.approx(1.1)
    assert np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])


def test_clustered_metric_cis_validates_bootstrap_args() -> None:
    df = _episodes_df(seed=2)
    with pytest.raises(ValueError, match="n_boot"):
        clustered_metric_cis(df, n_boot=0)
    with pytest.raises(ValueError, match="confidence_level"):
        clustered_metric_cis(df, confidence_level=95)


def test_paired_model_comparisons_detects_difference() -> None:
    df = _episodes_df(seed=2)
    out = paired_model_comparisons(df, reference="B", n_boot=400, random_state=0)
    assert len(out) == 6  # A and C vs B, across 3 datasets
    a_d1 = out[(out["model"] == "A") & (out["dataset"] == "d1")].iloc[0]
    assert a_d1["n_paired"] == 12 * 4
    assert a_d1["delta"] < 0.0  # A beats the reference B on an error metric
    assert a_d1["ci_high"] < 0.0
    assert a_d1["significant"]
    assert a_d1["p_value"] < 0.05


def test_paired_model_comparisons_requires_present_reference() -> None:
    df = _episodes_df(seed=3)
    with pytest.raises(ValueError, match="reference"):
        paired_model_comparisons(df, reference="Z")


def test_paired_model_comparisons_aligns_on_patient_and_anchor() -> None:
    # Model A has an extra anchor ('eX') with no reference match -> it is dropped.
    df = pd.DataFrame(
        [
            {
                "model": "A",
                "dataset": "d1",
                "patient_id": "p1",
                "anchor": "e0",
                "rmse": 1.0,
            },
            {
                "model": "A",
                "dataset": "d1",
                "patient_id": "p1",
                "anchor": "e1",
                "rmse": 1.0,
            },
            {
                "model": "A",
                "dataset": "d1",
                "patient_id": "p2",
                "anchor": "e0",
                "rmse": 1.0,
            },
            {
                "model": "A",
                "dataset": "d1",
                "patient_id": "p1",
                "anchor": "eX",
                "rmse": 9.0,
            },
            {
                "model": "B",
                "dataset": "d1",
                "patient_id": "p1",
                "anchor": "e0",
                "rmse": 2.0,
            },
            {
                "model": "B",
                "dataset": "d1",
                "patient_id": "p1",
                "anchor": "e1",
                "rmse": 2.0,
            },
            {
                "model": "B",
                "dataset": "d1",
                "patient_id": "p2",
                "anchor": "e0",
                "rmse": 2.0,
            },
        ]
    )
    out = paired_model_comparisons(df, reference="B", n_boot=100, random_state=0)
    row = out.iloc[0]
    assert row["n_paired"] == 3  # the unmatched 'eX' episode is excluded
    assert row["delta"] == pytest.approx(-1.0)


def test_cross_dataset_critical_difference_ranks() -> None:
    df = _episodes_df(seed=4)
    res = cross_dataset_critical_difference(df)
    assert res.n_datasets == 3
    assert res.average_ranks["A"] == pytest.approx(1.0)
    assert res.average_ranks["C"] == pytest.approx(3.0)


def test_cross_dataset_critical_difference_incomplete_grid_raises() -> None:
    df = _episodes_df(seed=5)
    df = df[~((df["model"] == "C") & (df["dataset"] == "d3"))]
    with pytest.raises(ValueError, match="incomplete"):
        cross_dataset_critical_difference(df)


def test_clustered_metric_cis_empty_input_keeps_schema() -> None:
    empty = load_episode_metrics([])  # empty frame with the load schema
    out = clustered_metric_cis(empty)
    assert list(out.columns) == [
        "model",
        "dataset",
        "n",
        "n_patients",
        "estimate",
        "ci_low",
        "ci_high",
    ]
    assert len(out) == 0


def test_paired_model_comparisons_empty_result_keeps_schema() -> None:
    # Only the reference model present -> no comparisons, but the schema holds.
    df = pd.DataFrame(
        [
            {
                "model": "B",
                "dataset": "d1",
                "patient_id": "p1",
                "anchor": "e0",
                "rmse": 2.0,
            },
            {
                "model": "B",
                "dataset": "d1",
                "patient_id": "p2",
                "anchor": "e0",
                "rmse": 2.1,
            },
        ]
    )
    out = paired_model_comparisons(df, reference="B", n_boot=100, random_state=0)
    assert list(out.columns) == [
        "dataset",
        "model",
        "reference",
        "n_paired",
        "n_patients",
        "delta",
        "ci_low",
        "ci_high",
        "p_value",
        "significant",
    ]
    assert len(out) == 0


def test_load_episode_metrics_reads_and_skips(tmp_path) -> None:
    r1 = tmp_path / "run1"
    r1.mkdir()
    (r1 / "results_summary.json").write_text(
        json.dumps({"model": "A", "dataset": "d1", "overall_rmse": 1.0})
    )
    pd.DataFrame(
        {
            "patient_id": ["p1", "p2"],
            "anchor": ["e0", "e0"],
            "rmse": [1.0, 1.2],
            "discontinuity": [0.1, 0.2],
        }
    ).to_parquet(r1 / "episodes.parquet")

    r2 = tmp_path / "run2"
    r2.mkdir()
    (r2 / "results_summary.json").write_text(
        json.dumps({"model": "B", "dataset": "d1"})
    )
    pd.DataFrame(
        {"patient_id": ["p1", "p2"], "anchor": ["e0", "e0"], "rmse": [2.0, 2.2]}
    ).to_parquet(r2 / "episodes.parquet")

    # Missing episodes.parquet -> skipped, not an error.
    r3 = tmp_path / "run3"
    r3.mkdir()
    (r3 / "results_summary.json").write_text(
        json.dumps({"model": "C", "dataset": "d1"})
    )

    out = load_episode_metrics([r1, r2, r3], metric="rmse")
    assert list(out.columns) == ["model", "dataset", "patient_id", "anchor", "rmse"]
    assert set(out["model"]) == {"A", "B"}
    assert len(out) == 4


def test_load_episode_metrics_skips_malformed_run(tmp_path) -> None:
    good = tmp_path / "good"
    good.mkdir()
    (good / "results_summary.json").write_text(
        json.dumps({"model": "A", "dataset": "d1"})
    )
    pd.DataFrame({"patient_id": ["p1"], "anchor": ["e0"], "rmse": [1.0]}).to_parquet(
        good / "episodes.parquet"
    )

    # Malformed results_summary.json (invalid JSON) must be skipped, not raise.
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "results_summary.json").write_text("{ this is not valid json ")
    pd.DataFrame({"patient_id": ["p1"], "anchor": ["e0"], "rmse": [2.0]}).to_parquet(
        bad / "episodes.parquet"
    )

    out = load_episode_metrics([good, bad], metric="rmse")
    assert set(out["model"]) == {"A"}
    assert len(out) == 1
