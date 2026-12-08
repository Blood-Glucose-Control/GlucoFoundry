# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for subgroup / stratified metric analysis (stats module)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.stats import (
    SubgroupComparison,
    stratified_metrics,
    subgroup_comparison,
)


def _subgroup_frame(seed=0):
    """Two subgroups where 'old' has a higher metric than 'young'; patients nest rows."""
    rng = np.random.default_rng(seed)
    rows = []
    patient = 0
    for group, level in (("young", 1.0), ("old", 2.0)):
        for _ in range(20):  # 20 patients per group
            patient += 1
            offset = rng.normal(0.0, 0.3)  # patient effect
            for _ in range(5):  # 5 episodes per patient
                rows.append(
                    {
                        "group": group,
                        "patient": f"p{patient}",
                        "rmse": level + offset + rng.normal(0.0, 0.2),
                    }
                )
    return pd.DataFrame(rows)


def test_stratified_metrics_estimates_and_counts() -> None:
    df = _subgroup_frame(seed=1)
    out = stratified_metrics(df, metric_cols=["rmse"], group_col="group")

    assert set(out["group"]) == {"young", "old"}
    assert list(out.columns) == ["group", "metric", "n", "estimate"]
    young = out[out["group"] == "young"].iloc[0]
    old = out[out["group"] == "old"].iloc[0]
    assert young["n"] == 100 and old["n"] == 100
    assert old["estimate"] > young["estimate"]
    assert young["estimate"] == pytest.approx(
        float(df[df["group"] == "young"]["rmse"].mean())
    )


def test_stratified_metrics_with_cluster_ci() -> None:
    df = _subgroup_frame(seed=2)
    out = stratified_metrics(
        df,
        metric_cols=["rmse"],
        group_col="group",
        cluster_col="patient",
        n_boot=300,
        random_state=0,
    )
    assert {"ci_low", "ci_high"}.issubset(out.columns)
    for _, row in out.iterrows():
        assert row["ci_low"] <= row["estimate"] <= row["ci_high"]


def test_stratified_metrics_drops_nan() -> None:
    df = pd.DataFrame({"group": ["a", "a", "b"], "rmse": [1.0, np.nan, 2.0]})
    out = stratified_metrics(df, metric_cols=["rmse"], group_col="group")
    a = out[out["group"] == "a"].iloc[0]
    assert a["n"] == 1
    assert a["estimate"] == pytest.approx(1.0)


def test_subgroup_comparison_detects_difference() -> None:
    df = _subgroup_frame(seed=3)
    results = subgroup_comparison(
        df,
        metric="rmse",
        group_col="group",
        reference="young",
        cluster_col="patient",
        n_boot=500,
        random_state=0,
    )
    assert len(results) == 1
    (old_vs_young,) = results
    assert isinstance(old_vs_young, SubgroupComparison)
    assert old_vs_young.group == "old"
    assert old_vs_young.reference == "young"
    assert old_vs_young.delta == pytest.approx(1.0, abs=0.3)
    assert old_vs_young.ci_low > 0.0
    assert old_vs_young.significant
    assert old_vs_young.p_value < 0.05
    assert old_vs_young.n_group == 100 and old_vs_young.n_reference == 100


def test_subgroup_comparison_null_for_equal_groups() -> None:
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {
            "group": np.repeat(["a", "b"], 100),
            "patient": [f"p{i // 5}" for i in range(200)],
            "rmse": rng.normal(1.0, 0.5, 200),
        }
    )
    (res,) = subgroup_comparison(
        df,
        metric="rmse",
        group_col="group",
        reference="a",
        cluster_col="patient",
        n_boot=500,
        random_state=0,
    )
    assert not res.significant


def test_subgroup_comparison_missing_reference() -> None:
    df = _subgroup_frame(seed=5)
    with pytest.raises(ValueError):
        subgroup_comparison(df, metric="rmse", group_col="group", reference="nope")


def test_subgroup_comparison_without_cluster_col() -> None:
    # cluster_col=None treats each observation as its own cluster (ordinary
    # bootstrap); exercises the direct-index resampling fast path.
    df = _subgroup_frame(seed=7)
    (res,) = subgroup_comparison(
        df,
        metric="rmse",
        group_col="group",
        reference="young",
        n_boot=300,
        random_state=0,
    )
    assert res.group == "old"
    assert res.delta == pytest.approx(1.0, abs=0.3)
    assert res.ci_low > 0.0
    assert res.significant
    assert res.n_group == 100 and res.n_reference == 100


def test_subgroup_comparison_requires_two_clusters() -> None:
    # The 'solo' subgroup has a single patient (one cluster) -> misleading
    # inference, so the comparison must raise rather than silently proceed.
    df = pd.DataFrame(
        {
            "group": ["ref", "ref", "ref", "ref", "solo", "solo"],
            "patient": ["p1", "p1", "p2", "p2", "p3", "p3"],
            "rmse": [1.0, 1.1, 1.2, 0.9, 2.0, 2.2],
        }
    )
    with pytest.raises(ValueError, match="distinct clusters"):
        subgroup_comparison(
            df,
            metric="rmse",
            group_col="group",
            reference="ref",
            cluster_col="patient",
            n_boot=100,
            random_state=0,
        )


def test_subgroup_comparison_validates_n_boot() -> None:
    df = _subgroup_frame(seed=6)
    with pytest.raises(ValueError, match="n_boot"):
        subgroup_comparison(
            df,
            metric="rmse",
            group_col="group",
            reference="young",
            cluster_col="patient",
            n_boot=0,
        )


def test_stratified_metrics_single_cluster_subgroup_gives_nan_ci() -> None:
    # The 'solo' subgroup has one patient (one cluster) -> no clustered CI.
    df = pd.DataFrame(
        {
            "group": ["solo", "solo", "multi", "multi", "multi", "multi"],
            "patient": ["p1", "p1", "p2", "p3", "p4", "p5"],
            "rmse": [1.0, 1.2, 2.0, 2.1, 1.9, 2.2],
        }
    )
    out = stratified_metrics(
        df,
        metric_cols=["rmse"],
        group_col="group",
        cluster_col="patient",
        n_boot=200,
        random_state=0,
    )
    solo = out[out["group"] == "solo"].iloc[0]
    multi = out[out["group"] == "multi"].iloc[0]
    assert np.isnan(solo["ci_low"]) and np.isnan(solo["ci_high"])
    assert not np.isnan(multi["ci_low"])


def test_stratified_metrics_validates_n_boot() -> None:
    # An invalid n_boot must fail loudly, not be masked as NaN CIs.
    df = _subgroup_frame(seed=8)
    with pytest.raises(ValueError, match="n_boot"):
        stratified_metrics(
            df,
            metric_cols=["rmse"],
            group_col="group",
            cluster_col="patient",
            n_boot=0,
        )


def test_stratified_metrics_validates_confidence_level() -> None:
    df = _subgroup_frame(seed=9)
    with pytest.raises(ValueError, match="confidence_level"):
        stratified_metrics(
            df,
            metric_cols=["rmse"],
            group_col="group",
            cluster_col="patient",
            confidence_level=95,
        )
