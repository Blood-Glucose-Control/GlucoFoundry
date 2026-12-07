# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for clustered resampling primitives (stats module)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.stats import (
    BootstrapResult,
    cluster_bootstrap,
    design_effect,
    intraclass_correlation,
)


def _clustered_data(n_clusters, per, cluster_sd, noise_sd, seed=0):
    rng = np.random.default_rng(seed)
    cluster_means = rng.normal(0.0, cluster_sd, n_clusters)
    values, cluster_ids = [], []
    for c in range(n_clusters):
        vals = cluster_means[c] + rng.normal(0.0, noise_sd, per)
        values.extend(vals.tolist())
        cluster_ids.extend([f"p{c}"] * per)
    return np.array(values), np.array(cluster_ids)


def test_cluster_bootstrap_estimate_and_ci() -> None:
    values, cids = _clustered_data(40, 10, 1.0, 1.0, seed=1)
    res = cluster_bootstrap(values, cids, n_boot=500, random_state=0)

    assert isinstance(res, BootstrapResult)
    assert res.distribution.shape == (500,)
    assert res.estimate == pytest.approx(float(values.mean()))
    assert res.ci_low <= res.estimate <= res.ci_high


def test_cluster_bootstrap_is_reproducible() -> None:
    values, cids = _clustered_data(20, 5, 1.0, 1.0, seed=2)
    r1 = cluster_bootstrap(values, cids, n_boot=200, random_state=42)
    r2 = cluster_bootstrap(values, cids, n_boot=200, random_state=42)

    assert np.array_equal(r1.distribution, r2.distribution)
    assert (r1.ci_low, r1.ci_high) == (r2.ci_low, r2.ci_high)


def test_cluster_bootstrap_custom_statistic_rmse() -> None:
    rng = np.random.default_rng(3)
    squared_errors = rng.random(100) ** 2
    cids = np.repeat(np.arange(20), 5)

    res = cluster_bootstrap(
        squared_errors,
        cids,
        statistic=lambda v: float(np.sqrt(np.mean(v))),
        n_boot=300,
        random_state=0,
    )
    assert res.estimate == pytest.approx(float(np.sqrt(np.mean(squared_errors))))


def test_clustered_ci_is_wider_than_iid() -> None:
    # Strong clustering: ignoring it (each obs its own cluster) understates CI width.
    values, cids = _clustered_data(30, 20, 3.0, 0.5, seed=4)
    clustered = cluster_bootstrap(values, cids, n_boot=800, random_state=0)
    iid = cluster_bootstrap(values, np.arange(values.size), n_boot=800, random_state=0)

    assert (clustered.ci_high - clustered.ci_low) > (iid.ci_high - iid.ci_low)


def test_icc_high_for_strong_clustering() -> None:
    values, cids = _clustered_data(50, 20, 3.0, 0.3, seed=5)
    assert intraclass_correlation(values, cids) > 0.8


def test_icc_near_zero_for_random_labels() -> None:
    rng = np.random.default_rng(6)
    values = rng.normal(0.0, 1.0, 1000)
    cluster_ids = rng.integers(0, 50, size=1000)
    assert intraclass_correlation(values, cluster_ids) < 0.1


def test_design_effect_above_one_when_clustered() -> None:
    values, cids = _clustered_data(40, 25, 3.0, 0.3, seed=7)
    assert design_effect(values, cids) > 2.0

    rng = np.random.default_rng(8)
    assert design_effect(rng.normal(0, 1, 1000), rng.integers(0, 50, 1000)) < 1.5


def test_resampling_input_validation() -> None:
    with pytest.raises(ValueError):
        cluster_bootstrap([1.0, 2.0], ["a"], n_boot=10)
    with pytest.raises(ValueError):
        cluster_bootstrap([], [], n_boot=10)
    with pytest.raises(ValueError):
        cluster_bootstrap([1.0, 2.0], ["a", "b"], n_boot=0)
    with pytest.raises(ValueError):
        intraclass_correlation([1.0, 2.0, 3.0], ["a", "a", "a"])


def test_cluster_bootstrap_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        cluster_bootstrap([1.0, np.nan, 3.0], ["a", "b", "c"], n_boot=10)
    with pytest.raises(ValueError, match="finite"):
        cluster_bootstrap([1.0, np.inf], ["a", "b"], n_boot=10)


def test_cluster_bootstrap_validates_confidence_level_up_front() -> None:
    # Invalid confidence_level must raise before running the bootstrap loop.
    with pytest.raises(ValueError, match="confidence_level"):
        cluster_bootstrap([1.0, 2.0], ["a", "b"], n_boot=10, confidence_level=95)


def test_cluster_bootstrap_rejects_2d_cluster_ids() -> None:
    # A 2-D cluster_ids should raise a dimensionality error, not a length mismatch.
    with pytest.raises(ValueError, match="1-D"):
        cluster_bootstrap([1.0, 2.0], np.array([["a", "b"]]), n_boot=10)


def test_cluster_bootstrap_requires_two_clusters() -> None:
    with pytest.raises(ValueError, match="2 distinct clusters"):
        cluster_bootstrap([1.0, 2.0, 3.0], ["a", "a", "a"], n_boot=10)


def test_cluster_bootstrap_rejects_nan_cluster_ids() -> None:
    with pytest.raises(ValueError, match="NaN"):
        cluster_bootstrap([1.0, 2.0], [np.nan, np.nan], n_boot=10)


def test_cluster_bootstrap_rejects_nan_object_cluster_ids() -> None:
    # Object-dtype ids (e.g. a pandas object column) with a float NaN must be rejected.
    ids = np.array(["p1", float("nan"), "p1"], dtype=object)
    with pytest.raises(ValueError, match="NaN"):
        cluster_bootstrap([1.0, 2.0, 3.0], ids, n_boot=10)


@pytest.mark.parametrize("nan_id", [np.float32("nan"), np.float16("nan")])
def test_cluster_bootstrap_rejects_non_python_float_nan_object_ids(nan_id) -> None:
    # A NumPy narrow-float NaN in an object array is not a Python float, so an
    # isinstance(x, float) guard would miss it; it must still be rejected.
    ids = np.array(["p1", nan_id, "p1"], dtype=object)
    with pytest.raises(ValueError, match="NaN"):
        cluster_bootstrap([1.0, 2.0, 3.0], ids, n_boot=10)


def test_cluster_bootstrap_rejects_decimal_nan_object_ids() -> None:
    from decimal import Decimal

    ids = np.array(["p1", Decimal("nan"), "p1"], dtype=object)
    with pytest.raises(ValueError, match="NaN"):
        cluster_bootstrap([1.0, 2.0, 3.0], ids, n_boot=10)
