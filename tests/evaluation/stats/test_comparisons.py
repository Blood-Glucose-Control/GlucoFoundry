# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for paired clustered model comparisons (stats module)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.stats import ComparisonResult, paired_cluster_bootstrap


def _paired(n_clusters, per, true_delta, cluster_sd, noise_sd, seed=0):
    rng = np.random.default_rng(seed)
    cluster_eff = rng.normal(0.0, cluster_sd, n_clusters)
    a, b, cluster_ids = [], [], []
    for c in range(n_clusters):
        base = cluster_eff[c] + rng.normal(0.0, noise_sd, per)
        a.extend(base.tolist())
        b.extend((base - true_delta + rng.normal(0.0, noise_sd * 0.1, per)).tolist())
        cluster_ids.extend([c] * per)
    return np.array(a), np.array(b), np.array(cluster_ids)


def test_identical_models_not_significant() -> None:
    rng = np.random.default_rng(1)
    vals = rng.normal(0.0, 1.0, 200)
    cids = np.repeat(np.arange(20), 10)

    res = paired_cluster_bootstrap(vals, vals.copy(), cids, n_boot=500, random_state=0)

    assert isinstance(res, ComparisonResult)
    assert res.delta == pytest.approx(0.0, abs=1e-9)
    assert not res.significant
    assert res.p_value > 0.5


def test_detects_real_difference() -> None:
    a, b, cids = _paired(40, 15, true_delta=1.0, cluster_sd=2.0, noise_sd=0.5, seed=2)

    res = paired_cluster_bootstrap(a, b, cids, n_boot=1000, random_state=0)

    assert res.delta == pytest.approx(1.0, abs=0.3)
    assert res.significant
    assert res.ci_low > 0.0  # a is worse/larger than b by ~delta
    assert res.p_value < 0.05


def test_paired_is_reproducible() -> None:
    a, b, cids = _paired(20, 10, 0.5, 1.0, 0.5, seed=3)
    r1 = paired_cluster_bootstrap(a, b, cids, n_boot=300, random_state=7)
    r2 = paired_cluster_bootstrap(a, b, cids, n_boot=300, random_state=7)

    assert np.array_equal(r1.distribution, r2.distribution)
    assert r1.p_value == r2.p_value


def test_comparison_input_validation() -> None:
    with pytest.raises(ValueError):
        paired_cluster_bootstrap([1.0, 2.0], [1.0], ["a", "a"], n_boot=10)
    with pytest.raises(ValueError):
        paired_cluster_bootstrap([1.0, 2.0], [1.0, 2.0], ["a"], n_boot=10)


def test_comparison_validates_confidence_level_up_front() -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        paired_cluster_bootstrap(
            [1.0, 2.0], [1.0, 2.0], ["a", "b"], n_boot=10, confidence_level=95
        )


def test_paired_requires_two_clusters() -> None:
    with pytest.raises(ValueError, match="2 distinct clusters"):
        paired_cluster_bootstrap([1.0, 2.0], [1.0, 2.0], ["a", "a"], n_boot=10)
