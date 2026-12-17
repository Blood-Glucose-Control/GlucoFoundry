# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for paired clustered model comparisons (stats module)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.stats import (
    ComparisonResult,
    paired_cluster_bootstrap,
    paired_cluster_ratio_bootstrap,
    subgroup_comparison,
)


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


def test_paired_ratio_identical_sides_give_zero_delta() -> None:
    num = np.array([1.0, 2.0, 3.0, 4.0])
    den = np.array([1.0, 1.0, 2.0, 2.0])
    res = paired_cluster_ratio_bootstrap(
        num, den, num, den, ["a", "b", "c", "d"], n_boot=200, random_state=0
    )
    assert res.delta == 0.0
    assert res.ci_low == res.ci_high == 0.0
    assert not res.significant


def test_paired_ratio_shift_and_pairing_narrow_the_interval() -> None:
    rng = np.random.default_rng(1)
    patients = np.repeat(np.arange(30), 20)
    # Large between-patient variation shared by both sides, plus a fixed shift.
    base = np.repeat(rng.normal(1.0, 0.5, 30) ** 2, 20) + rng.normal(0.0, 0.05, 600)
    shifted = base + 0.2
    steps = np.ones_like(base)
    paired = paired_cluster_ratio_bootstrap(
        shifted, steps, base, steps, patients, n_boot=1000, random_state=2
    )
    assert paired.delta == pytest.approx(0.2)
    assert paired.significant and paired.ci_low > 0

    labels = np.array(["band"] * 600 + ["reference"] * 600)
    unpaired = subgroup_comparison(
        pd.DataFrame(
            {
                "value": np.concatenate([shifted, base]),
                "group": labels,
                # Unpaired comparison needs disjoint clusters.
                "patient": np.concatenate([patients, patients + 1000]),
            }
        ),
        metric="value",
        group_col="group",
        reference="reference",
        cluster_col="patient",
        n_boot=1000,
        random_state=2,
    )[0]
    assert paired.ci_high - paired.ci_low < 0.5 * (unpaired.ci_high - unpaired.ci_low)


def test_paired_ratio_transform_and_undefined_interval() -> None:
    sq_a, sq_b = np.array([4.0, 16.0]), np.array([1.0, 9.0])
    ones = np.ones(2)
    res = paired_cluster_ratio_bootstrap(
        sq_a, ones, sq_b, ones, ["a", "b"], transform=np.sqrt, n_boot=50, random_state=0
    )
    assert res.delta == pytest.approx(np.sqrt(10.0) - np.sqrt(5.0))

    # Side A has steps for only one of ten patients, so its CI is undefined.
    num_a = np.array([1.0] + [0.0] * 9)
    sparse = paired_cluster_ratio_bootstrap(
        num_a, num_a, np.ones(10), np.ones(10), range(10), n_boot=200, random_state=0
    )
    assert np.isnan(sparse.ci_low) and np.isnan(sparse.p_value)
    assert not sparse.significant

    with pytest.raises(ValueError, match="must not sum to zero"):
        paired_cluster_ratio_bootstrap(
            ones, np.zeros(2), ones, ones, ["a", "b"], n_boot=10
        )
