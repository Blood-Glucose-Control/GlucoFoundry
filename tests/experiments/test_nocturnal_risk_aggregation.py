# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for episode-level risk aggregation sensitivity (nocturnal)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal.risk_aggregation import (
    _auroc,
    aggregation_sensitivity_summary,
    episode_risk_metrics,
    load_episode_risk,
    ranking_stability,
)
from src.evaluation.metrics import AGGREGATIONS

_LEVELS = np.array([0.1, 0.5, 0.9])


def _write_run(
    tmp_path,
    name: str,
    model: str,
    dataset: str,
    *,
    probabilistic: bool = True,
    n_eps: int = 4,
    fh: int = 6,
    n_patients: int = 2,
    seed: int = 0,
):
    rd = tmp_path / name
    rd.mkdir()
    (rd / "results_summary.json").write_text(
        json.dumps({"model": model, "dataset": dataset, "input_set": "glucose"})
    )
    if probabilistic:
        rng = np.random.default_rng(seed)
        qf = np.sort(
            rng.uniform(2.0, 10.0, size=(n_eps, len(_LEVELS), fh)), axis=1
        )  # quantiles increasing per step
        actuals = rng.uniform(2.0, 10.0, size=(n_eps, fh))
        episode_ids = np.array(
            [f"p{e % n_patients}::ep{e:03d}" for e in range(n_eps)], dtype=str
        )
    else:
        qf = np.empty((0, 0, 0), dtype=np.float64)
        actuals = np.empty((0, 0), dtype=np.float64)
        episode_ids = np.array([], dtype=str)
    np.savez_compressed(
        rd / "forecasts.npz",
        quantile_forecasts=qf,
        actuals=actuals,
        episode_ids=episode_ids,
        quantile_levels=_LEVELS,
        predictions=np.empty((0, 0)),
    )
    return rd


def _metrics(orders: dict) -> pd.DataFrame:
    """Synthetic metrics table: {aggregation: [(model, brier)]} over 2 datasets."""
    rows = []
    for agg, models in orders.items():
        for ds in ("d1", "d2"):
            for name, brier in models:
                rows.append(
                    {
                        "dataset": ds,
                        "aggregation": agg,
                        "model": name,
                        "brier": brier,
                        "auroc": 1.0 - brier,
                    }
                )
    return pd.DataFrame(rows)


def test_load_episode_risk_shape_and_skips(tmp_path) -> None:
    good = _write_run(tmp_path, "good", "A", "d1", n_eps=4, n_patients=2)
    nonprob = _write_run(tmp_path, "np", "A", "d1", probabilistic=False)
    out = load_episode_risk([good, nonprob, tmp_path / "missing"])
    assert set(out["aggregation"]) == set(AGGREGATIONS)
    assert len(out) == 4 * len(AGGREGATIONS)  # non-prob + missing skipped
    assert set(int(v) for v in out["indicator"].unique()) <= {0, 1}
    assert set(out["patient_id"]) == {"p0", "p1"}
    assert list(out.columns) == [
        "model",
        "dataset",
        "patient_id",
        "episode_id",
        "aggregation",
        "risk",
        "indicator",
    ]


def test_a_truncated_archive_is_skipped(tmp_path, caplog) -> None:
    """A run stopped while it wrote ``forecasts.npz`` leaves half a zip file."""
    whole = _write_run(tmp_path, "whole", "A", "d1")
    cut = _write_run(tmp_path, "cut", "B", "d1")
    archive = cut / "forecasts.npz"
    archive.write_bytes(archive.read_bytes()[: archive.stat().st_size // 2])
    with caplog.at_level("WARNING"):
        df = load_episode_risk([cut, whole])
    assert set(df["model"]) == {"A"}
    assert f"skipping {cut}: could not read artifacts" in caplog.text


def test_load_episode_risk_empty(tmp_path) -> None:
    out = load_episode_risk([tmp_path / "nope"])
    assert out.empty
    assert "aggregation" in out.columns


def test_episode_risk_metrics_shape_and_bounds(tmp_path) -> None:
    rd = _write_run(tmp_path, "r", "A", "d1", n_eps=24, n_patients=6, seed=1)
    risk = load_episode_risk([rd])
    m = episode_risk_metrics(risk, n_boot=200, random_state=0)
    assert len(m) == len(AGGREGATIONS)  # 1 model x 1 dataset x n aggregations
    assert set(m["aggregation"]) == set(AGGREGATIONS)
    for _, row in m.iterrows():
        assert 0.0 <= row["brier"] <= 1.0
        if not np.isnan(row["brier_ci_low"]):
            assert row["brier_ci_low"] <= row["brier"] <= row["brier_ci_high"]
        assert np.isnan(row["auroc"]) or 0.0 <= row["auroc"] <= 1.0


def test_episode_risk_metrics_requires_columns() -> None:
    bad = pd.DataFrame({"aggregation": ["max"], "risk": [0.5]})
    with pytest.raises(ValueError, match="missing required columns"):
        episode_risk_metrics(bad)


def test_ranking_stability_stable_and_flipped() -> None:
    m = _metrics(
        {
            "max": [("A", 0.1), ("B", 0.2), ("C", 0.3)],
            "mean": [("A", 0.11), ("B", 0.21), ("C", 0.31)],  # same order
            "noisy_or": [("A", 0.3), ("B", 0.2), ("C", 0.1)],  # reversed
        }
    )
    out = ranking_stability(m, metric="brier", baseline="max")
    assert len(out) == 6  # 2 datasets x 3 aggregations
    assert np.allclose(out[out["aggregation"] == "max"]["spearman"].to_numpy(), 1.0)
    assert (out[out["aggregation"] == "mean"]["spearman"].to_numpy() > 0.9).all()
    assert (out[out["aggregation"] == "noisy_or"]["spearman"].to_numpy() < -0.9).all()


def test_ranking_stability_skips_without_baseline() -> None:
    m = _metrics({"mean": [("A", 0.1), ("B", 0.2)]})  # no 'max' baseline
    out = ranking_stability(m, baseline="max")
    assert len(out) == 0


def test_aggregation_sensitivity_summary_stable() -> None:
    rs = ranking_stability(
        _metrics(
            {
                "max": [("A", 0.1), ("B", 0.2), ("C", 0.3)],
                "mean": [("A", 0.11), ("B", 0.21), ("C", 0.31)],
            }
        )
    )
    summ = aggregation_sensitivity_summary(rs, threshold=0.9)
    assert len(summ) == 2
    assert summ["stable"].all()
    assert (summ["worst_aggregation"] == "mean").all()


def test_aggregation_sensitivity_summary_unstable() -> None:
    rs = ranking_stability(
        _metrics(
            {
                "max": [("A", 0.1), ("B", 0.2), ("C", 0.3)],
                "noisy_or": [("A", 0.3), ("B", 0.2), ("C", 0.1)],  # reversed
            }
        )
    )
    summ = aggregation_sensitivity_summary(rs)
    assert (~summ["stable"]).all()
    assert (summ["min_spearman"] < 0).all()
    assert (summ["worst_aggregation"] == "noisy_or").all()


def test_aggregation_sensitivity_summary_no_other_aggregations() -> None:
    rs = ranking_stability(_metrics({"max": [("A", 0.1), ("B", 0.2), ("C", 0.3)]}))
    summ = aggregation_sensitivity_summary(rs)
    assert (summ["n_aggregations"] == 0).all()
    assert (~summ["stable"]).all()


def test_aggregation_sensitivity_summary_requires_columns() -> None:
    bad = pd.DataFrame({"dataset": ["d1"], "aggregation": ["mean"]})  # no spearman
    with pytest.raises(ValueError, match="rank_stability is missing required columns"):
        aggregation_sensitivity_summary(bad)


def test_auroc_edges() -> None:
    assert np.isnan(_auroc(np.array([0.1, 0.2]), np.array([0, 0])))  # one class
    # positives carry higher risk -> perfect discrimination
    assert _auroc(
        np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])
    ) == pytest.approx(1.0)
    assert _auroc(
        np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])
    ) == pytest.approx(0.0)
