# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for cross-anchor robustness analysis (nocturnal)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal._old_runs import OldRunError
from experiments.nocturnal.anchor_robustness import (
    load_anchor_metrics,
    metric_by_anchor,
    ranking_stability,
)


def _anchor_episodes(orders: dict, seed: int = 0) -> pd.DataFrame:
    """Synthetic per-episode table across anchors.

    ``orders`` maps an anchor label to a list of ``(model, level)`` pairs; higher
    level = higher (worse) RMSE. Episodes nest within patients (clustering).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for anchor, models in orders.items():
        for ds in ("d1", "d2"):
            for p in range(8):
                pid = f"{ds}_p{p}"
                offset = rng.normal(0.0, 0.2)
                for name, level in models:
                    for _ in range(3):
                        rows.append(
                            {
                                "model": name,
                                "dataset": ds,
                                "anchor": anchor,
                                "patient_id": pid,
                                "rmse": level + offset + rng.normal(0.0, 0.1),
                            }
                        )
    return pd.DataFrame(rows)


def test_metric_by_anchor_shape_and_bounds() -> None:
    df = _anchor_episodes(
        {"0000": [("A", 1.0), ("B", 2.0)], "2230": [("A", 1.5), ("B", 2.5)]}
    )
    out = metric_by_anchor(df, n_boot=200, random_state=0)
    assert len(out) == 8  # 2 anchors x 2 models x 2 datasets
    assert set(out["anchor"]) == {"0000", "2230"}
    a0 = out[
        (out["anchor"] == "0000") & (out["model"] == "A") & (out["dataset"] == "d1")
    ].iloc[0]
    assert a0["ci_low"] <= a0["estimate"] <= a0["ci_high"]


def test_ranking_stability_detects_stable_and_flipped() -> None:
    out = ranking_stability(
        _anchor_episodes(
            {
                "0000": [("A", 1.0), ("B", 2.0), ("C", 3.0)],
                "2230": [("A", 1.1), ("B", 2.1), ("C", 3.1)],  # same order
                "meal": [("A", 3.0), ("B", 2.0), ("C", 1.0)],  # reversed
            }
        ),
        baseline_anchor="0000",
    )
    assert len(out) == 6  # 2 datasets x 3 anchors
    assert np.allclose(out[out["anchor"] == "0000"]["spearman"].to_numpy(), 1.0)
    assert (out[out["anchor"] == "2230"]["spearman"].to_numpy() > 0.9).all()
    assert (out[out["anchor"] == "meal"]["spearman"].to_numpy() < -0.9).all()


def test_ranking_stability_skips_dataset_without_baseline() -> None:
    df = _anchor_episodes({"2230": [("A", 1.0), ("B", 2.0), ("C", 3.0)]})
    out = ranking_stability(df, baseline_anchor="0000")  # no 0000 anchor present
    assert len(out) == 0


def test_load_anchor_metrics_reads_label_and_skips(tmp_path) -> None:
    for anchor, rmse in (("0000", 1.0), ("2230", 1.2)):
        rd = tmp_path / f"run_{anchor}"
        rd.mkdir()
        (rd / "results_summary.json").write_text(
            json.dumps(
                {
                    "model": "A",
                    "dataset": "d1",
                    "anchor": anchor,
                    "input_set": "glucose",
                }
            )
        )
        # episodes.parquet has its own per-episode 'anchor' timestamp column, which
        # must be ignored in favour of the metadata label.
        pd.DataFrame(
            {
                "patient_id": ["p1", "p2"],
                "anchor": ["ts1", "ts2"],
                "rmse": [rmse, rmse + 0.1],
            }
        ).to_parquet(rd / "episodes.parquet")

    bad = tmp_path / "run_bad"
    bad.mkdir()
    (bad / "results_summary.json").write_text(
        json.dumps({"dataset": "d1", "anchor": "0000", "input_set": "glucose"})
    )
    pd.DataFrame({"patient_id": ["p1"], "rmse": [9.0]}).to_parquet(
        bad / "episodes.parquet"
    )

    out = load_anchor_metrics(
        [tmp_path / "run_0000", tmp_path / "run_2230", bad], metric="rmse"
    )
    assert list(out.columns) == ["model", "dataset", "anchor", "patient_id", "rmse"]
    assert set(out["anchor"]) == {"0000", "2230"}  # metadata label, not the timestamp
    assert len(out) == 4  # the run without a model label is skipped


@pytest.mark.parametrize("missing", ["anchor", "input_set"])
def test_load_anchor_metrics_refuses_run_from_before_a_label(tmp_path, missing) -> None:
    # The anchor is not guessed from '..._a2230', nor the arm from the model name.
    rd = tmp_path / "2026-01-01_120000_d1_zeroshot_a2230"
    rd.mkdir()
    summary = {"model": "A", "dataset": "d1", "anchor": "2230", "input_set": "glucose"}
    del summary[missing]
    (rd / "results_summary.json").write_text(json.dumps(summary))
    pd.DataFrame({"patient_id": ["p1", "p2"], "rmse": [1.0, 1.1]}).to_parquet(
        rd / "episodes.parquet"
    )
    with pytest.raises(OldRunError, match=missing) as error:
        load_anchor_metrics([rd], metric="rmse")
    assert str(rd) in str(error.value)


def test_ranking_stability_single_model_baseline_is_nan() -> None:
    # A ranking of fewer than two models is undefined -> NaN (not 1.0).
    out = ranking_stability(
        _anchor_episodes({"0000": [("A", 1.0)]}), baseline_anchor="0000"
    )
    assert len(out) == 2  # 2 datasets
    assert out["spearman"].isna().all()
    assert (out["n_models"] == 1).all()


def test_analysis_functions_require_metric_column() -> None:
    df = pd.DataFrame(
        {"model": ["A"], "dataset": ["d1"], "anchor": ["0000"], "patient_id": ["p1"]}
    )
    with pytest.raises(ValueError, match="missing required columns"):
        metric_by_anchor(df, metric="rmse")
    with pytest.raises(ValueError, match="missing required columns"):
        ranking_stability(df, metric="rmse")


def test_anchor_stability_summary_stable() -> None:
    from experiments.nocturnal.anchor_robustness import anchor_stability_summary

    rs = ranking_stability(
        _anchor_episodes(
            {
                "0000": [("A", 1.0), ("B", 2.0), ("C", 3.0)],
                "2230": [("A", 1.1), ("B", 2.1), ("C", 3.1)],  # same order
            }
        ),
        baseline_anchor="0000",
    )
    summ = anchor_stability_summary(rs, baseline_anchor="0000", threshold=0.9)
    assert len(summ) == 2
    assert summ["stable"].all()
    assert (summ["min_spearman"] > 0.9).all()
    assert (summ["worst_anchor"] == "2230").all()


def test_anchor_stability_summary_unstable() -> None:
    from experiments.nocturnal.anchor_robustness import anchor_stability_summary

    rs = ranking_stability(
        _anchor_episodes(
            {
                "0000": [("A", 1.0), ("B", 2.0), ("C", 3.0)],
                "meal": [("A", 3.0), ("B", 2.0), ("C", 1.0)],  # reversed
            }
        ),
        baseline_anchor="0000",
    )
    summ = anchor_stability_summary(rs, baseline_anchor="0000")
    assert (~summ["stable"]).all()
    assert (summ["min_spearman"] < 0).all()
    assert (summ["worst_anchor"] == "meal").all()


def test_anchor_stability_summary_no_other_anchors() -> None:
    from experiments.nocturnal.anchor_robustness import anchor_stability_summary

    rs = ranking_stability(
        _anchor_episodes({"0000": [("A", 1.0), ("B", 2.0), ("C", 3.0)]}),
        baseline_anchor="0000",
    )
    summ = anchor_stability_summary(rs, baseline_anchor="0000")
    assert (summ["n_anchors"] == 0).all()
    assert (~summ["stable"]).all()
    assert summ["min_spearman"].isna().all()


def test_anchor_stability_summary_requires_rank_columns() -> None:
    from experiments.nocturnal.anchor_robustness import anchor_stability_summary

    bad = pd.DataFrame({"dataset": ["d1"], "anchor": ["0000"]})  # no 'spearman'
    with pytest.raises(ValueError, match="rank_stability is missing required columns"):
        anchor_stability_summary(bad)
