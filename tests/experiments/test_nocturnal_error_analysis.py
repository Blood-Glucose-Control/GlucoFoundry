# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the nocturnal forecast error analysis."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal.episodes import context_state
from experiments.nocturnal.error_analysis import (
    Band,
    RegimeAxis,
    analyze_errors,
    failure_modes,
    load_regime_stats,
    metadata_coverage,
    patient_consistency,
    patient_summary,
    regime_metrics,
    systematic_failure_summary,
)
from src.utils.unit import GLUCOSE_CONVERSION_POLICY, mg_dl_to_mmol_l


def _mmol(values) -> np.ndarray:
    return np.asarray(mg_dl_to_mmol_l(np.asarray(values, dtype=np.float64)))


def _write_run(
    tmp_path,
    name: str,
    predictions: np.ndarray,
    actuals: np.ndarray,
    episode_ids: list[str],
    *,
    model: str = "model_a",
    dataset: str = "cohort_a",
    policy: str | None = GLUCOSE_CONVERSION_POLICY,
    context: tuple[list[float], list[float]] | None = None,
    demographics: dict[str, list] | None = None,
    write_forecasts: bool = True,
):
    run_dir = tmp_path / name
    run_dir.mkdir()
    (run_dir / "results_summary.json").write_text(
        json.dumps({"model": model, "dataset": dataset, "input_set": "glucose"}),
        encoding="utf-8",
    )
    if policy is not None:
        (run_dir / "run_manifest.json").write_text(
            json.dumps({"loader_glucose_conversion_policy": policy}), encoding="utf-8"
        )
    predictions = np.asarray(predictions, dtype=np.float64)
    actuals = np.asarray(actuals, dtype=np.float64)
    if write_forecasts:
        np.savez_compressed(
            run_dir / "forecasts.npz",
            predictions=predictions,
            actuals=actuals,
            episode_ids=np.asarray(episode_ids, dtype=str),
        )
    patient_ids = [episode_id.split("::", 1)[0] for episode_id in episode_ids]
    anchors = [f"2026-01-01T00:00:00+{i:04d}" for i in range(len(episode_ids))]
    err = predictions - actuals
    episodes = {
        "episode_id": episode_ids,
        "patient_id": patient_ids,
        "anchor": anchors,
        "rmse": np.sqrt(np.mean(np.nan_to_num(err * err), axis=1)),
    }
    if context is not None:
        episodes["context_last_bg"], episodes["context_roc"] = context
    pd.DataFrame(episodes).to_parquet(run_dir / "episodes.parquet", index=False)
    if demographics is not None:
        pd.DataFrame(
            {"patient_id": patient_ids, "anchor": anchors, **demographics}
        ).to_parquet(run_dir / "demographics.parquet", index=False)
    return run_dir


def _band_steps(stats: pd.DataFrame, axis: str) -> dict[str, int]:
    sub = stats[stats["axis"] == axis]
    return {str(k): int(v) for k, v in sub.groupby("band")["n_steps"].sum().items()}


def _cohort(n_patients: int, n_episodes: int, low_error: float, seed: int = 0):
    """Half of each episode below 70 mg/dL, half in range.

    Errors are ``low_error`` in the low half and 0.2 mmol/L in range, with a
    small patient-level jitter so the bootstrap has spread.
    """
    rng = np.random.default_rng(seed)
    low = _mmol(np.full(12, 60.0))
    in_range = _mmol(np.full(12, 120.0))
    actual = np.concatenate([low, in_range])
    preds, acts, ids = [], [], []
    for p in range(n_patients):
        jitter = rng.uniform(0.0, 0.05)
        for e in range(n_episodes):
            err = np.concatenate(
                [np.full(12, low_error + jitter), np.full(12, 0.2 + jitter)]
            )
            preds.append(actual + err)
            acts.append(actual)
            ids.append(f"p{p}::ep{e}")
    return np.array(preds), np.array(acts), ids


def test_glucose_bands_respect_boundaries_after_unit_conversion(tmp_path) -> None:
    mg = [53.9, 54.0, 69.9, 70.0, 180.0, 180.1, 250.0, 250.1]
    actual = _mmol(mg)[None, :]
    run = _write_run(tmp_path, "run", actual + 0.1, actual, ["p0::ep0"])

    stats = load_regime_stats([run]).stats

    assert _band_steps(stats, "observed_glucose") == {
        "very_low": 1,
        "low": 2,
        "in_range": 2,
        "high": 2,
        "very_high": 1,
    }
    assert _band_steps(stats, "overall") == {"all": 8}


def test_rate_bands_put_exact_edges_in_the_faster_band(tmp_path) -> None:
    # Steps of +5, +10, -5, -10, +4, +7 mg/dL per 5 min.
    mg = np.cumsum([100.0, 5.0, 10.0, -5.0, -10.0, 4.0, 7.0])
    actual = _mmol(mg)[None, :]
    mmol = np.array([[5.0, 5.5, 6.5, 6.0, 5.0, 5.2]])
    run_mg = _write_run(tmp_path, "mg", actual, actual, ["p0::ep0"])
    run_mmol = _write_run(tmp_path, "mmol", mmol, mmol, ["p0::ep0"])

    stats_mg = load_regime_stats([run_mg]).stats
    stats_mmol = load_regime_stats([run_mmol]).stats

    # Step 0 has no previous in-horizon reading, so no rate.
    assert _band_steps(stats_mg, "observed_roc") == {
        "rising": 2,
        "rising_fast": 1,
        "falling": 1,
        "falling_fast": 1,
        "stable": 1,
    }
    assert _band_steps(stats_mmol, "observed_roc_mmol") == {
        "rising": 1,
        "rising_fast": 1,
        "falling": 1,
        "falling_fast": 1,
        "stable": 1,
    }


def test_rate_edges_survive_float_error_across_glucose_levels(tmp_path) -> None:
    # Converted differences land a few ulps off the converted edges for most
    # starting levels; exact edge rates must still fall in the faster band.
    start = np.arange(60.0, 200.0)
    mg = start[:, None] + np.array([0.0, 5.0, 15.0, 10.0, 0.0])
    actual = _mmol(mg)
    ids = [f"p{i}::ep{i}" for i in range(len(start))]
    run = _write_run(tmp_path, "run", actual, actual, ids)

    stats = load_regime_stats([run]).stats

    n = len(start)
    assert _band_steps(stats, "observed_roc") == {
        "rising": n,
        "rising_fast": n,
        "falling": n,
        "falling_fast": n,
    }


def test_non_finite_steps_are_masked_without_dropping_the_episode(tmp_path) -> None:
    actual = np.array([[5.0, 5.0, 5.0, 5.0, 5.0], [6.0, 6.0, 6.0, 6.0, 6.0]])
    pred = actual + 1.0
    pred[0, 1] = np.nan  # rate at step 2 still uses both observations
    actual[1, 2] = np.nan  # masks step 2 and the rates at steps 2 and 3
    run = _write_run(tmp_path, "run", pred, actual, ["p0::ep0", "p1::ep1"])

    data = load_regime_stats([run])

    overall = data.stats[data.stats["axis"] == "overall"].set_index("episode_id")
    roc = data.stats[data.stats["axis"] == "observed_roc"].set_index("episode_id")
    assert overall["n_steps"].to_dict() == {"p0::ep0": 4, "p1::ep1": 4}
    assert roc["n_steps"].to_dict() == {"p0::ep0": 3, "p1::ep1": 2}
    assert data.episodes["n_valid_steps"].tolist() == [4, 4]


def test_regime_metrics_are_step_weighted(tmp_path) -> None:
    actual = np.full((3, 2), 6.0)
    pred = actual + np.array([[1.0, -1.0], [2.0, 2.0], [-3.0, np.nan]])
    run = _write_run(tmp_path, "run", pred, actual, ["p0::a", "p0::b", "p1::c"])

    stats = load_regime_stats([run], axes=()).stats
    table = regime_metrics(stats, n_boot=200, random_state=0)

    row = table.iloc[0]
    errors = np.array([1.0, -1.0, 2.0, 2.0, -3.0])
    assert (row["axis"], row["band"], row["n_steps"]) == ("overall", "all", 5)
    assert row["n_patients"] == 2
    assert row["mae"] == pytest.approx(np.abs(errors).mean())
    assert row["bias"] == pytest.approx(errors.mean())
    assert row["rmse"] == pytest.approx(math.sqrt((errors**2).mean()))
    assert row["step_share"] == pytest.approx(1.0)
    assert row["mae_ci_low"] <= row["mae"] <= row["mae_ci_high"]


def test_runs_are_gated_on_conversion_policy_and_artifacts(tmp_path) -> None:
    actual = np.full((1, 3), 6.0)
    ids = ["p0::ep0"]
    good = _write_run(tmp_path, "good", actual + 1, actual, ids)
    unknown = _write_run(tmp_path, "unknown", actual + 1, actual, ids, policy=None)
    other = _write_run(tmp_path, "other", actual + 1, actual, ids, policy="old")
    missing = _write_run(
        tmp_path, "missing", actual + 1, actual, ids, write_forecasts=False
    )
    corrupt = _write_run(tmp_path, "corrupt", actual + 1, actual, ids)
    (corrupt / "forecasts.npz").write_bytes(b"not a zip")
    empty = _write_run(tmp_path, "empty", np.full((1, 3), np.nan), actual, ids)
    # A run from before input_set: its arm is unknown, so it is not loaded.
    no_arm = _write_run(tmp_path, "no_arm", actual + 1, actual, ids)
    (no_arm / "results_summary.json").write_text(
        json.dumps({"model": "model_a", "dataset": "cohort_a"}), encoding="utf-8"
    )

    data = load_regime_stats([good, unknown, other, missing, corrupt, empty, no_arm])
    reasons = dict(
        zip(
            [p.rsplit("/", 1)[-1] for p in data.skipped_runs["run_id"]],
            data.skipped_runs["reason"],
        )
    )
    assert reasons == {
        "unknown": "conversion_policy_unknown",
        "other": "conversion_policy_mismatch",
        "missing": "missing_artifacts",
        "corrupt": "unreadable",
        "empty": "no_finite_steps",
        "no_arm": "no_input_set",
    }
    assert set(data.stats["run_id"]) == {str(good.resolve())}

    ungated = load_regime_stats([good, unknown, other], conversion_policy=None)
    assert ungated.skipped_runs.empty
    assert ungated.stats["run_id"].nunique() == 3


def test_anchor_axes_use_episode_context_state(tmp_path) -> None:
    actual = np.full((3, 2), 6.0)
    context = (
        [float(_mmol(60.0)), float(_mmol(120.0)), np.nan],
        [float(_mmol(-2.0)), 0.0, 0.0],
    )
    run = _write_run(
        tmp_path,
        "run",
        actual + 1,
        actual,
        ["p0::a", "p0::b", "p1::c"],
        context=context,
    )

    data = load_regime_stats([run])

    assert _band_steps(data.stats, "anchor_glucose") == {"low": 2, "in_range": 2}
    assert _band_steps(data.stats, "anchor_roc") == {"falling_fast": 2, "stable": 4}
    assert data.episodes["context_last_bg"].isna().tolist() == [False, False, True]


def test_failure_modes_flag_a_band_only_when_it_is_worse(tmp_path) -> None:
    worse = _write_run(tmp_path, "worse", *_cohort(8, 3, low_error=1.5))
    uniform = _write_run(tmp_path, "uniform", *_cohort(8, 3, low_error=0.2))
    stats = load_regime_stats([worse, uniform]).stats

    table = failure_modes(stats, n_boot=500, random_state=0)

    low = table[(table["axis"] == "observed_glucose") & (table["band"] == "low")]
    low = low.set_index(low["run_id"].str.rsplit("/", n=1).str[-1])
    assert low.loc["worse", "assessed"] and low.loc["worse", "flagged"]
    assert low.loc["worse", "delta"] == pytest.approx(1.3, abs=0.01)
    assert low.loc["uniform", "assessed"] and not low.loc["uniform", "flagged"]
    assert low.loc["worse", "n_patients_reference"] == 8


def test_failure_modes_report_why_a_band_is_not_assessed(tmp_path) -> None:
    preds, acts, ids = _cohort(8, 1, low_error=1.5)
    acts[0, :2] = _mmol([50.0, 50.0])  # one patient reaches very_low
    run = _write_run(tmp_path, "run", preds, acts, ids)
    stats = load_regime_stats([run]).stats

    table = failure_modes(stats, n_boot=200, random_state=0).set_index(["axis", "band"])
    assert table.loc[("observed_glucose", "very_low"), "reason"] == "too_few_patients"
    assert not table.loc[("observed_glucose", "very_low"), "assessed"]

    strict = failure_modes(stats, min_steps=1000, n_boot=200, random_state=0)
    assert set(strict["reason"]) == {"too_few_patients", "too_few_steps"}

    no_ref = failure_modes(stats, references={"observed_glucose": "high"}, n_boot=50)
    assert set(no_ref["reason"]) == {"reference_absent"}


def test_systematic_summary_counts_models_not_runs() -> None:
    def row(run_id, model, flagged, assessed=True):
        return {
            "run_id": run_id,
            "model": model,
            "dataset": "d",
            "axis": "observed_glucose",
            "band": "low",
            "assessed": assessed,
            "flagged": flagged,
        }

    failures = pd.DataFrame(
        [
            row("r1", "a", True),
            row("r2", "a", False),  # model a is flagged only if every run is
            row("r3", "b", True),
            row("r4", "c", True),
            row("r5", "d", False, assessed=False),
        ]
    )
    # Same run-local episode ids everywhere; r4 evaluated a different night.
    episodes = pd.DataFrame(
        {
            "run_id": ["r1", "r2", "r3", "r4"],
            "patient_id": "p0",
            "episode_id": "p0::ep000",
            "anchor": ["t0", "t0", "t0", "t1"],
            "n_valid_steps": 4,
        }
    )

    table = systematic_failure_summary(failures, episodes=episodes)

    out = table.iloc[0]
    assert out["n_runs"] == 5
    assert out["n_models_assessed"] == 3
    assert out["models_flagged"] == "b, c"
    assert out["systematic"]
    assert out["same_episodes"] is not None and not out["same_episodes"]

    same = systematic_failure_summary(
        failures[failures["run_id"] != "r4"], episodes=episodes
    )
    assert same.iloc[0]["same_episodes"] is not None and same.iloc[0]["same_episodes"]

    unknown_anchor = episodes.assign(anchor=["t0", "t0", None, "t1"])
    unknown = systematic_failure_summary(failures, episodes=unknown_anchor)
    assert unknown.iloc[0]["same_episodes"] is None

    single = systematic_failure_summary(failures[failures["model"] == "b"])
    assert not single.iloc[0]["systematic"]
    assert single.iloc[0]["same_episodes"] is None


def test_patient_summary_status_needs_thresholds_and_enough_episodes(tmp_path) -> None:
    preds, acts, ids = [], [], []
    for p, error in enumerate([0.1, 0.5, 2.0]):
        for e in range(5 if p < 2 else 6):
            acts.append(np.full(4, 6.0))
            preds.append(np.full(4, 6.0 + error))
            ids.append(f"p{p}::ep{e}")
    acts.append(np.full(4, 6.0))
    preds.append(np.full(4, 9.0))
    ids.append("p3::ep0")
    model_a = _write_run(tmp_path, "a", np.array(preds), np.array(acts), ids)
    model_b = _write_run(
        tmp_path, "b", np.array(preds), np.array(acts), ids, model="model_b"
    )
    stats = load_regime_stats([model_a, model_b]).stats

    unclassified = patient_summary(stats)
    assert set(unclassified["status"]) == {"unclassified", "insufficient"}

    table = patient_summary(stats, failure_threshold=1.0, success_threshold=0.2)
    status = table[table["model"] == "model_a"].set_index("patient_id")["status"]
    assert status.to_dict() == {
        "p0": "success",
        "p1": "typical",
        "p2": "failure",
        "p3": "insufficient",
    }
    rank = table[table["model"] == "model_a"].set_index("patient_id")
    assert rank.loc["p2", "rank_flagged"] and not rank.loc["p0", "rank_flagged"]
    assert math.isnan(rank.loc["p3", "percentile"])

    consistency = patient_consistency(table).set_index("patient_id")
    assert consistency.loc["p2", "failed_all"]
    assert consistency.loc["p2", "n_models"] == 2
    assert not consistency.loc["p1", "failed_all"]
    assert "p3" not in consistency.index


def test_metadata_coverage_detects_dataset_confounding() -> None:
    episodes = pd.DataFrame(
        {
            "run_id": ["r1", "r2", "r1", "r3", "r3"],
            "dataset": ["d1", "d1", "d1", "d2", "d2"],
            "patient_id": ["p0", "p0", "p1", "q0", "q1"],
            "anchor": ["t0", "t0", "t1", "t0", "t1"],
            "device": ["g6", "g6", "g6", "libre", "libre"],
            "sex": ["F", "F", "M", None, "F"],
        }
    )

    table = metadata_coverage(episodes, fields=["device", "sex"]).set_index(
        ["field", "dataset"]
    )

    assert table.loc[("device", "d1"), "n_episodes"] == 2  # r2 duplicates r1
    assert table.loc[("device", "d1"), "confounded_with_dataset"]
    assert not table.loc[("sex", "d1"), "confounded_with_dataset"]
    assert table.loc[("sex", "d2"), "coverage"] == pytest.approx(0.5)


def test_metadata_coverage_coalesces_values_across_duplicate_runs() -> None:
    # r1 has no demographics sidecar and comes first; r2 covers the same nights.
    episodes = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r2", "r2", "r3"],
            "dataset": ["d1", "d1", "d1", "d1", "d2"],
            "patient_id": ["p0", "p1", "p0", "p1", "q0"],
            "anchor": ["t0", "t1", "t0", "t1", "t0"],
            "device": [None, None, "g6", "g6", "libre"],
        }
    )

    table = metadata_coverage(episodes, fields=["device"]).set_index(
        ["field", "dataset"]
    )

    assert table.loc[("device", "d1"), "n_episodes"] == 2
    assert table.loc[("device", "d1"), "coverage"] == pytest.approx(1.0)
    assert table.loc[("device", "d1"), "confounded_with_dataset"]


def test_analyze_errors_end_to_end_is_reproducible(tmp_path) -> None:
    runs = []
    for model in ("model_a", "model_b"):
        for d, dataset in enumerate(("cohort_a", "cohort_b")):
            preds, acts, ids = _cohort(6, 3, low_error=1.0 + d, seed=d)
            runs.append(
                _write_run(
                    tmp_path,
                    f"{model}_{dataset}",
                    preds,
                    acts,
                    ids,
                    model=model,
                    dataset=dataset,
                    demographics={"sex": ["F", "M"] * (len(ids) // 2)},
                )
            )
    preds, acts, ids = _cohort(6, 3, low_error=1.0)
    no_forecasts = _write_run(
        tmp_path,
        "no_forecasts",
        preds,
        acts,
        ids,
        model="model_c",
        write_forecasts=False,
    )
    runs.append(no_forecasts)

    first = analyze_errors(runs, n_boot=200, random_state=7)
    second = analyze_errors(runs, n_boot=200, random_state=7)

    pd.testing.assert_frame_equal(first.regime_metrics, second.regime_metrics)
    pd.testing.assert_frame_equal(first.failure_modes, second.failure_modes)
    pd.testing.assert_frame_equal(first.dataset_metrics, second.dataset_metrics)
    assert "model_c" in set(first.dataset_metrics["model"])
    assert first.skipped_runs["reason"].tolist() == ["missing_artifacts"]
    systematic = first.systematic_failures.set_index(["dataset", "axis", "band"])
    assert systematic.loc[("cohort_a", "observed_glucose", "low"), "systematic"]
    assert not first.cohort.estimates.empty
    coverage = first.metadata_coverage.set_index(["field", "dataset"])
    assert coverage.loc[("sex", "cohort_a"), "coverage"] == pytest.approx(1.0)
    assert first.settings["random_state"] == 7
    json.dumps(first.settings)


def test_context_state_fits_a_least_squares_trend() -> None:
    minutes = np.arange(13) * 5.0
    last_bg, roc = context_state(6.0 + 0.02 * minutes, 5)
    assert last_bg == pytest.approx(6.0 + 0.02 * 60)
    assert roc == pytest.approx(0.02)

    noisy = 6.0 + 0.02 * minutes
    noisy[-7:] += np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1])
    _, roc = context_state(noisy, 5)
    assert roc == pytest.approx(0.02, abs=0.005)


@pytest.mark.parametrize(
    ("context", "interval"),
    [
        (np.array([5.0, 5.1, 5.2]), 5),  # shorter than the window
        (np.array([5.0] * 12 + [np.nan]), 5),  # missing reading
        (np.array([5.0] * 13), 7),  # window is off the sampling grid
    ],
)
def test_context_state_rate_is_undefined_without_a_full_window(
    context, interval
) -> None:
    _, roc = context_state(context, interval)
    assert math.isnan(roc)


def test_regime_axis_validation() -> None:
    with pytest.raises(ValueError, match="overlap"):
        RegimeAxis(
            "x",
            "observed_glucose",
            "mg/dL",
            (Band("a", upper=70.0, upper_closed=True), Band("b", 70.0)),
        )
    with pytest.raises(ValueError, match="unit"):
        RegimeAxis("x", "lead_time", "mg/dL", (Band("a"),))


def test_non_numeric_forecasts_skip_the_run(tmp_path) -> None:
    actual = np.full((1, 3), 6.0)
    good = _write_run(tmp_path, "good", actual + 1, actual, ["p0::ep0"])
    text = _write_run(tmp_path, "text", actual + 1, actual, ["p0::ep0"])
    np.savez_compressed(
        text / "forecasts.npz",
        predictions=np.array([["a", "b", "c"]]),
        actuals=actual,
        episode_ids=np.array(["p0::ep0"]),
    )

    data = load_regime_stats([good, text])

    assert data.skipped_runs["reason"].tolist() == ["invalid_forecasts"]
    assert set(data.stats["run_id"]) == {str(good.resolve())}


def test_analyze_errors_lists_runs_dropped_from_episode_tables(tmp_path) -> None:
    preds, acts, ids = _cohort(6, 2, low_error=1.0)
    kept = _write_run(tmp_path, "kept", preds, acts, ids)
    no_metric = _write_run(tmp_path, "no_metric", preds, acts, ids, model="model_b")
    pd.read_parquet(no_metric / "episodes.parquet").drop(columns="rmse").to_parquet(
        no_metric / "episodes.parquet", index=False
    )

    report = analyze_errors([kept, no_metric], n_boot=50, random_state=0)

    assert report.skipped_runs.to_dict("records") == [
        {"run_id": str(no_metric.resolve()), "reason": "missing_episode_columns"}
    ]
    assert set(report.dataset_metrics["model"]) == {"model_a"}
    assert set(report.regime_metrics["model"]) == {"model_a", "model_b"}
