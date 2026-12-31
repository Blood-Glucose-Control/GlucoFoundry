# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for nocturnal classification outcomes and alarm analysis."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal._old_runs import OldRunError
from experiments.nocturnal.alarm_analysis import (
    analyze_alarms,
    build_alarm_outcomes,
    load_alarm_episodes,
)


def _write_run(
    tmp_path,
    name: str,
    *,
    model: str = "model_a",
    dataset: str = "cohort_a",
    predictions: np.ndarray | None = None,
    actuals: np.ndarray | None = None,
    quantiles: np.ndarray | None = None,
    episode_ids: list[str] | None = None,
    demographics: dict[str, list] | None = None,
):
    run_dir = tmp_path / name
    run_dir.mkdir()
    (run_dir / "results_summary.json").write_text(
        json.dumps({"model": model, "dataset": dataset, "input_set": "glucose"}),
        encoding="utf-8",
    )
    if predictions is None:
        predictions = np.array([[3.7, 4.2], [3.85, 4.3], [3.95, 4.2], [4.0, 4.5]])
    if actuals is None:
        actuals = np.array([[3.5, 4.2], [4.1, 4.3], [3.7, 4.2], [4.4, 4.5]])
    if episode_ids is None:
        episode_ids = [f"p{i // 2}::ep{i}" for i in range(len(actuals))]
    if quantiles is None:
        quantiles = np.tile(
            np.array([3.0, 4.0, 5.0])[None, :, None], (len(actuals), 1, 2)
        )
    levels = np.array([0.1, 0.5, 0.9]) if quantiles.size else np.array([])
    np.savez_compressed(
        run_dir / "forecasts.npz",
        predictions=predictions,
        actuals=actuals,
        episode_ids=np.asarray(episode_ids, dtype=str),
        quantile_forecasts=quantiles,
        quantile_levels=levels,
    )
    patient_ids = [episode_id.split("::", 1)[0] for episode_id in episode_ids]
    anchors = [f"2026-01-{i + 1:02d}T00:00:00" for i in range(len(episode_ids))]
    pd.DataFrame(
        {"episode_id": episode_ids, "patient_id": patient_ids, "anchor": anchors}
    ).to_parquet(run_dir / "episodes.parquet", index=False)
    if demographics is not None:
        pd.DataFrame(
            {"patient_id": patient_ids, "anchor": anchors, **demographics}
        ).to_parquet(run_dir / "demographics.parquet", index=False)
    return run_dir


def test_load_alarm_episodes_loads_risk_point_scores_and_demographics(tmp_path) -> None:
    prob = _write_run(
        tmp_path,
        "prob_run",
        demographics={"sex": ["F", "F", "M", None]},
    )
    deterministic = _write_run(
        tmp_path,
        "point_run",
        predictions=np.array([[3.8, 4.2], [4.1, 4.3]]),
        actuals=np.array([[3.5, 4.2], [4.1, 4.3]]),
        quantiles=np.empty((0, 0, 0)),
        episode_ids=["p0::ep0", "p1::ep1"],
    )

    episodes = load_alarm_episodes([prob, deterministic])

    prob_rows = episodes[episodes["run_id"] == str(prob.resolve())]
    point_rows = episodes[episodes["run_id"] == str(deterministic.resolve())]
    assert len(prob_rows) == 4
    assert prob_rows["risk_score"].notna().all()
    assert prob_rows["point_score"].tolist() == pytest.approx([3.7, 3.85, 3.95, 4.0])
    assert prob_rows["sex"].iloc[:3].tolist() == ["F", "F", "M"]
    assert pd.isna(prob_rows["sex"].iloc[3])
    assert len(point_rows) == 2
    assert point_rows["risk_score"].isna().all()


def test_load_alarm_episodes_keeps_forecasts_when_demographic_alignment_fails(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    run_dir = _write_run(
        tmp_path, "bad_sidecar", demographics={"sex": ["F", "M", "F", "M"]}
    )
    episodes = pd.read_parquet(run_dir / "episodes.parquet")
    episodes.loc[0, "patient_id"] = "wrong_patient"
    episodes.to_parquet(run_dir / "episodes.parquet", index=False)

    loaded = load_alarm_episodes([run_dir])

    assert len(loaded) == 4
    assert loaded["risk_score"].notna().all()
    assert "patient ids do not align" in caplog.text
    assert "sex" not in loaded.columns


def test_load_alarm_episodes_aligns_reordered_episode_rows_by_id(tmp_path) -> None:
    run_dir = _write_run(
        tmp_path, "reordered", demographics={"sex": ["F", "M", "F", "M"]}
    )
    episodes = pd.read_parquet(run_dir / "episodes.parquet")
    # Swap rows within patient p0: patient order still matches the forecasts.
    episodes.iloc[[1, 0, 2, 3]].to_parquet(run_dir / "episodes.parquet", index=False)

    loaded = load_alarm_episodes([run_dir])

    assert loaded["episode_id"].tolist() == ["p0::ep0", "p0::ep1", "p1::ep2", "p1::ep3"]
    assert loaded["anchor"].tolist() == [
        f"2026-01-{i:02d}T00:00:00" for i in range(1, 5)
    ]
    assert loaded["sex"].tolist() == ["F", "M", "F", "M"]


def test_load_alarm_episodes_refuses_an_episode_table_without_episode_ids(
    tmp_path,
) -> None:
    # The outcomes are not kept without their anchors and demographics.
    run_dir = _write_run(tmp_path, "old", demographics={"sex": ["F", "M", "F", "M"]})
    episodes = pd.read_parquet(run_dir / "episodes.parquet")
    episodes.drop(columns="episode_id").to_parquet(
        run_dir / "episodes.parquet", index=False
    )

    with pytest.raises(OldRunError, match="episode_id") as error:
        load_alarm_episodes([run_dir])

    assert str(run_dir) in str(error.value)


def test_load_alarm_episodes_protects_core_columns_and_skips_corrupt_runs(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    run_dir = _write_run(
        tmp_path,
        "collision",
        demographics={"dataset": ["other"] * 4, "model": ["other"] * 4},
    )
    corrupt = _write_run(tmp_path, "corrupt")
    (corrupt / "forecasts.npz").write_bytes(b"not a zip archive")

    loaded = load_alarm_episodes([run_dir, corrupt])

    assert set(loaded["run_id"]) == {str(run_dir.resolve())}
    assert set(loaded["dataset"]) == {"cohort_a"}
    assert set(loaded["model"]) == {"model_a"}
    assert "could not read forecast artifacts" in caplog.text


def test_analyze_alarms_keeps_runs_with_same_basename_separate(tmp_path) -> None:
    (tmp_path / "seed_1").mkdir()
    (tmp_path / "seed_2").mkdir()
    first = _write_run(tmp_path / "seed_1", "eval")
    second = _write_run(tmp_path / "seed_2", "eval")

    report = analyze_alarms([first, second], risk_thresholds=(0.25,))

    point = report.metrics[report.metrics["policy"] == "point_forecast"]
    assert set(point["run_id"]) == {str(first.resolve()), str(second.resolve())}
    assert point["n_episodes"].tolist() == [4, 4]
    assert len(report.ranking_comparison) == 2


def test_build_alarm_outcomes_reports_fixed_and_matched_policies() -> None:
    episodes = pd.DataFrame(
        {
            "run_id": ["r"] * 4,
            "model": ["m"] * 4,
            "dataset": ["d"] * 4,
            "patient_id": ["p1", "p1", "p2", "p2"],
            "episode_id": ["p1::1", "p1::2", "p2::1", "p2::2"],
            "indicator": [1, 0, 1, 0],
            "point_score": [3.8, 4.1, 4.2, 4.2],
            "risk_score": [0.8, 0.8, 0.2, 0.2],
        }
    )

    outcomes = build_alarm_outcomes(
        episodes, glucose_threshold=3.9, risk_thresholds=(0.25, 0.75)
    )

    assert outcomes["policy"].value_counts().to_dict() == {
        "point_forecast": 4,
        "probability_fixed": 8,
        "probability_matched_point_alarms": 4,
    }
    fixed = outcomes[
        (outcomes["policy"] == "probability_fixed")
        & (outcomes["risk_threshold"] == 0.75)
    ]
    assert fixed["alarm"].tolist() == [True, True, False, False]
    matched = outcomes[outcomes["policy"] == "probability_matched_point_alarms"]
    # Tied risk values are not split; the closest attainable count is reported.
    assert matched["alarm"].sum() == 0
    assert matched["target_alarm_count"].unique().tolist() == [1]


def test_matched_policy_prefers_fewer_alarms_when_equally_close() -> None:
    episodes = pd.DataFrame(
        {
            "run_id": ["r"] * 4,
            "model": ["m"] * 4,
            "dataset": ["d"] * 4,
            "patient_id": ["p1", "p1", "p2", "p2"],
            "indicator": [1, 0, 1, 0],
            # Two point alarms; risk counts of 1 and 3 are equally close.
            "point_score": [3.8, 3.7, 4.2, 4.2],
            "risk_score": [0.9, 0.5, 0.5, 0.1],
        }
    )

    outcomes = build_alarm_outcomes(episodes, risk_thresholds=(0.5,))

    matched = outcomes[outcomes["policy"] == "probability_matched_point_alarms"]
    assert matched["alarm"].tolist() == [True, False, False, False]
    assert matched["risk_threshold"].unique().tolist() == [0.9]


def test_analyze_alarms_reports_confusions_cohorts_patients_and_ranking(
    tmp_path,
) -> None:
    run_dir = _write_run(
        tmp_path,
        "report_run",
        quantiles=np.tile(
            np.array(
                [
                    [[2.0], [3.0], [4.0]],
                    [[3.5], [4.5], [5.5]],
                    [[4.0], [5.0], [6.0]],
                    [[2.0], [3.5], [4.5]],
                ]
            ),
            (1, 1, 2),
        ),
        demographics={
            "sex": ["F", "F", "M", "M"],
            "age_years": [10.0, 30.0, 30.0, None],
            "age_at_diagnosis": [5.0, 6.0, 7.0, 8.0],
            "site_code": ["a", "a", "b", "b"],
        },
    )

    report = analyze_alarms([run_dir], risk_thresholds=(0.25,))

    point = report.metrics[report.metrics["policy"] == "point_forecast"].iloc[0]
    assert (point["tp"], point["fp"], point["tn"], point["fn"]) == (1, 1, 1, 1)
    assert point["precision"] == pytest.approx(0.5)
    assert point["recall"] == pytest.approx(0.5)
    assert point["false_alarm_rate"] == pytest.approx(0.5)
    assert point["false_alarm_fraction"] == pytest.approx(0.5)
    assert point["missed_event_rate"] == pytest.approx(0.5)
    # Only canonical fields; continuous fields without default bins are skipped.
    assert set(report.subgroup_metrics["field"]) == {"sex", "age_years"}
    age_groups = report.subgroup_metrics[
        (report.subgroup_metrics["field"] == "age_years")
        & (report.subgroup_metrics["policy"] == "point_forecast")
    ].set_index("subgroup")["n_episodes"]
    assert age_groups.to_dict() == {"<missing>": 1, "[0, 13)": 1, "[18, 40)": 2}
    assert set(report.patient_metrics["patient_id"]) == {"p0", "p1"}
    matched_patients = report.patient_metrics[
        report.patient_metrics["policy"] == "probability_matched_point_alarms"
    ]
    assert matched_patients["target_alarm_count"].isna().all()
    assert matched_patients["alarm_count_delta"].isna().all()
    comparison = report.ranking_comparison.iloc[0]
    assert comparison["n_ranking_episodes"] == 4
    assert comparison["n_ranking_events"] == 2
    assert comparison["point_auroc"] == pytest.approx(0.75)
    assert comparison["risk_auroc"] == pytest.approx(0.5)
    assert comparison["matched_missed_event_rate"] == pytest.approx(0.5)
    assert comparison["matched_alarm_count_delta"] == 0
    assert comparison["interpretation"] == (
        "Neither ranking metric improves and the matched-alarm miss rate is unchanged."
    )


@pytest.mark.parametrize(
    "thresholds",
    [(), (float("nan"),), (-0.1,), (1.1,), (0.25, 0.25)],
)
def test_build_alarm_outcomes_rejects_invalid_probability_cutoffs(thresholds) -> None:
    episodes = pd.DataFrame(
        {
            "run_id": ["r"],
            "model": ["m"],
            "dataset": ["d"],
            "patient_id": ["p"],
            "indicator": [0],
            "point_score": [4.0],
            "risk_score": [0.1],
        }
    )
    with pytest.raises(ValueError, match="risk_thresholds"):
        build_alarm_outcomes(episodes, risk_thresholds=thresholds)
