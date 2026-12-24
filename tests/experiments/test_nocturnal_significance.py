# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the nocturnal significance-analysis wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal.significance import (
    SubgroupReport,
    clustered_metric_cis,
    cross_dataset_critical_difference,
    fairness_summary,
    load_episode_metrics,
    paired_model_comparisons,
    subgroup_report,
)
from experiments.nocturnal.storage import write_episode_demographics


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
        json.dumps(
            {"model": "A", "dataset": "d1", "input_set": "glucose", "overall_rmse": 1.0}
        )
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
        json.dumps({"model": "B", "dataset": "d1", "input_set": "glucose"})
    )
    pd.DataFrame(
        {"patient_id": ["p1", "p2"], "anchor": ["e0", "e0"], "rmse": [2.0, 2.2]}
    ).to_parquet(r2 / "episodes.parquet")

    # Missing episodes.parquet -> skipped, not an error.
    r3 = tmp_path / "run3"
    r3.mkdir()
    (r3 / "results_summary.json").write_text(
        json.dumps({"model": "C", "dataset": "d1", "input_set": "glucose"})
    )

    out = load_episode_metrics([r1, r2, r3], metric="rmse")
    assert list(out.columns) == ["model", "dataset", "patient_id", "anchor", "rmse"]
    assert set(out["model"]) == {"A", "B"}
    assert len(out) == 4


def test_load_episode_metrics_skips_run_without_input_set(tmp_path, caplog) -> None:
    """A run from before ``input_set`` is not pooled with the glucose arm."""
    runs = []
    for name, summary in (
        ("new", {"model": "A", "dataset": "d1", "input_set": "glucose"}),
        ("old", {"model": "A", "dataset": "d1"}),
    ):
        run = tmp_path / name
        run.mkdir()
        (run / "results_summary.json").write_text(json.dumps(summary))
        pd.DataFrame(
            {"patient_id": ["p1"], "anchor": ["e0"], "rmse": [1.0]}
        ).to_parquet(run / "episodes.parquet")
        runs.append(run)

    with caplog.at_level("WARNING"):
        out = load_episode_metrics(runs, metric="rmse")

    assert len(out) == 1
    assert str(runs[1]) in caplog.text and "input_set" in caplog.text


def test_run_without_input_set_is_skipped_under_its_own_reason(tmp_path) -> None:
    """Same reason as the forecast loader gives, so error analysis lists the
    run once per cause; ``missing_labels`` stays for a run with no model or
    dataset."""
    from experiments.nocturnal.significance import _load_episode_metrics_with_skips

    runs = []
    for name, summary in (
        ("old", {"model": "A", "dataset": "d1"}),
        ("unlabelled", {"dataset": "d1", "input_set": "glucose"}),
    ):
        run = tmp_path / name
        run.mkdir()
        (run / "results_summary.json").write_text(json.dumps(summary))
        pd.DataFrame(
            {"patient_id": ["p1"], "anchor": ["e0"], "rmse": [1.0]}
        ).to_parquet(run / "episodes.parquet")
        runs.append(run)

    _, skipped = _load_episode_metrics_with_skips(
        runs, metric="rmse", include_demographics=False
    )

    reasons = {Path(row["run_id"]).name: row["reason"] for row in skipped}
    assert reasons == {"old": "no_input_set", "unlabelled": "missing_labels"}


def test_load_episode_metrics_skips_malformed_run(tmp_path) -> None:
    good = tmp_path / "good"
    good.mkdir()
    (good / "results_summary.json").write_text(
        json.dumps({"model": "A", "dataset": "d1", "input_set": "glucose"})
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


def _write_episode_run(
    run: Path, model: str, rows: list[dict[str, str | float]]
) -> None:
    run.mkdir()
    (run / "results_summary.json").write_text(
        json.dumps({"model": model, "dataset": "d1", "input_set": "glucose"}),
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_parquet(run / "episodes.parquet")


def test_load_episode_metrics_joins_optional_demographics_per_run(
    tmp_path: Path,
) -> None:
    current = tmp_path / "current"
    legacy = tmp_path / "legacy"
    rows = [
        {"patient_id": "p1", "anchor": "2024-01-02T00:00:00", "rmse": 1.0},
        {"patient_id": "p1", "anchor": "2024-01-05T00:00:00", "rmse": 2.0},
        {"patient_id": "p2", "anchor": "2024-01-05T00:00:00", "rmse": 3.0},
    ]
    _write_episode_run(current, "A", rows)
    _write_episode_run(legacy, "B", rows[:1])
    static = pd.DataFrame({"sex": ["F"]}, index=pd.Index(["p1"], name="patient_id"))
    intervals = pd.DataFrame(
        {
            "patient_id": ["p1", "p1"],
            "field": ["device", "device"],
            "value": ["A", "B"],
            "valid_from": pd.to_datetime(["2024-01-01", "2024-01-04"]),
            "valid_to": pd.to_datetime(pd.Series(["2024-01-04", None])),
        }
    )
    write_episode_demographics(rows[:2], static, intervals, current)

    default = load_episode_metrics([current, legacy])
    out = load_episode_metrics([current, legacy], include_demographics=True)

    assert "device" not in default and "sex" not in default
    pd.testing.assert_frame_equal(out[default.columns], default)
    assert out["device"].iloc[:2].tolist() == ["A", "B"]
    assert out["sex"].iloc[:2].tolist() == ["F", "F"]
    assert out[["device", "sex"]].iloc[2:].isna().to_numpy().all()


@pytest.mark.parametrize(
    "sidecar",
    [
        {"patient_id": ["p1", "p1"], "anchor": ["e0", "e0"], "sex": ["F", "M"]},
        {"patient_id": ["p1"], "anchor": [None], "sex": ["F"]},
        {"patient_id": ["p1"], "sex": ["F"]},
        {"patient_id": ["p1"], "anchor": ["e0"], "rmse": [5.0]},
        b"not a parquet file",
    ],
    ids=["duplicate-key", "null-key", "missing-key", "column-collision", "corrupt"],
)
def test_load_episode_metrics_warns_and_skips_invalid_sidecar(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    sidecar: dict[str, list[str | float | None]] | bytes,
) -> None:
    good = tmp_path / "good"
    bad = tmp_path / "bad"
    rows = [{"patient_id": "p1", "anchor": "e0", "rmse": 1.0}]
    _write_episode_run(good, "A", rows)
    _write_episode_run(bad, "B", rows)
    path = bad / "demographics.parquet"
    if isinstance(sidecar, bytes):
        path.write_bytes(sidecar)
    else:
        pd.DataFrame(sidecar).to_parquet(path)

    out = load_episode_metrics([bad, good], include_demographics=True)

    assert out["model"].tolist() == ["A"]
    assert f"skipping {bad}: could not join demographics.parquet" in caplog.text


_BOOT: dict[str, Any] = {"n_boot": 200, "random_state": 0}


def test_subgroup_report_from_run_sidecars(tmp_path: Path) -> None:
    patients = [f"p{i}" for i in range(1, 7)]
    anchors = ["2024-01-02T00:00:00", "2024-01-05T00:00:00"]
    per_episode = [{"patient_id": p, "anchor": a} for p in patients for a in anchors]
    static = pd.DataFrame(
        {"sex": ["F"] * 3 + ["M"] * 3}, index=pd.Index(patients, name="patient_id")
    )
    # p1 switches device mid-study; everyone else stays on X.
    intervals = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", *patients[1:]],
            "field": ["device"] * 7,
            "value": ["X", "Y", *["X"] * 5],
            "valid_from": pd.to_datetime(
                ["2024-01-01", "2024-01-04"] + ["2024-01-01"] * 5
            ),
            "valid_to": pd.to_datetime(pd.Series(["2024-01-04", None, *[None] * 5])),
        }
    )
    for model, offset in (("A", 0.0), ("B", 0.5)):
        run = tmp_path / model
        rows = [
            {
                **ep,
                "rmse": offset
                + (1.0 if static.loc[ep["patient_id"], "sex"] == "F" else 2.0)
                + 0.1 * int(ep["patient_id"][1:])
                + 0.05 * anchors.index(ep["anchor"]),
            }
            for ep in per_episode
        ]
        _write_episode_run(run, model, rows)
        write_episode_demographics(per_episode, static, intervals, run)

    episodes = load_episode_metrics(
        [tmp_path / "A", tmp_path / "B"], include_demographics=True
    )
    report = subgroup_report(episodes, references={"sex": "F", "device": "X"}, **_BOOT)

    sex = report.estimates[report.estimates["field"] == "sex"]
    assert set(sex["model"]) == {"A", "B"}
    assert sex.groupby("model")["n_patients"].apply(list).tolist() == [[3, 3]] * 2
    assert (sex["n"] == 6).all()

    sex_cmp = report.comparisons[report.comparisons["field"] == "sex"]
    assert sex_cmp["group"].tolist() == ["M", "M"]
    assert (sex_cmp["reference"] == "F").all()
    assert (sex_cmp["delta"] > 0.9).all()  # M errors are higher than F errors
    assert sex_cmp["n_patients_group"].tolist() == [3, 3]

    # Device Y has one patient, who also appears on X: estimates stay, the
    # unpaired comparison is omitted.
    device = report.estimates[report.estimates["field"] == "device"]
    assert device.loc[device["group"] == "Y", "n_patients"].tolist() == [1, 1]
    assert report.comparisons[report.comparisons["field"] == "device"].empty


def test_subgroup_report_age_band_edges_and_bins_override() -> None:
    ages = [12.99, 13.0, 17.99, 18.0, 39.99, 40.0, np.nan, 130.0]
    episodes = pd.DataFrame(
        {
            "model": "A",
            "dataset": "d1",
            "patient_id": [f"p{i}" for i in range(len(ages))],
            "anchor": "e0",
            "rmse": np.arange(1.0, len(ages) + 1),
            "age_years": ages,
        }
    )

    default = subgroup_report(episodes, **_BOOT).estimates
    assert dict(zip(default["group"], default["n"])) == {
        "[0, 13)": 1,
        "[13, 18)": 2,
        "[18, 40)": 2,
        "[40, 65)": 1,
    }

    custom = subgroup_report(
        episodes, group_cols=["age_years"], bins={"age_years": [0, 18, 200]}, **_BOOT
    ).estimates
    assert dict(zip(custom["group"], custom["n"])) == {"[0, 18)": 3, "[18, 200)": 4}


def test_subgroup_report_close_bin_edges_keep_distinct_labels() -> None:
    ages = [10.0, 18.0, 18.0000015, 30.0]
    episodes = pd.DataFrame(
        {
            "model": "A",
            "dataset": "d1",
            "patient_id": [f"p{i}" for i in range(len(ages))],
            "anchor": "e0",
            "rmse": [1.0, 2.0, 3.0, 4.0],
            "age_years": ages,
        }
    )
    edges = [0, 18, 18.000001, 18.000002, 40]

    estimates = subgroup_report(
        episodes, group_cols=["age_years"], bins={"age_years": edges}, **_BOOT
    ).estimates

    assert len(set(estimates["group"])) == 4
    assert list(estimates["n"]) == [1, 1, 1, 1]


def test_subgroup_report_rejects_missing_patient_ids() -> None:
    episodes = pd.DataFrame(
        {
            "model": "A",
            "dataset": "d1",
            "patient_id": ["p1", None, np.nan, "p4"],
            "anchor": "e0",
            "rmse": [1.0, 2.0, 3.0, 4.0],
            "sex": ["F", "F", "M", "M"],
        }
    )
    with pytest.raises(ValueError, match="patient_id must not contain missing"):
        subgroup_report(episodes, **_BOOT)

    # Rows dropped for a non-finite metric never reach the clustering.
    episodes.loc[[1, 2], "rmse"] = np.nan
    assert not subgroup_report(episodes, **_BOOT).estimates.empty


def _device_rows(
    dataset: str, spec: dict[str, list[str]]
) -> list[dict[str, str | float]]:
    return [
        {
            "model": "A",
            "dataset": dataset,
            "patient_id": patient,
            "anchor": f"e{i}",
            "rmse": 1.0 + 0.1 * len(patient) + 0.2 * i,
            "device": device,
        }
        for device, patients in spec.items()
        for i, patient in enumerate(patients)
    ]


def test_subgroup_report_omits_sparse_overlapping_and_missing_references(
    caplog: pytest.LogCaptureFixture,
) -> None:
    episodes = pd.DataFrame(
        _device_rows(
            "d1",
            {
                "A": ["a1", "a2", "a3", "shared"],
                "B": ["b1", "b2", "shared"],  # shares a patient with the reference
                "C": ["c1"],  # a single patient
                "D": ["d1", "d2"],
            },
        )
        # d2 has no reference group at all.
        + _device_rows("d2", {"B": ["x1", "x2"]})
    )

    report = subgroup_report(episodes, references={"device": "A"}, **_BOOT)

    assert report.comparisons["group"].tolist() == ["D"]
    assert report.comparisons["dataset"].tolist() == ["d1"]
    assert set(report.estimates["group"]) == {"A", "B", "C", "D"}
    assert "shares patients with reference 'A'" in caplog.text
    assert "group 'C' has fewer than two patients" in caplog.text
    assert "reference 'A' is absent" in caplog.text


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"group_cols": ["nope"]}, "group_cols not found"),
        ({"group_cols": ["model", "sex"]}, "unknown demographic field"),
        ({"group_cols": ["age_at_diagnosis"]}, "no default bins"),
        ({"bins": {"bmi": [0, 1]}}, "bins given for fields that are not analysed"),
        ({"bins": {"sex": [0, 1]}}, "must not define bins"),
        ({"bins": {"age_years": [5.0]}}, "at least two edges"),
        ({"bins": {"age_years": [0.0, float("nan"), 40.0]}}, "must not contain NaN"),
        ({"references": {"bmi": "[0, 18.5)"}}, "not analysed"),
        ({"references": {"sex": "unspecified"}}, "is in no dataset or model"),
        ({"n_boot": 0}, "n_boot"),
    ],
)
def test_subgroup_report_validates_inputs(kwargs: dict, match: str) -> None:
    episodes = pd.DataFrame(
        {
            "model": "A",
            "dataset": "d1",
            "patient_id": ["p1", "p2"],
            "anchor": "e0",
            "rmse": [1.0, 2.0],
            "sex": ["F", "M"],
            "age_years": [30.0, 40.0],
            "age_at_diagnosis": [10.0, 12.0],
        }
    )
    kwargs = {**_BOOT, **kwargs}
    with pytest.raises(ValueError, match=match):
        subgroup_report(episodes, **kwargs)


def test_subgroup_report_requires_core_columns_and_handles_no_demographics() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        subgroup_report(pd.DataFrame({"model": ["A"], "rmse": [1.0]}))

    bare = pd.DataFrame(
        {"model": "A", "dataset": "d1", "patient_id": ["p1"], "rmse": [1.0]}
    )
    report = subgroup_report(bare)
    assert report.estimates.empty and report.comparisons.empty
    assert "group" in report.estimates.columns


def _comparison(
    field: str, group: str, delta: float, significant: bool
) -> dict[str, str | float | bool]:
    return {
        "dataset": "d1",
        "model": "A",
        "field": field,
        "group": group,
        "reference": "ref",
        "delta": delta,
        "ci_low": delta - 0.1,
        "ci_high": delta + 0.1,
        "significant": significant,
    }


def test_fairness_summary_counts_and_worst_group_direction() -> None:
    comparisons = pd.DataFrame(
        [
            _comparison("device", "B", 0.5, True),
            _comparison("device", "C", -0.3, True),
            _comparison("device", "D", 0.1, False),
            _comparison("sex", "M", 0.2, False),
        ]
    )
    report = SubgroupReport(estimates=pd.DataFrame(), comparisons=comparisons)

    error = {r["field"]: r for r in fairness_summary(report).to_dict("records")}
    device = error["device"]
    assert [device["n_compared"], device["n_differ"], device["n_worse"]] == [3, 2, 1]
    assert device["worst_group"] == "B"
    assert device["worst_delta"] == pytest.approx(0.5)
    assert [error["sex"]["n_differ"], error["sex"]["n_worse"]] == [0, 0]

    # For a larger-is-better metric the lowest group is the worst one.
    score = {
        r["field"]: r
        for r in fairness_summary(report, higher_is_better=True).to_dict("records")
    }
    assert score["device"]["worst_group"] == "C"
    assert score["device"]["n_worse"] == 1


def test_fairness_summary_empty_report_keeps_schema() -> None:
    bare = pd.DataFrame(
        {"model": "A", "dataset": "d1", "patient_id": ["p1"], "rmse": [1.0]}
    )
    summary = fairness_summary(subgroup_report(bare))
    assert summary.empty
    assert {"field", "n_differ", "worst_group", "worst_ci_high"} <= set(summary.columns)


def test_fairness_summary_from_subgroup_report() -> None:
    episodes = pd.DataFrame(
        [
            {
                "model": "A",
                "dataset": "d1",
                "patient_id": patient,
                "anchor": f"e{i}",
                "rmse": base + 0.01 * i,
                "device": device,
            }
            for device, base, patients in [
                ("pump", 1.0, ["a1", "a2", "a3"]),
                ("pen", 5.0, ["b1", "b2", "b3"]),
            ]
            for patient in patients
            for i in range(3)
        ]
    )
    report = subgroup_report(episodes, references={"device": "pump"}, **_BOOT)

    summary = fairness_summary(report)

    assert len(summary) == 1
    row = summary.iloc[0]
    assert (row["field"], row["reference"], row["worst_group"]) == (
        "device",
        "pump",
        "pen",
    )
    assert (row["n_compared"], row["n_differ"], row["n_worse"]) == (1, 1, 1)
    assert row["worst_delta"] == pytest.approx(4.0)
    assert row["worst_ci_low"] > 0
