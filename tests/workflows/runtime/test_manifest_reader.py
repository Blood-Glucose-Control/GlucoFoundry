# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the run-manifest reader (#149).

Exercises enumeration, filtering, comparison, and best-run selection over
fixture manifests written by ``build_run_manifest`` / ``write_run_manifest``.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from src.workflows.runtime.compute import build_compute_block
from src.workflows.runtime.manifest import (
    MANIFEST_SCHEMA_VERSION,
    build_run_manifest,
    utc_now,
    write_run_manifest,
)
from src.workflows.runtime.manifest_reader import (
    best_run,
    filter_runs,
    load_manifest,
    load_runs,
    metric_names,
    summarize_runs,
    to_dataframe,
)


def _write(root: Path, run_id: str, **overrides: Any) -> Path:
    start = utc_now()
    base: dict[str, Any] = {
        "run_id": run_id,
        "workflow_name": "demo",
        "workflow_version": "v1",
        "created_at_utc": start,
        "started_at_utc": start,
        "ended_at_utc": start + timedelta(seconds=10),
        "key_metrics": {"rmse": 1.0, "mae": 0.5},
    }
    base.update(overrides)
    manifest = build_run_manifest(**base)
    return write_run_manifest(output_dir=root / run_id, manifest=manifest)


def test_load_runs_enumerates_nested_manifests(tmp_path: Path) -> None:
    _write(tmp_path / "a", "run-a")
    _write(tmp_path / "b" / "nested", "run-b")
    # A non-manifest JSON and a junk file must be ignored by the scan.
    (tmp_path / "other.json").write_text("{}", encoding="utf-8")
    (tmp_path / "a" / "notes.txt").write_text("hi", encoding="utf-8")

    runs = load_runs(tmp_path)

    assert {r.run_id for r in runs} == {"run-a", "run-b"}
    assert all(r.path.name == "run_manifest.json" for r in runs)


def test_load_runs_skips_malformed_manifest(tmp_path: Path) -> None:
    _write(tmp_path / "good", "run-good")
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "run_manifest.json").write_text("{not valid json", encoding="utf-8")

    runs = load_runs(tmp_path)

    assert [r.run_id for r in runs] == ["run-good"]


def test_load_runs_orders_by_started_at(tmp_path: Path) -> None:
    start = utc_now()
    _write(tmp_path / "late", "late", started_at_utc=start + timedelta(hours=1))
    _write(tmp_path / "early", "early", started_at_utc=start)

    runs = load_runs(tmp_path)

    assert [r.run_id for r in runs] == ["early", "late"]


def test_load_runs_sorts_missing_started_at_last(tmp_path: Path) -> None:
    _write(tmp_path / "ts", "with-ts")
    no_ts = tmp_path / "nots"
    no_ts.mkdir()
    (no_ts / "run_manifest.json").write_text(
        json.dumps({"run_id": "no-ts"}), encoding="utf-8"
    )

    runs = load_runs(tmp_path)

    assert [r.run_id for r in runs] == ["with-ts", "no-ts"]


def test_key_metrics_drops_non_numeric(tmp_path: Path) -> None:
    _write(tmp_path / "r", "r", key_metrics={"rmse": 0.3, "note": "skip", "ok": True})

    (record,) = load_runs(tmp_path)

    assert record.key_metrics == {"rmse": 0.3}


def test_key_metrics_drops_non_finite(tmp_path: Path) -> None:
    _write(tmp_path / "r", "r", key_metrics={"rmse": float("nan"), "mae": 0.5})

    (record,) = load_runs(tmp_path)

    assert record.key_metrics == {"mae": 0.5}


def test_best_run_ignores_nan_metric(tmp_path: Path) -> None:
    _write(tmp_path / "nan", "nan-run", key_metrics={"rmse": float("nan")})
    _write(tmp_path / "ok", "ok-run", key_metrics={"rmse": 0.9})

    assert best_run(load_runs(tmp_path), "rmse").run_id == "ok-run"


def test_non_dict_key_metrics_is_treated_as_empty(tmp_path: Path) -> None:
    # A malformed-but-valid manifest must not break enumeration.
    manifest_dir = tmp_path / "bad"
    manifest_dir.mkdir()
    (manifest_dir / "run_manifest.json").write_text(
        json.dumps({"run_id": "weird", "key_metrics": []}), encoding="utf-8"
    )

    (record,) = load_runs(tmp_path)

    assert record.run_id == "weird"
    assert record.key_metrics == {}
    assert metric_names([record]) == []


def test_filter_runs_by_status_and_workflow(tmp_path: Path) -> None:
    _write(tmp_path / "ok", "ok", status="success")
    _write(tmp_path / "bad", "bad", status="failed")
    _write(tmp_path / "other", "other", workflow_name="elsewhere")

    runs = load_runs(tmp_path)

    assert {r.run_id for r in filter_runs(runs, status="failed")} == {"bad"}
    assert {r.run_id for r in filter_runs(runs, workflow_name="demo")} == {"ok", "bad"}


def test_metric_names_is_sorted_union(tmp_path: Path) -> None:
    _write(tmp_path / "a", "a", key_metrics={"rmse": 1.0})
    _write(tmp_path / "b", "b", key_metrics={"mae": 2.0, "rmse": 0.5})

    assert metric_names(load_runs(tmp_path)) == ["mae", "rmse"]


def test_best_run_minimizes_by_default_and_maximizes_on_request(tmp_path: Path) -> None:
    _write(tmp_path / "hi", "hi", key_metrics={"rmse": 2.0})
    _write(tmp_path / "lo", "lo", key_metrics={"rmse": 0.5})

    runs = load_runs(tmp_path)

    assert best_run(runs, "rmse").run_id == "lo"
    assert best_run(runs, "rmse", maximize=True).run_id == "hi"
    assert best_run(runs, "nonexistent") is None


def test_summarize_runs_merges_metrics_and_restricts(tmp_path: Path) -> None:
    _write(tmp_path / "r", "r", key_metrics={"rmse": 0.3, "mae": 0.1})

    rows = summarize_runs(load_runs(tmp_path), metrics=["rmse"])

    assert rows[0]["run_id"] == "r"
    assert rows[0]["rmse"] == 0.3
    assert "mae" not in rows[0]


def test_to_dataframe_has_one_row_per_run(tmp_path: Path) -> None:
    _write(tmp_path / "a", "a")
    _write(tmp_path / "b", "b")

    frame = to_dataframe(load_runs(tmp_path))

    assert len(frame) == 2
    assert set(frame["run_id"]) == {"a", "b"}
    assert "rmse" in frame.columns


def test_load_runs_on_missing_root_returns_empty(tmp_path: Path) -> None:
    assert load_runs(tmp_path / "does-not-exist") == []


def test_load_manifest_round_trips(tmp_path: Path) -> None:
    path = _write(tmp_path / "r", "r")

    manifest = load_manifest(path)

    assert manifest["run_id"] == "r"
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION


def test_summary_flattens_the_compute_block(tmp_path: Path) -> None:
    compute = build_compute_block(
        parameters={"total": 1200, "trainable": 300, "method": "torch:model"},
        timings={"fit_seconds": 4.0, "evaluate_seconds": 2.5, "load_seconds": None},
        compute_proxy={
            "kind": "forward_flops_per_episode",
            "value": 9e9,
            "method": "m",
        },
        hardware={"gpu_available": True, "gpu_count": 1, "gpu_names": ["GPU-X"]},
    )
    _write(tmp_path, "c", compute=compute)
    row = load_runs(tmp_path)[0].summary()
    assert row["n_parameters"] == 1200
    assert row["n_trainable_parameters"] == 300
    assert row["fit_seconds"] == 4.0 and row["evaluate_seconds"] == 2.5
    assert row["gpu_name"] == "GPU-X"
    assert row["compute_proxy_kind"] == "forward_flops_per_episode"
    assert row["compute_proxy_value"] == 9e9
    # Compute columns survive a metrics filter.
    assert summarize_runs(load_runs(tmp_path), metrics=["rmse"])[0]["n_parameters"]


def test_schema_2_0_manifests_still_load(tmp_path: Path) -> None:
    path = _write(tmp_path, "old")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["schema_version"] = "2.0"
    del manifest["compute"]
    path.write_text(json.dumps(manifest), encoding="utf-8")

    row = load_runs(tmp_path)[0].summary()
    assert row["run_id"] == "old"
    assert row["n_parameters"] is None and row["gpu_name"] is None
