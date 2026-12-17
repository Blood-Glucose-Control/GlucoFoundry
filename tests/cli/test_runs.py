# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``glucofoundry runs`` CLI (#149)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from src.cli import main as cli_main
from src.utils.unit import GLUCOSE_CONVERSION_POLICY
from src.workflows.runtime.manifest import (
    build_run_manifest,
    utc_now,
    write_run_manifest,
)


def _write(root: Path, run_id: str, **overrides: Any) -> None:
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
    write_run_manifest(output_dir=root / run_id, manifest=build_run_manifest(**base))


def test_runs_list_table_shows_each_run_and_metrics(tmp_path, capsys) -> None:
    _write(tmp_path, "run-a", key_metrics={"rmse": 1.0})
    _write(tmp_path, "run-b", key_metrics={"rmse": 0.5})

    rc = cli_main.main(["runs", "list", "--root", str(tmp_path)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "run-a" in out and "run-b" in out
    assert "rmse" in out


def test_runs_list_json_format(tmp_path, capsys) -> None:
    _write(tmp_path, "run-a", key_metrics={"rmse": 0.25})

    rc = cli_main.main(["runs", "list", "--root", str(tmp_path), "--format", "json"])
    out = capsys.readouterr().out

    assert rc == 0
    rows = json.loads(out)
    assert rows[0]["run_id"] == "run-a"
    assert rows[0]["rmse"] == 0.25


def test_runs_list_filters_by_status(tmp_path, capsys) -> None:
    _write(tmp_path, "ok", status="success")
    _write(tmp_path, "bad", status="failed")

    rc = cli_main.main(
        [
            "runs",
            "list",
            "--root",
            str(tmp_path),
            "--status",
            "failed",
            "--format",
            "csv",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert "bad" in out
    assert "ok" not in out.replace("workflow_name", "")


def test_runs_list_empty_root(tmp_path, capsys) -> None:
    rc = cli_main.main(["runs", "list", "--root", str(tmp_path)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "No run manifests found" in out


def test_runs_list_empty_root_json_is_valid(tmp_path, capsys) -> None:
    rc = cli_main.main(["runs", "list", "--root", str(tmp_path), "--format", "json"])
    out = capsys.readouterr().out

    assert rc == 0
    assert json.loads(out) == []


def test_runs_best_minimizes_by_default(tmp_path, capsys) -> None:
    _write(tmp_path, "hi", key_metrics={"rmse": 2.0})
    _write(tmp_path, "lo", key_metrics={"rmse": 0.5})

    rc = cli_main.main(["runs", "best", "--root", str(tmp_path), "--metric", "rmse"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "lo" in out
    assert "hi" not in out


def test_runs_best_requires_one_policy_and_lists_unknown_provenance(
    tmp_path, capsys
) -> None:
    _write(tmp_path, "current", key_metrics={"rmse": 1.0})
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "run_manifest.json").write_text(
        json.dumps({"run_id": "legacy", "key_metrics": {"rmse": 0.5}}),
        encoding="utf-8",
    )
    best = ["runs", "best", "--root", str(tmp_path), "--metric", "rmse"]

    assert cli_main.main([*best, "--format", "json"]) == 1
    captured = capsys.readouterr()
    assert "--glucose-policy" in captured.err
    assert not captured.out

    for policy, run_id in (
        (GLUCOSE_CONVERSION_POLICY, "current"),
        ("unknown", "legacy"),
    ):
        assert (
            cli_main.main([*best, "--glucose-policy", policy, "--format", "json"]) == 0
        )
        row = json.loads(capsys.readouterr().out)
        assert row["run_id"] == run_id
        assert row["loader_glucose_conversion_policy"] == policy

    assert (
        cli_main.main(["runs", "list", "--root", str(tmp_path), "--format", "csv"]) == 0
    )
    assert "loader_glucose_conversion_policy" in capsys.readouterr().out.splitlines()[0]


def test_runs_best_maximize_flag(tmp_path, capsys) -> None:
    _write(tmp_path, "hi", key_metrics={"acc": 0.9})
    _write(tmp_path, "lo", key_metrics={"acc": 0.1})

    rc = cli_main.main(
        ["runs", "best", "--root", str(tmp_path), "--metric", "acc", "--maximize"]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert "hi" in out


def test_runs_best_missing_metric_returns_error(tmp_path, capsys) -> None:
    _write(tmp_path, "r", key_metrics={"rmse": 1.0})

    rc = cli_main.main(["runs", "best", "--root", str(tmp_path), "--metric", "nope"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "No run reports metric 'nope'" in out


def test_runs_requires_subcommand() -> None:
    with pytest.raises(SystemExit):
        cli_main.main(["runs"])


def test_runs_list_sort_by_metric(tmp_path, capsys) -> None:
    _write(tmp_path, "hi", key_metrics={"rmse": 2.0})
    _write(tmp_path, "lo", key_metrics={"rmse": 0.5})

    cli_main.main(
        [
            "runs",
            "list",
            "--root",
            str(tmp_path),
            "--sort-by",
            "rmse",
            "--format",
            "json",
        ]
    )
    rows = json.loads(capsys.readouterr().out)
    assert [r["run_id"] for r in rows] == ["lo", "hi"]

    cli_main.main(
        [
            "runs",
            "list",
            "--root",
            str(tmp_path),
            "--sort-by",
            "rmse",
            "--desc",
            "--format",
            "json",
        ]
    )
    rows = json.loads(capsys.readouterr().out)
    assert [r["run_id"] for r in rows] == ["hi", "lo"]


def test_runs_list_metrics_subset(tmp_path, capsys) -> None:
    _write(tmp_path, "r", key_metrics={"rmse": 0.3, "mae": 0.1})

    cli_main.main(
        [
            "runs",
            "list",
            "--root",
            str(tmp_path),
            "--metrics",
            "rmse",
            "--format",
            "json",
        ]
    )
    rows = json.loads(capsys.readouterr().out)
    assert "rmse" in rows[0]
    assert "mae" not in rows[0]


def test_runs_list_sort_by_with_missing_values_does_not_crash(tmp_path, capsys) -> None:
    _write(tmp_path, "has", key_metrics={"rmse": 0.5})
    _write(tmp_path, "miss1", key_metrics={})
    _write(tmp_path, "miss2", key_metrics={})

    rc = cli_main.main(
        [
            "runs",
            "list",
            "--root",
            str(tmp_path),
            "--sort-by",
            "rmse",
            "--format",
            "json",
        ]
    )
    rows = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert rows[0]["run_id"] == "has"
