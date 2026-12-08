# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for stats input adapters (run manifests -> score table)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.evaluation.stats import critical_difference, score_matrix_from_runs
from src.workflows.runtime.manifest_reader import RunRecord


def _run(dataset: str, method: str, **metrics: float) -> RunRecord:
    return RunRecord(
        path=Path(f"/runs/{dataset}/{method}/run_manifest.json"),
        manifest={
            "data_config_paths": [f"configs/data/{dataset}.yaml"],
            "model_config_path": f"configs/models/{method}.yaml",
            "key_metrics": dict(metrics),
        },
    )


def _dataset(run: RunRecord) -> str:
    return run.manifest["data_config_paths"][0].split("/")[-1].removesuffix(".yaml")


def _method(run: RunRecord) -> str:
    return run.manifest["model_config_path"].split("/")[-1].removesuffix(".yaml")


def test_score_matrix_shape_and_values() -> None:
    records = [
        _run(ds, mdl, rmse=val)
        for ds in ("d1", "d2", "d3")
        for mdl, val in (("A", 1.0), ("B", 2.0), ("C", 3.0))
    ]
    matrix = score_matrix_from_runs(
        records, method=_method, dataset=_dataset, metric="rmse"
    )
    assert list(matrix.index) == ["d1", "d2", "d3"]
    assert list(matrix.columns) == ["A", "B", "C"]
    assert matrix.loc["d2", "B"] == pytest.approx(2.0)
    # The result feeds critical_difference directly.
    res = critical_difference(matrix)
    assert res.average_ranks["A"] == pytest.approx(1.0)
    assert res.average_ranks["C"] == pytest.approx(3.0)


def test_score_matrix_aggregates_duplicate_cells() -> None:
    records = [
        _run("d1", "A", rmse=1.0),
        _run("d1", "A", rmse=3.0),  # repeat/seed of the same (dataset, method)
        _run("d1", "B", rmse=5.0),
        _run("d2", "A", rmse=2.0),
        _run("d2", "B", rmse=4.0),
    ]
    matrix = score_matrix_from_runs(
        records, method=_method, dataset=_dataset, metric="rmse"
    )
    assert matrix.loc["d1", "A"] == pytest.approx(2.0)  # mean(1, 3)


def test_score_matrix_custom_aggregate() -> None:
    records = [
        _run("d1", "A", rmse=1.0),
        _run("d1", "A", rmse=3.0),
        _run("d1", "B", rmse=5.0),
        _run("d2", "A", rmse=2.0),
        _run("d2", "B", rmse=4.0),
    ]
    matrix = score_matrix_from_runs(
        records,
        method=_method,
        dataset=_dataset,
        metric="rmse",
        aggregate=lambda v: float(np.min(v)),
    )
    assert matrix.loc["d1", "A"] == pytest.approx(1.0)  # min(1, 3)


def test_score_matrix_skips_runs_missing_the_metric() -> None:
    records = [
        _run("d1", "A", rmse=1.0),
        _run("d1", "B", mae=9.0),  # no rmse -> treated as missing cell
        _run("d2", "A", rmse=2.0),
        _run("d2", "B", rmse=4.0),
    ]
    with pytest.raises(ValueError, match="Missing cells"):
        score_matrix_from_runs(records, method=_method, dataset=_dataset, metric="rmse")


def test_score_matrix_incomplete_grid_raises() -> None:
    records = [
        _run("d1", "A", rmse=1.0),
        _run("d1", "B", rmse=2.0),
        _run("d2", "A", rmse=3.0),
        # d2/B never ran
    ]
    with pytest.raises(ValueError, match="incomplete score grid"):
        score_matrix_from_runs(records, method=_method, dataset=_dataset, metric="rmse")


def test_score_matrix_no_run_reports_metric_raises() -> None:
    records = [_run("d1", "A", mae=1.0), _run("d2", "A", mae=2.0)]
    with pytest.raises(ValueError, match="no runs report metric"):
        score_matrix_from_runs(records, method=_method, dataset=_dataset, metric="rmse")
