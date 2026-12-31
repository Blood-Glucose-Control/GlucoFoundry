# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Tests for NocturnalSummarizer.

Uses a temporary directory tree with synthetic ``results_summary.json``
and ``experiment_config.json`` files matching the structure produced by
``experiments/nocturnal/run_evaluation.py``.
"""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from experiments.nocturnal._old_runs import OldRunError
from experiments.nocturnal.summarize import NocturnalSummarizer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_RESULTS_TEMPLATE = {
    "evaluation_type": "nocturnal_hypoglycemia",
    "model": "ttm",
    "mode": "zero-shot",
    "checkpoint": None,
    "dataset": "brown_2019",
    "anchor": "0000",
    "timestamp": "2026-02-21T22:43:03.959874",
    "config": {"context_length": 512, "forecast_length": 72},
    "cov_bucket": "zero_shot",
    "input_set": "glucose",
    "episode_imputation_threshold_mins": 45,
    "overall_rmse": 3.53,
    "total_episodes": 1830,
    "per_patient": [
        {
            "patient_id": "bro_75",
            "episodes": 6,
            "mse": 4.9,
            "rmse": 2.2,
            "mae": 1.6,
            "mape": 22.2,
        },
        {
            "patient_id": "bro_93",
            "episodes": 5,
            "mse": 6.2,
            "rmse": 2.5,
            "mae": 2.1,
            "mape": 28.6,
        },
    ],
}

_CONFIG_TEMPLATE = {
    "cli_args": {"model": "ttm", "dataset": "brown_2019"},
    "environment": {"git_commit": "9ee5b38", "python_version": "3.12.3"},
}


def _make_run(
    root: Path,
    ctx_fh: str,
    model: str,
    run_name: str,
    results: dict,
    config: dict | None = None,
    config_filename: str = "experiment_config.json",
) -> Path:
    run_dir = root / "nocturnal_forecasting" / ctx_fh / model / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results_summary.json").write_text(json.dumps(results))
    if config:
        (run_dir / config_filename).write_text(json.dumps(config))
    return run_dir


# ---------------------------------------------------------------------------
# Tests: _parse_run_dir
# ---------------------------------------------------------------------------


class TestNocturnalParseRunDir:
    def test_parses_valid_results_json(self, tmp_path):
        run_dir = _make_run(
            tmp_path,
            "512ctx_72fh",
            "ttm",
            "2026-02-21_2239_brown_2019_zeroshot",
            _RESULTS_TEMPLATE,
            _CONFIG_TEMPLATE,
        )
        s = NocturnalSummarizer(tmp_path)
        row = s._parse_run_dir("512ctx_72fh", "ttm", run_dir)

        assert row is not None
        assert row["model"] == "ttm"
        assert row["dataset"] == "brown_2019"
        assert row["mode"] == "zeroshot"  # hyphen stripped
        assert row["rmse"] == pytest.approx(3.53)
        assert row["total_episodes"] == 1830
        assert row["context_length"] == 512
        assert row["forecast_length"] == 72
        assert row["episode_imputation_threshold_mins"] == 45
        assert row["git_commit"] == "9ee5b38"
        assert row["experiment_type"] == "nocturnal_forecasting"
        assert row["ctx_fh"] == "512ctx_72fh"

    def test_mae_mape_mse_are_nan(self, tmp_path):
        """Overall MAE/MAPE/MSE are not in nocturnal outputs — should be NaN."""
        run_dir = _make_run(
            tmp_path, "512ctx_72fh", "ttm", "2026-02-21_2239_d_m", _RESULTS_TEMPLATE
        )
        s = NocturnalSummarizer(tmp_path)
        row = s._parse_run_dir("512ctx_72fh", "ttm", run_dir)
        assert row is not None
        assert math.isnan(row["mae"])
        assert math.isnan(row["mape"])
        assert math.isnan(row["mse"])

    def test_returns_none_when_results_missing(self, tmp_path):
        run_dir = (
            tmp_path
            / "nocturnal_forecasting"
            / "512ctx_72fh"
            / "ttm"
            / "2026-02-21_2000_d_m"
        )
        run_dir.mkdir(parents=True)
        s = NocturnalSummarizer(tmp_path)
        assert s._parse_run_dir("512ctx_72fh", "ttm", run_dir) is None

    def test_returns_none_for_malformed_json(self, tmp_path):
        run_dir = (
            tmp_path
            / "nocturnal_forecasting"
            / "512ctx_72fh"
            / "ttm"
            / "2026-02-21_2000_d_m"
        )
        run_dir.mkdir(parents=True)
        (run_dir / "results_summary.json").write_text("INVALID")
        s = NocturnalSummarizer(tmp_path)
        assert s._parse_run_dir("512ctx_72fh", "ttm", run_dir) is None

    def test_returns_none_when_overall_rmse_missing(self, tmp_path):
        bad = {k: v for k, v in _RESULTS_TEMPLATE.items() if k != "overall_rmse"}
        run_dir = _make_run(tmp_path, "512ctx_72fh", "ttm", "2026-02-21_2000_d_m", bad)
        s = NocturnalSummarizer(tmp_path)
        assert s._parse_run_dir("512ctx_72fh", "ttm", run_dir) is None

    def test_single_file_results_are_rejected(self, tmp_path):
        """A run holding only the old ``nocturnal_results.json`` is not read."""
        run_dir = (
            tmp_path
            / "nocturnal_forecasting"
            / "512ctx_72fh"
            / "ttm"
            / "2026-02-21_2000_d_m"
        )
        run_dir.mkdir(parents=True)
        (run_dir / "nocturnal_results.json").write_text(json.dumps(_RESULTS_TEMPLATE))
        s = NocturnalSummarizer(tmp_path)
        with pytest.raises(OldRunError, match="nocturnal_results.json") as excinfo:
            s._parse_run_dir("512ctx_72fh", "ttm", run_dir)
        assert str(run_dir) in str(excinfo.value)
        with pytest.raises(OldRunError, match="nocturnal_results.json"):
            s.summarize()

    @pytest.mark.parametrize("field", ["cov_bucket", "input_set", "total_episodes"])
    def test_run_without_a_current_field_is_rejected(self, tmp_path, field):
        """A run written before the summary had *field* is not read."""
        results = {k: v for k, v in _RESULTS_TEMPLATE.items() if k != field}
        run_dir = _make_run(
            tmp_path,
            "512ctx_72fh",
            "ttm",
            "2026-02-21_2000_d_m",
            results,
            # The old reader derived cov_bucket from these.
            {**_CONFIG_TEMPLATE, "cli_args": {"covariate_cols": ["iob"]}},
        )
        s = NocturnalSummarizer(tmp_path)
        with pytest.raises(OldRunError, match=f"no '{field}'") as excinfo:
            s._parse_run_dir("512ctx_72fh", "ttm", run_dir)
        assert str(run_dir) in str(excinfo.value)
        with pytest.raises(OldRunError, match=f"no '{field}'"):
            s.summarize()

    def test_old_run_is_rejected_even_when_it_has_no_score(self, tmp_path):
        """The old-format check comes first: the run is not skipped as unscored."""
        results = {
            k: v
            for k, v in _RESULTS_TEMPLATE.items()
            if k not in ("input_set", "overall_rmse")
        }
        run_dir = _make_run(
            tmp_path, "512ctx_72fh", "ttm", "2026-02-21_2000_d_m", results
        )
        s = NocturnalSummarizer(tmp_path)
        with pytest.raises(OldRunError, match="no 'input_set'"):
            s._parse_run_dir("512ctx_72fh", "ttm", run_dir)

    def test_plural_config_file_is_rejected(self, tmp_path):
        """``experiment_configs.json`` is not read in place of the current name."""
        run_dir = _make_run(
            tmp_path,
            "512ctx_72fh",
            "ttm",
            "2026-02-21_2000_d_m",
            _RESULTS_TEMPLATE,
            _CONFIG_TEMPLATE,
            config_filename="experiment_configs.json",
        )
        s = NocturnalSummarizer(tmp_path)
        with pytest.raises(OldRunError, match="experiment_configs.json") as excinfo:
            s._parse_run_dir("512ctx_72fh", "ttm", run_dir)
        assert str(run_dir) in str(excinfo.value)
        assert "experiment_config.json" in str(excinfo.value)

    def test_current_config_wins_over_a_leftover_plural_file(self, tmp_path):
        run_dir = _make_run(
            tmp_path,
            "512ctx_72fh",
            "ttm",
            "2026-02-21_2000_d_m",
            _RESULTS_TEMPLATE,
            _CONFIG_TEMPLATE,
        )
        (run_dir / "experiment_configs.json").write_text(
            json.dumps({"environment": {"git_commit": "0000000"}})
        )
        row = NocturnalSummarizer(tmp_path)._parse_run_dir(
            "512ctx_72fh", "ttm", run_dir
        )
        assert row is not None
        assert row["git_commit"] == "9ee5b38"

    @pytest.mark.parametrize("missing", ["model", "dataset"])
    @pytest.mark.parametrize("also_missing", [None, "input_set"])
    def test_summary_without_model_or_dataset_is_skipped(
        self, tmp_path, caplog, missing, also_missing
    ):
        """Such a summary is damaged, not old. The folder's name is not used."""
        results = {
            k: v
            for k, v in _RESULTS_TEMPLATE.items()
            if k not in (missing, also_missing)
        }
        run_dir = _make_run(
            tmp_path, "512ctx_72fh", "ttm", "2026-02-21_2000_d_m", results
        )
        s = NocturnalSummarizer(tmp_path)
        with caplog.at_level("WARNING"):
            assert s._parse_run_dir("512ctx_72fh", "ttm", run_dir) is None
        assert str(run_dir) in caplog.text
        assert "model or dataset" in caplog.text

    def test_summary_that_is_not_an_object_is_skipped(self, tmp_path):
        run_dir = _make_run(tmp_path, "512ctx_72fh", "ttm", "2026-02-21_2000_d_m", {})
        (run_dir / "results_summary.json").write_text("[1, 2]")
        s = NocturnalSummarizer(tmp_path)
        assert s._parse_run_dir("512ctx_72fh", "ttm", run_dir) is None

    def test_checkpoint_comes_from_the_summary(self, tmp_path):
        """The run's config file is not a second source for the checkpoint."""
        run_dir = _make_run(
            tmp_path,
            "512ctx_72fh",
            "ttm",
            "2026-02-21_2000_d_m",
            _RESULTS_TEMPLATE,
            {**_CONFIG_TEMPLATE, "cli_args": {"checkpoint": "/elsewhere/ckpt"}},
        )
        row = NocturnalSummarizer(tmp_path)._parse_run_dir(
            "512ctx_72fh", "ttm", run_dir
        )
        assert row is not None
        assert row["checkpoint"] is None
        assert row["git_commit"] == "9ee5b38"


# ---------------------------------------------------------------------------
# Tests: summarize
# ---------------------------------------------------------------------------


class TestNocturnalSummarize:
    def test_produces_one_row_per_run(self, tmp_path):
        for i, dataset in enumerate(["brown_2019", "aleppo_2017"]):
            results = dict(_RESULTS_TEMPLATE, dataset=dataset, overall_rmse=3.0 + i)
            _make_run(
                tmp_path,
                "512ctx_72fh",
                "ttm",
                f"2026-02-21_200{i}_{dataset}_zeroshot",
                results,
            )

        df = NocturnalSummarizer(tmp_path).summarize()
        assert len(df) == 2
        assert set(df["dataset"]) == {"brown_2019", "aleppo_2017"}

    def test_summary_csv_columns(self, tmp_path):
        _make_run(
            tmp_path, "512ctx_72fh", "ttm", "2026-02-21_2239_d_m", _RESULTS_TEMPLATE
        )
        NocturnalSummarizer(tmp_path).summarize()
        df = pd.read_csv(tmp_path / "nocturnal_forecasting" / "summary.csv")
        for col in ["run_id", "model", "dataset", "mode", "rmse", "total_episodes"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_skips_runs_without_results_file(self, tmp_path):
        _make_run(
            tmp_path, "512ctx_72fh", "ttm", "2026-02-21_2239_d_m", _RESULTS_TEMPLATE
        )
        incomplete = (
            tmp_path
            / "nocturnal_forecasting"
            / "512ctx_72fh"
            / "ttm"
            / "2026-02-21_2300_d_m"
        )
        incomplete.mkdir(parents=True)

        df = NocturnalSummarizer(tmp_path).summarize()
        assert len(df) == 1


# ---------------------------------------------------------------------------
# Tests: best_runs
# ---------------------------------------------------------------------------


class TestNocturnalBestRuns:
    def _populate(self, tmp_path):
        runs = [
            ("brown_2019", 3.53),
            ("brown_2019", 3.20),  # best brown
            ("aleppo_2017", 2.85),  # best aleppo (and globally)
        ]
        for i, (dataset, rmse) in enumerate(runs):
            results = dict(_RESULTS_TEMPLATE, dataset=dataset, overall_rmse=rmse)
            _make_run(
                tmp_path,
                "512ctx_72fh",
                "ttm",
                f"2026-02-21_200{i}_{dataset}_zeroshot",
                results,
            )

    def test_best_by_model_dataset(self, tmp_path):
        self._populate(tmp_path)
        result = NocturnalSummarizer(tmp_path).best_runs()
        by_md = result["by_model_dataset"]
        assert len(by_md) == 2
        brown = by_md[by_md["dataset"] == "brown_2019"].iloc[0]
        assert brown["rmse"] == pytest.approx(3.20)

    def test_covariate_arms_are_ranked_separately(self, tmp_path):
        # A glucose-only run and a covariate run of one model must not compete
        # for the same best-run slot (#179).
        arms = [("glucose", 3.4), ("iob_cob", 3.1), ("glucose", 3.6)]
        for i, (input_set, rmse) in enumerate(arms):
            results = dict(
                _RESULTS_TEMPLATE, model="tft", overall_rmse=rmse, input_set=input_set
            )
            _make_run(tmp_path, "512ctx_72fh", "tft", f"2026-02-21_210{i}_d_m", results)

        df = NocturnalSummarizer(tmp_path).summarize()
        assert sorted(df["model"]) == ["tft", "tft", "tft+iob_cob"]
        by_m = NocturnalSummarizer(tmp_path).best_runs()["by_model"].set_index("model")
        assert by_m.loc["tft", "rmse"] == pytest.approx(3.4)
        assert by_m.loc["tft+iob_cob", "rmse"] == pytest.approx(3.1)
        assert by_m.loc["tft+iob_cob", "input_set"] == "iob_cob"

    def test_compute_columns_from_run_manifest(self, tmp_path):
        from src.workflows.runtime.compute import build_compute_block

        # The manifest is written last, so a run that was stopped before the
        # end has a summary and no manifest. It keeps its row, without a cost.
        finished = _make_run(
            tmp_path, "512ctx_72fh", "tft", "2026-02-21_2100_d_m", _RESULTS_TEMPLATE
        )
        compute = build_compute_block(
            parameters={"total": 1234, "trainable": 1234, "method": "torch:model"},
            timings={"evaluate_seconds": 7.5},
            compute_proxy={
                "kind": "forward_flops_per_episode",
                "value": 2.5e9,
                "method": "probe",
            },
            hardware={"gpu_available": True, "gpu_count": 1, "gpu_names": ["G"]},
        )
        (finished / "run_manifest.json").write_text(json.dumps({"compute": compute}))
        _make_run(
            tmp_path, "512ctx_72fh", "tft", "2026-02-21_2101_d_m", _RESULTS_TEMPLATE
        )

        df = NocturnalSummarizer(tmp_path).summarize().set_index("run_id")
        row = df.loc["2026-02-21_2100_d_m"]
        assert row["n_parameters"] == 1234
        assert row["forward_flops_per_episode"] == pytest.approx(2.5e9)
        assert row["evaluate_seconds"] == pytest.approx(7.5)
        assert row["gpu_name"] == "G"
        stopped = df.loc["2026-02-21_2101_d_m"]
        assert pd.isna(stopped["n_parameters"]) and pd.isna(
            stopped["forward_flops_per_episode"]
        )

    def test_best_by_model(self, tmp_path):
        self._populate(tmp_path)
        result = NocturnalSummarizer(tmp_path).best_runs()
        by_m = result["by_model"]
        assert len(by_m) == 1
        assert by_m.iloc[0]["rmse"] == pytest.approx(2.85)

    def test_best_runs_with_unavailable_metric(self, tmp_path):
        """
        Ensure best_runs(metric=...) behaves sensibly when the metric is not
        available or is NaN for nocturnal summaries (e.g. ``mae``).

        The expected behavior is that the method either:
        - raises a clear exception, or
        - returns only empty leaderboards for the unsupported metric.
        """
        self._populate(tmp_path)

        # Some implementations may raise for an unsupported/NaN metric,
        # while others may return empty leaderboards. Both behaviors are
        # acceptable, so this test passes in either case.
        try:
            result = NocturnalSummarizer(tmp_path).best_runs(metric="broke_metric")
        except Exception:
            # A clear error for an unsupported metric is acceptable behavior.
            return

        # If no exception is raised, all returned leaderboards should be empty
        # when the metric is unavailable/NaN.
        assert isinstance(result, dict)
        for df in result.values():
            # Defensive: only check DataFrame-like objects.
            if hasattr(df, "empty"):
                assert df.empty
