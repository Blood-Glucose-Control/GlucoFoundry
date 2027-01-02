"""Covariate uplift report and run matrix (#179, part 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

from experiments.nocturnal._old_runs import OldRunError
from experiments.nocturnal.covariate_uplift import (
    covariate_coverage,
    covariate_uplift,
    write_report,
)
from experiments.nocturnal.scripts.evaluation import covariate_matrix
from experiments.nocturnal.scripts.evaluation.covariate_matrix import plan_matrix

PATIENTS = ("p1", "p2", "p3", "p4")
NIGHTS = ("2024-01-01T00:00:00", "2024-01-02T00:00:00", "2024-01-03T00:00:00")
HORIZON = 4


def _write_run(
    root: Path,
    name: str,
    *,
    model: str = "m",
    dataset: str = "d",
    input_set: Optional[str] = "glucose",
    covariates: List[str] | None = None,
    mode: str = "zero-shot",
    error: float = 1.0,
    drop: int = 0,
    present: Any = None,
    id_offset: int = 0,
    horizon: int = HORIZON,
    summary_extra: Dict[str, Any] | None = None,
) -> Path:
    """One run: every episode's forecast is off by *error* at every step."""
    run = root / name
    run.mkdir(parents=True)
    covariates = covariates or []
    keys = [(p, a) for p in PATIENTS for a in NIGHTS][drop:]
    ids = [f"{p}::ep{i + id_offset:03d}" for i, (p, _a) in enumerate(keys)]
    actuals = np.full((len(keys), horizon), 5.0)
    predictions = actuals + error
    np.savez(
        run / "forecasts.npz",
        predictions=predictions,
        actuals=actuals,
        episode_ids=np.array(ids),
    )
    if present is None:
        present = ",".join(covariates)
    episodes = pd.DataFrame(
        {
            "episode_id": ids,
            "patient_id": [p for p, _ in keys],
            "anchor": [a for _, a in keys],
            "rmse": np.full(len(keys), abs(error)),
        }
    )
    if present is not False:
        episodes["covariates_present"] = (
            present if isinstance(present, list) else [present] * len(keys)
        )
    episodes.to_parquet(run / "episodes.parquet")
    summary: Dict[str, Any] = {
        "model": model,
        "dataset": dataset,
        "mode": mode,
        "configured_covariates": covariates,
        "effective_covariates": covariates,
        **(summary_extra or {}),
    }
    if input_set is not None:
        summary["input_set"] = input_set
    (run / "results_summary.json").write_text(json.dumps(summary))
    return run


def _report(runs, **kwargs):
    kwargs.setdefault("n_boot", 200)
    return covariate_uplift(runs, **kwargs)


class TestUplift:
    def test_paired_uplift(self, tmp_path):
        runs = [
            _write_run(tmp_path, "g", error=1.0),
            _write_run(
                tmp_path,
                "c",
                input_set="iob",
                covariates=["iob"],
                error=0.5,
                id_offset=50,  # episode ids are run-local; pairing ignores them
            ),
        ]
        report = _report(runs, episode_metrics=["rmse"])
        assert report.skipped.empty
        table = report.uplift.set_index(["metric", "weighting"])
        mae = table.loc[("mae", "step")]
        assert mae["glucose"] == pytest.approx(1.0)
        assert mae["covariate"] == pytest.approx(0.5)
        assert mae["uplift"] == pytest.approx(0.5)  # positive: covariates help
        assert mae["n_paired"] == 12 and mae["n_patients"] == 4
        assert mae["coverage"] == 1.0
        assert table.loc[("rmse", "step"), "uplift"] == pytest.approx(0.5)
        assert table.loc[("rmse", "episode"), "uplift"] == pytest.approx(0.5)
        assert set(report.uplift["regime"]) == {"zero_shot"}

    def test_mismatched_episodes_are_not_inner_joined(self, tmp_path):
        runs = [
            _write_run(tmp_path, "g"),
            _write_run(tmp_path, "c", input_set="iob", covariates=["iob"], drop=1),
        ]
        report = _report(runs)
        assert report.uplift.empty
        row = report.skipped.iloc[0]
        assert row["reason"] == "episode_mismatch"
        assert "1 episodes only in the glucose arm" in row["detail"]

    def test_coverage_gate(self, tmp_path):
        present = ["iob,cob"] * 6 + ["iob"] * 6
        runs = [
            _write_run(tmp_path, "g"),
            _write_run(
                tmp_path,
                "c",
                input_set="iob_cob",
                covariates=["iob", "cob"],
                present=present,
            ),
        ]
        report = _report(runs)
        assert report.uplift.empty
        assert report.skipped.iloc[0]["reason"] == "low_coverage"
        assert "coverage 0.500" in report.skipped.iloc[0]["detail"]

        lenient = _report(runs, min_covariate_coverage=0.5)
        assert lenient.skipped.empty
        assert lenient.uplift["coverage"].iloc[0] == 0.5

    def test_a_run_without_covariates_present_stops_the_report(self, tmp_path):
        # The evaluation always writes the column, in the glucose arm too.
        for arm, input_set, covariates in (("g", "glucose", []), ("c", "iob", ["iob"])):
            root = tmp_path / arm
            runs = [
                _write_run(root, "g", present=False if arm == "g" else None),
                _write_run(
                    root,
                    "c",
                    input_set="iob",
                    covariates=["iob"],
                    present=False if arm == "c" else None,
                ),
            ]
            with pytest.raises(OldRunError, match="covariates_present") as error:
                _report(runs)
            assert str(root / arm) in str(error.value)

    def test_runs_without_finite_steps_are_skipped_before_ranking(self, tmp_path):
        # Three glucose-only models on two datasets would be ranked; one run
        # with no finite step must be skipped, not ranked with a NaN MAE.
        runs = [
            _write_run(tmp_path, f"{m}_{d}", model=m, dataset=d)
            for m in ("a", "b", "c")
            for d in ("d1", "d2")
        ]
        npz = np.load(runs[0] / "forecasts.npz")
        np.savez(
            runs[0] / "forecasts.npz",
            predictions=np.full_like(npz["predictions"], np.nan),
            actuals=npz["actuals"],
            episode_ids=npz["episode_ids"],
        )
        report = _report(runs)
        assert report.skipped.iloc[0]["reason"] == "no_finite_steps"
        assert report.skipped.iloc[0]["model"] == "a"
        assert not report.glucose_means["mae"].isna().any()

    def test_a_run_without_input_set_stops_the_analysis(self, tmp_path):
        runs = [_write_run(tmp_path, "g"), _write_run(tmp_path, "old", input_set=None)]
        with pytest.raises(OldRunError, match="input_set"):
            _report(runs)

    def test_duplicate_arms(self, tmp_path):
        runs = [
            _write_run(tmp_path, "g1"),
            _write_run(tmp_path, "g2"),
            _write_run(tmp_path, "c", input_set="iob", covariates=["iob"]),
        ]
        reasons = _report(runs).skipped["reason"].tolist()
        assert reasons.count("duplicate_runs") == 2
        assert "no_glucose_arm" in reasons

    def test_regimes_are_not_mixed(self, tmp_path):
        runs = [
            _write_run(tmp_path, "g", mode="fine-tuned"),
            _write_run(tmp_path, "c", input_set="iob", covariates=["iob"]),
        ]
        report = _report(runs)
        assert report.uplift.empty
        assert report.skipped.iloc[0]["reason"] == "no_glucose_arm"
        assert report.skipped.iloc[0]["regime"] == "zero_shot"

    def test_arm_without_covariates(self, tmp_path):
        runs = [
            _write_run(tmp_path, "g"),
            _write_run(tmp_path, "c", input_set="iob", covariates=[]),
        ]
        assert _report(runs).skipped.iloc[0]["reason"] == "no_covariates"

    def test_missing_channel_is_gated_on_the_configured_covariates(self, tmp_path):
        # Brown has no COB: the iob_cob run recorded effective ["iob"], but its
        # model was configured for iob and cob, so it must not pass as an IOB arm.
        runs = [
            _write_run(tmp_path, "g"),
            _write_run(
                tmp_path,
                "c",
                input_set="iob_cob",
                covariates=["iob", "cob"],
                present="iob",
                summary_extra={"effective_covariates": ["iob"]},
            ),
        ]
        report = _report(runs)
        assert report.uplift.empty
        row = report.skipped.iloc[0]
        assert row["reason"] == "low_coverage"
        assert "iob, cob" in row["detail"]

    def test_a_run_without_configured_covariates_stops_the_report(self, tmp_path):
        # The requested and effective covariates are not read in their place.
        run = _write_run(
            tmp_path,
            "c",
            input_set="iob_cob",
            covariates=["iob", "cob"],
            present="iob",
        )
        summary_path = run / "results_summary.json"
        summary = json.loads(summary_path.read_text())
        del summary["configured_covariates"]
        summary["requested_covariates"] = ["iob", "cob"]
        summary["effective_covariates"] = ["iob"]
        summary_path.write_text(json.dumps(summary))
        with pytest.raises(OldRunError, match="configured_covariates") as error:
            _report([_write_run(tmp_path, "g"), run])
        assert str(run) in str(error.value)

    def test_mismatched_runs_are_never_paired(self, tmp_path):
        runs = [
            _write_run(tmp_path, "g"),
            _write_run(
                tmp_path,
                "c",
                input_set="mismatch",
                summary_extra={"covariate_problems": ["trained with iob"]},
            ),
        ]
        report = _report(runs)
        assert report.uplift.empty
        row = report.skipped.iloc[0]
        assert row["reason"] == "covariate_mismatch"
        assert row["detail"] == "trained with iob"

    def test_different_horizons_are_not_paired(self, tmp_path):
        runs = [
            _write_run(tmp_path, "g"),
            _write_run(
                tmp_path, "c", input_set="iob", covariates=["iob"], horizon=HORIZON + 2
            ),
        ]
        report = _report(runs)
        assert report.uplift.empty
        row = report.skipped.iloc[0]
        assert row["reason"] == "horizon_mismatch"
        assert f"{HORIZON} steps" in row["detail"]

    def test_unreadable_run(self, tmp_path):
        (tmp_path / "empty").mkdir()
        report = _report([tmp_path / "empty"])
        assert report.skipped.iloc[0]["reason"] == "missing_artifacts"

    def test_glucose_ranking(self, tmp_path):
        runs = [
            _write_run(tmp_path, f"{m}_{d}", model=m, dataset=d, error=e)
            for m, e in (("a", 1.0), ("b", 2.0), ("c", 3.0))
            for d in ("d1", "d2")
        ]
        report = _report(runs)
        result = report.glucose_ranking["zero_shot"]
        assert result.average_ranks == {"a": 1.0, "b": 2.0, "c": 3.0}

        partial = _report(runs[:3])
        assert "zero_shot" not in partial.glucose_ranking
        assert any("not every model" in note for note in partial.notes)

    @pytest.mark.parametrize("change", [{"horizon": 2}, {"drop": 1}])
    def test_models_scored_differently_are_not_ranked(self, tmp_path, change):
        runs = [
            _write_run(
                tmp_path,
                f"{model}_{dataset}",
                model=model,
                dataset=dataset,
                error=error,
                **(change if (model, dataset) == ("b", "d2") else {}),
            )
            for model, error in (("a", 0.5), ("b", 1.0), ("c", 1.5))
            for dataset in ("d1", "d2")
        ]
        report = _report(runs)
        assert report.glucose_ranking == {}
        assert any(
            "different episodes or horizons on d2" in note for note in report.notes
        )

    def test_episode_metrics_count_only_the_episodes_they_used(self, tmp_path):
        glucose = _write_run(tmp_path, "g", error=1.0)
        covariate = _write_run(
            tmp_path, "c", input_set="iob", covariates=["iob"], error=0.5
        )
        episodes = pd.read_parquet(covariate / "episodes.parquet")
        missing = (episodes["patient_id"] == "p1") | (episodes.index == 5)
        episodes.loc[missing, "rmse"] = np.nan
        episodes.to_parquet(covariate / "episodes.parquet")
        table = _report([glucose, covariate], episode_metrics=["rmse"]).uplift
        counts = table.set_index(["metric", "weighting"])[["n_paired", "n_patients"]]
        assert counts.loc[("rmse", "episode")].tolist() == [8, 3]
        assert counts.loc[("mae", "step")].tolist() == [12, 4]

    def test_write_report(self, tmp_path):
        runs = [
            _write_run(tmp_path, f"{m}_{d}", model=m, dataset=d, error=e)
            for m, e in (("a", 1.0), ("b", 2.0), ("c", 3.0))
            for d in ("d1", "d2")
        ]
        out = tmp_path / "report"
        written = write_report(_report(runs), out)
        names = {p.name for p in written}
        assert {
            "uplift.csv",
            "skipped.csv",
            "glucose_means.csv",
            "glucose_ranking_zero_shot.csv",
            "uplift_report.json",
        } <= names
        meta = json.loads((out / "uplift_report.json").read_text())
        assert meta["settings"]["min_covariate_coverage"] == 0.8

    def test_rejects_bad_coverage_threshold(self):
        with pytest.raises(ValueError, match="min_covariate_coverage"):
            covariate_uplift([], min_covariate_coverage=1.5)


def test_covariate_coverage():
    frame = pd.DataFrame({"covariates_present": ["iob,cob", "iob", "", None]})
    assert covariate_coverage(frame, ["iob"]) == 0.5
    assert covariate_coverage(frame, ["iob", "cob"]) == 0.25
    assert np.isnan(covariate_coverage(frame.iloc[:0], ["iob"]))


SPEC: Dict[str, Any] = {
    "episode_context_length": 512,
    "forecast_length": 96,
    "datasets": ["d1", "d2"],
    "output_root": "out",
    "extra_args": ["--no-dilate"],
    "models": [
        {
            "model": "chronos2",
            "context_length": 512,
            "input_sets": ["glucose", "iob_cob"],
            "python": "py",
        },
        {
            "model": "tft",
            "context_length": 256,
            "input_sets": ["glucose", "iob"],
            "checkpoints": {"glucose": "ck_g", "iob": "ck_i"},
            "model_configs": {"iob": "cfg.yaml"},
        },
    ],
}


class TestMatrix:
    def test_plans_every_arm_with_fixed_episode_context(self):
        arms = plan_matrix(SPEC)
        assert len(arms) == 8
        first = arms[0]
        assert first.output_dir == Path("out/chronos2/zero_shot/glucose/d1")
        cmd = first.command
        assert cmd[0] == "py"
        assert cmd[cmd.index("--episode-context-length") + 1] == "512"
        # Glucose arm passes the flag with no names: explicitly no covariates.
        assert cmd[cmd.index("--covariate-cols") + 1] == "--strict-covariates"
        assert "--probabilistic" in cmd
        assert cmd[-1] == "--no-dilate"

        cob = next(a for a in arms if a.input_set == "iob_cob")
        cols = cob.command.index("--covariate-cols")
        assert cob.command[cols + 1 : cols + 3] == ["iob", "cob"]

        tft_iob = next(a for a in arms if a.model == "tft" and a.input_set == "iob")
        assert tft_iob.regime == "trained"
        assert tft_iob.command[tft_iob.command.index("--checkpoint") + 1] == "ck_i"
        assert "cfg.yaml" in tft_iob.command
        tft_g = next(a for a in arms if a.model == "tft" and a.input_set == "glucose")
        assert "--model-config" not in tft_g.command

    @pytest.mark.parametrize("suffix", ["", "_rerun01"])
    def test_skip_existing_resolves_outputs_from_the_repo_root(
        self, tmp_path, monkeypatch, suffix
    ):
        repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
        elsewhere.mkdir()
        spec = tmp_path / "spec.yaml"
        spec.write_text(json.dumps(SPEC))
        for arm in plan_matrix(SPEC):
            out = repo / arm.output_dir
            out.mkdir(parents=True)  # with a suffix: a failed first attempt
            run_dir = out.with_name(out.name + suffix)
            run_dir.mkdir(exist_ok=True)
            (run_dir / "results_summary.json").write_text("{}")
        monkeypatch.setattr(covariate_matrix, "REPO_ROOT", repo)
        monkeypatch.chdir(elsewhere)

        def _no_run(*_a, **_k):
            raise AssertionError("an existing arm was rerun")

        monkeypatch.setattr(covariate_matrix.subprocess, "run", _no_run)
        assert covariate_matrix.main([str(spec), "--execute", "--skip-existing"]) == 0

    def test_context_above_episode_context_rejected(self):
        spec = {**SPEC, "episode_context_length": 256}
        with pytest.raises(ValueError, match="episode_context_length"):
            plan_matrix(spec)

    def test_trained_models_need_a_checkpoint_per_arm(self):
        model = {**SPEC["models"][1], "checkpoints": {"glucose": "ck"}}
        with pytest.raises(ValueError, match="one checkpoint per input set"):
            plan_matrix({**SPEC, "models": [model]})

    def test_unknown_input_set(self):
        model = {**SPEC["models"][0], "input_sets": ["insulin"]}
        with pytest.raises(ValueError, match="unknown input sets"):
            plan_matrix({**SPEC, "models": [model]})
