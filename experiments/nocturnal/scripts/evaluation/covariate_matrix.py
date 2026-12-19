#!/usr/bin/env python3
# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0
"""Plan (and optionally run) the covariate comparison matrix (#179).

Every (model, input set, dataset) arm is evaluated with the same
``--episode-context-length``, so all arms score the same episodes and the
uplift report can pair them. Covariates are passed explicitly with
``--strict-covariates``, so a model that would ignore a requested covariate
fails instead of silently running another arm. A requested covariate the
dataset lacks (COB in Brown 2019) does not fail: the run keeps its arm and
records per-episode coverage, and the uplift report lists it as
``low_coverage``.

Spec (YAML)::

    episode_context_length: 512     # >= every model's context_length
    forecast_length: 96
    datasets: [aleppo_2017, brown_2019, lynch_2022]
    output_root: experiments/nocturnal/results/covariate_matrix
    config_dir: configs/data/holdout_10pct     # optional
    probabilistic: true                        # optional, default true
    extra_args: [--no-dilate]                  # optional, added to every run
    models:
      - model: chronos2                        # zero-shot: no checkpoints
        context_length: 512
        input_sets: [glucose, iob, iob_cob]
        python: .venvs/autogluon/bin/python    # optional
      - model: tft                             # trained: one checkpoint per arm
        context_length: 256
        input_sets: [glucose, iob]
        checkpoints: {glucose: path/to/tft_glucose, iob: path/to/tft_iob}
        model_configs: {iob: path/to/hpo_tft_iob.yaml}   # optional, per arm

Runs land in ``<output_root>/<model>/<regime>/<input_set>/<dataset>`` (with a
``_rerunNN`` suffix when an earlier attempt at the arm failed there); pass
them all to ``python -m experiments.nocturnal.covariate_uplift``. Commands run
from the repository root, so relative paths in the spec (``output_root``,
checkpoints, model configs) are relative to it wherever the script is started.

Usage:
    python experiments/nocturnal/scripts/evaluation/covariate_matrix.py SPEC.yaml
    python experiments/nocturnal/scripts/evaluation/covariate_matrix.py SPEC.yaml \\
        --execute
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

# Mirrors experiments.nocturnal.hpo._shared.covariates.INPUT_SET_COLUMNS; kept
# local so planning needs no model dependencies.
INPUT_SET_COLUMNS: Dict[str, List[str]] = {
    "glucose": [],
    "iob": ["iob"],
    "iob_cob": ["iob", "cob"],
}
EVAL_ENTRYPOINT = "experiments/nocturnal/scripts/evaluation/nocturnal_hypo_eval.py"


@dataclass(frozen=True)
class Arm:
    model: str
    regime: str
    input_set: str
    dataset: str
    output_dir: Path
    command: List[str]


def _require(mapping: Dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{where}: missing '{key}'")
    return mapping[key]


def plan_matrix(spec: Dict[str, Any]) -> List[Arm]:
    """Expand a spec into one evaluation command per arm.

    Raises:
        ValueError: On a missing field, an unknown input set, a context length
            above ``episode_context_length``, or a trained model whose arms
            don't each have their own checkpoint.
    """
    episode_context = int(_require(spec, "episode_context_length", "spec"))
    forecast_length = int(spec.get("forecast_length", 96))
    datasets: Sequence[str] = _require(spec, "datasets", "spec")
    output_root = Path(_require(spec, "output_root", "spec"))
    config_dir: Optional[str] = spec.get("config_dir")
    probabilistic = bool(spec.get("probabilistic", True))
    extra_args = [str(arg) for arg in spec.get("extra_args") or []]

    arms: List[Arm] = []
    for index, entry in enumerate(_require(spec, "models", "spec")):
        where = f"models[{index}]"
        model = str(_require(entry, "model", where))
        context = int(_require(entry, "context_length", where))
        if context > episode_context:
            raise ValueError(
                f"{where}: context_length {context} > episode_context_length "
                f"{episode_context}; the anchor set would differ between models"
            )
        input_sets: Sequence[str] = _require(entry, "input_sets", where)
        unknown = set(input_sets) - set(INPUT_SET_COLUMNS)
        if unknown:
            raise ValueError(f"{where}: unknown input sets {sorted(unknown)}")
        checkpoints: Dict[str, str] = entry.get("checkpoints") or {}
        model_configs: Dict[str, str] = entry.get("model_configs") or {}
        if checkpoints and set(checkpoints) != set(input_sets):
            # A shared checkpoint would restore the covariates it was trained
            # with, so every arm needs its own.
            raise ValueError(
                f"{where}: trained models need one checkpoint per input set; "
                f"missing {sorted(set(input_sets) - set(checkpoints))}"
            )
        regime = "trained" if checkpoints else "zero_shot"
        python = str(entry.get("python") or sys.executable)

        for input_set in input_sets:
            for dataset in datasets:
                out = output_root / model / regime / input_set / dataset
                command = [
                    python,
                    EVAL_ENTRYPOINT,
                    "--model",
                    model,
                    "--dataset",
                    dataset,
                    "--context-length",
                    str(context),
                    "--episode-context-length",
                    str(episode_context),
                    "--forecast-length",
                    str(forecast_length),
                    "--covariate-cols",
                    *INPUT_SET_COLUMNS[input_set],
                    "--strict-covariates",
                    "--output-dir",
                    str(out),
                ]
                if probabilistic:
                    command.append("--probabilistic")
                if config_dir:
                    command += ["--config-dir", str(config_dir)]
                if input_set in checkpoints:
                    command += ["--checkpoint", str(checkpoints[input_set])]
                if input_set in model_configs:
                    command += ["--model-config", str(model_configs[input_set])]
                command += extra_args
                arms.append(Arm(model, regime, input_set, dataset, out, command))
    return arms


#: Directory the evaluation commands run in; relative spec paths resolve here.
REPO_ROOT = Path(__file__).resolve().parents[4]


def completed_run_dir(arm: Arm, repo_root: Path = REPO_ROOT) -> Optional[Path]:
    """Directory holding *arm*'s results, or None if it has not finished.

    The evaluator never writes into a directory an earlier attempt used, so a
    retry after a failed run lands in ``<output_dir>_rerunNN``.
    """
    out = repo_root / arm.output_dir
    for run_dir in (out, *sorted(out.parent.glob(f"{out.name}_rerun*"))):
        if (run_dir / "results_summary.json").is_file():
            return run_dir
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument(
        "--execute", action="store_true", help="Run the commands (default: print)."
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="With --execute, skip arms that already have a results_summary.json, "
        "including one from a retry (<output_dir>_rerunNN).",
    )
    args = parser.parse_args(argv)

    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8")) or {}
    arms = plan_matrix(spec)
    repo_root = REPO_ROOT
    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}",
    }
    failures = 0
    for arm in arms:
        line = shlex.join(arm.command)
        if not args.execute:
            print(line)
            continue
        done = completed_run_dir(arm, repo_root) if args.skip_existing else None
        if done is not None:
            print(f"skip (exists): {done.relative_to(repo_root)}")
            continue
        print(f"run: {line}", flush=True)
        result = subprocess.run(arm.command, cwd=repo_root, env=env, check=False)
        if result.returncode != 0:
            failures += 1
            print(f"FAILED ({result.returncode}): {arm.output_dir}", flush=True)
    if args.execute:
        print(f"{len(arms) - failures}/{len(arms)} arms succeeded")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
