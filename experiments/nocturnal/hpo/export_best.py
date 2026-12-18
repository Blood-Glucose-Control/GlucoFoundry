# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Export a nocturnal sweep's selected trial as a model config YAML.

The YAML holds the trial's model kwargs (search-space point plus the study's
fixed covariates), checked against the model's config schema, so the final
holdout evaluation reuses exactly what was selected on the validation split.
Provenance (study, trial, validation score, input set, tuning budget) is written
as a comment header and as a JSON sidecar next to the YAML.

Usage:
    python -m experiments.nocturnal.hpo.export_best --study-name tft_iob \\
        --output experiments/nocturnal/configs/models/tft/hpo_tft_iob.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import optuna
import yaml

from experiments.nocturnal.hpo._shared.study_base import (
    SELECTION_SPLIT,
    SELECTION_SPLIT_ATTR,
    _experiment_storage,
)
from src.workflows.forecasting.modeling import load_model_config_from_yaml
from src.workflows.hpo.budget import summarize_budget
from src.workflows.hpo.engine import _build_storage

# Set on the CLI of the evaluation run, not in the model YAML.
_CLI_KEYS = ("context_length", "forecast_length")


def select_trial(
    study: optuna.Study, trial_number: Optional[int] = None
) -> optuna.trial.FrozenTrial:
    """The requested trial, or the best complete trial of a single-objective study."""
    if trial_number is not None:
        matches = [t for t in study.trials if t.number == trial_number]
        if not matches:
            raise ValueError(f"Study '{study.study_name}' has no trial {trial_number}")
        trial = matches[0]
        if trial.state != optuna.trial.TrialState.COMPLETE:
            raise ValueError(
                f"Trial {trial_number} is {trial.state.name}, not COMPLETE"
            )
        return trial
    if len(study.directions) > 1:
        raise ValueError("Multi-objective study: pick a Pareto trial with --trial")
    try:
        return study.best_trial
    except ValueError as exc:
        raise ValueError(f"Study '{study.study_name}' has no complete trials") from exc


def build_export(
    study: optuna.Study, trial: optuna.trial.FrozenTrial
) -> Dict[str, Any]:
    """Model config and provenance for *trial*.

    Raises:
        ValueError: If the study was not scored on the validation split, or the
            trial predates ``model_kwargs`` logging.
    """
    if study.user_attrs.get(SELECTION_SPLIT_ATTR) != SELECTION_SPLIT:
        raise ValueError(
            f"Study '{study.study_name}' was not scored on a validation split; "
            "its best trial was selected on the final holdout."
        )
    model_kwargs = trial.user_attrs.get("model_kwargs")
    if not isinstance(model_kwargs, dict):
        raise ValueError(
            f"Trial {trial.number} has no 'model_kwargs' user attr to export"
        )
    model_config = {k: v for k, v in model_kwargs.items() if k not in _CLI_KEYS}
    covariates: List[str] = list(trial.user_attrs.get("covariate_cols") or [])
    budget = summarize_budget(study)
    provenance = {
        "study_name": study.study_name,
        "model_type": study.user_attrs.get("model_type"),
        "trial_number": trial.number,
        "metric_names": study.metric_names,
        "validation_values": trial.values,
        "input_set": trial.user_attrs.get("input_set"),
        "covariate_cols": covariates,
        "context_length": model_kwargs.get("context_length"),
        "forecast_length": model_kwargs.get("forecast_length"),
        "fitted": trial.user_attrs.get("fitted"),
        "selection_split": SELECTION_SPLIT,
        "budget": {
            "n_trials_counted": budget["n_trials_counted"],
            "plan": budget["plan"],
            "trial_seconds_total": budget["trial_seconds_total"],
        },
    }
    return {"model_config": model_config, "provenance": provenance}


def evaluation_flags(provenance: Dict[str, Any]) -> List[str]:
    """``run_evaluation`` flags that reproduce the trial's inputs."""
    flags = [
        "--model",
        str(provenance["model_type"]),
        "--context-length",
        str(provenance["context_length"]),
        "--forecast-length",
        str(provenance["forecast_length"]),
    ]
    if provenance["covariate_cols"]:
        flags += ["--covariate-cols", *provenance["covariate_cols"]]
    flags.append("--strict-covariates")
    return flags


def _header(provenance: Dict[str, Any], flags: Sequence[str]) -> str:
    values = ", ".join(
        f"{name}={value:.4f}"
        for name, value in zip(
            provenance["metric_names"] or ["value"], provenance["validation_values"]
        )
    )
    lines = [
        f"Selected by nocturnal HPO study '{provenance['study_name']}', "
        f"trial {provenance['trial_number']}.",
        f"Validation {values}; input_set={provenance['input_set']}; "
        f"{provenance['budget']['n_trials_counted']} trials counted.",
        "Scored on a validation split carved from training data; the final",
        "holdout was not used for selection.",
    ]
    if provenance.get("fitted"):
        lines += [
            "The trial trained/fine-tuned the model and its weights were not kept:",
            "train with this config on the full training split, then evaluate:",
            "  run_evaluation.py " + " ".join(flags) + " --checkpoint <trained model>",
        ]
    else:
        lines += [
            "Evaluate with:",
            "  run_evaluation.py " + " ".join(flags) + " --model-config <this file>",
        ]
    return "".join(f"# {line}\n" for line in lines)


def write_export(
    export: Dict[str, Any], output: Path, *, validate: bool = True
) -> Path:
    """Write the YAML (schema-checked first) and its ``.provenance.json`` sidecar."""
    provenance = export["provenance"]
    flags = evaluation_flags(provenance)
    text = _header(provenance, flags) + yaml.safe_dump(
        export["model_config"], sort_keys=True
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".yaml", dir=output.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if validate:
            load_model_config_from_yaml(str(tmp), model_type=provenance["model_type"])
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    sidecar = output.with_suffix(".provenance.json")
    sidecar.write_text(
        json.dumps({**provenance, "evaluation_flags": flags}, indent=2) + "\n",
        encoding="utf-8",
    )
    return sidecar


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--study-name", required=True)
    parser.add_argument(
        "--storage",
        default=None,
        help="Journal path (default: the shared nocturnal journal).",
    )
    parser.add_argument("--storage-backend", default="journal")
    parser.add_argument("--trial", type=int, default=None, help="Trial number.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip the model config schema check.",
    )
    args = parser.parse_args(argv)

    storage = _build_storage(
        {
            "storage_backend": args.storage_backend,
            "storage": args.storage or _experiment_storage(),
        }
    )
    study = optuna.load_study(study_name=args.study_name, storage=storage)
    export = build_export(study, select_trial(study, args.trial))
    if not export["provenance"].get("model_type"):
        print("Study has no 'model_type' attr; cannot validate or export.")
        return 1
    sidecar = write_export(export, args.output, validate=not args.no_validate)
    print(f"Wrote {args.output} and {sidecar}")
    print("Evaluate with flags: " + " ".join(evaluation_flags(export["provenance"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
