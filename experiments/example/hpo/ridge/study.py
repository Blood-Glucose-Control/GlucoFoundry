# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""example x Optuna sweep worker (tunes the trained linear model's alpha).

Wires the example Ridge search space + objective to the shared HPO engine
(:mod:`src.workflows.hpo.engine`), demonstrating the toolkit's standard sweep
workflow on base dependencies (no GPU, no dataset download).

Usage:
    python -m experiments.example.hpo.ridge.study create
    python -m experiments.example.hpo.ridge.study run --n-trials 20
    python -m experiments.example.hpo.ridge.study run --n-trials 5 --smoke
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from experiments.example.data import TARGET_COL, make_synthetic_cgm
from experiments.example.hpo.ridge.objective import build_objective as _build_objective
from experiments.example.hpo.ridge.search_space import RidgeSearchSpaceBounds
from experiments.example.splitting import temporal_split
from experiments.example.summarize import _EXPERIMENT_TYPE
from src.experiments.registry import get_experiment_paths
from src.workflows.hpo.engine import StudySpec, run_main

EXPERIMENT = "example"


def _paths():
    # Run artifacts (the Optuna journal) live inside experiments/example/
    # (redirectable via GLUCOFOUNDRY_ARTIFACTS_ROOT).
    return get_experiment_paths(EXPERIMENT)


DEFAULT_CONFIG: Dict[str, Any] = {
    "study_name": "example_ridge",
    "storage": str(_paths().results / "optuna" / "example_ridge_hpo.journal"),
    "storage_backend": "journal",
    "primary_metric": "rmse",
    "direction": "minimize",
    "timeout": None,
    "data": {
        "num_patients": 3,
        "days": 3,
        "seed": 0,
        "context_length": 64,
        "forecast_length": 12,
        "train_frac": 0.7,
        "target_col": TARGET_COL,
    },
    "search_space": {"alpha_min": 1e-3, "alpha_max": 1e3},
    # Tiny settings for a fast end-to-end check (``--smoke``).
    "smoke": {"data": {"num_patients": 2, "days": 2}},
}


def build_bounds(config: Dict[str, Any]) -> RidgeSearchSpaceBounds:
    return RidgeSearchSpaceBounds(**config.get("search_space", {}))


def build_data(config: Dict[str, Any]) -> Dict[str, Any]:
    """Generate synthetic data and prepare the train/test frames."""
    data_cfg = config["data"]
    context_length = int(data_cfg["context_length"])
    forecast_length = int(data_cfg["forecast_length"])

    frame = make_synthetic_cgm(
        num_patients=int(data_cfg["num_patients"]),
        days=int(data_cfg["days"]),
        seed=int(data_cfg["seed"]),
    )
    train_df, test_df = temporal_split(frame, float(data_cfg["train_frac"]))
    # Throwaway training metadata for the per-trial Ridge fit lands in a
    # reserved (``_``-prefixed) results subdir the summarizer skips.
    train_output_dir = _paths().results / _EXPERIMENT_TYPE / "_hpo_train"
    return {
        "train_df": train_df,
        "test_df": test_df,
        "train_output_dir": str(train_output_dir),
        "context_length": context_length,
        "forecast_length": forecast_length,
    }


def build_objective(
    config: Dict[str, Any],
    data: Any,
    bounds: Any,
    gpu_label: str,
    metric_names: Sequence[str],
    is_multi: bool,
) -> Any:
    return _build_objective(config, data, bounds, gpu_label, metric_names, is_multi)


SPEC = StudySpec(
    default_config=DEFAULT_CONFIG,
    build_bounds=build_bounds,
    build_objective=build_objective,
    build_data=build_data,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_main(SPEC, argv, description=__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
