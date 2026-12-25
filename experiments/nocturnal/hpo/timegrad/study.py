# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""timegrad x Optuna sweep worker (nocturnal experiment).

Supplies the TimeGrad search space to the shared HPO engine with the
model-agnostic nocturnal objective. Optimizes WQL on the midnight-anchored
episodes of a validation split carved from training data; RMSE/Brier@3.9/MACE
are logged per trial. TimeGrad reads glucose only, so the input set is
``glucose``.

Usage:
    python -m experiments.nocturnal.hpo.timegrad.study create --config <yaml>
    python -m experiments.nocturnal.hpo.timegrad.study run --n-trials 20
"""

from __future__ import annotations

from typing import Optional, Sequence

from experiments.nocturnal.hpo._shared.study_base import (
    base_default_config,
    make_study,
)
from src.workflows.hpo.engine import run_main

from .search_space import TimeGradSearchSpaceBounds

MODEL_TYPE = "timegrad"

DEFAULT_CONFIG = base_default_config(
    study_name="timegrad",
    # The smallest sweep that still runs end to end. TimeGrad draws each
    # forecast step by step through every diffusion step, so one patient, two
    # diffusion steps and two sample paths keep a smoke trial to about a minute.
    smoke_search_space={
        "context_choices": [288],
        "num_cells_choices": [16],
        "num_layers_min": 1,
        "num_layers_max": 1,
        "residual_layers_choices": [2],
        "residual_channels_choices": [8],
        "diff_steps_choices": [2],
        "num_epochs_choices": [1],
        "num_batches_per_epoch": 2,
        "num_samples": 2,
    },
    smoke_data={"patient_limit": 1},
)

SPEC = make_study(MODEL_TYPE, DEFAULT_CONFIG, TimeGradSearchSpaceBounds, "TimeGrad")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_main(SPEC, argv, description=__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
