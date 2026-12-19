# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Fixed covariate input sets for nocturnal sweeps.

The input set (which covariates a model sees) is a study setting, not a tuned
hyperparameter: tuning it would confound the covariate effect with the
architecture (#179). Run one study per (family, input set), with the input set
in the study name, and compare arms with the same tuning budget.
"""

from __future__ import annotations

from typing import Dict, List

from experiments.nocturnal.covariates import model_supports_past_covariates

# Input set -> concrete columns (all present post-standardization). Names match
# ``experiments.nocturnal.covariates.INPUT_SETS``.
INPUT_SET_COLUMNS: Dict[str, List[str]] = {
    "glucose": [],
    "iob": ["iob"],
    "iob_cob": ["iob", "cob"],
}

DEFAULT_INPUT_SET = "glucose"


def covariates_for_input_set(input_set: str, model_type: str) -> List[str]:
    """Columns for *input_set*, checked against what *model_type* can consume.

    Raises:
        ValueError: For an unknown input set, or covariates requested for a
            model that drops past covariates (the study would silently be
            glucose-only).
    """
    if input_set not in INPUT_SET_COLUMNS:
        raise ValueError(
            f"Unknown input_set {input_set!r}; choose one of {sorted(INPUT_SET_COLUMNS)}"
        )
    columns = list(INPUT_SET_COLUMNS[input_set])
    if columns and not model_supports_past_covariates(model_type):
        raise ValueError(
            f"{model_type} does not consume past covariates, so input_set="
            f"{input_set!r} would silently be glucose-only. Use input_set='glucose'."
        )
    return columns
