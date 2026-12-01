# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Zero-dependency forecasting baselines for the ``example`` experiment.

These run on the base install (NumPy only) so the reproducibility smoke needs no
model-family virtual environment. They are performance floors, not serious
models.
"""

from __future__ import annotations

import numpy as np

#: Model identifier recorded in run artifacts for the carry-forward baseline.
CARRY_FORWARD_NAME = "carry_forward"


def carry_forward(context: np.ndarray, horizon: int) -> np.ndarray:
    """Predict the last observed value for every step of the horizon.

    Args:
        context: 1-D array of past observations (must be non-empty).
        horizon: Number of future steps to predict.

    Returns:
        A length-``horizon`` array repeating ``context[-1]``.
    """
    context = np.asarray(context, dtype=float)
    if context.size == 0:
        raise ValueError("context must be non-empty")
    return np.full(horizon, float(context[-1]))
