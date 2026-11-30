# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""A simple *trained* forecaster for the ``example`` experiment.

Unlike the carry-forward baseline, this model actually fits parameters: a
regularized linear regression (scikit-learn ``Ridge``, a base dependency) that
maps a context window to the full forecast horizon. It keeps the smoke
dependency-light and fast while demonstrating a real train -> predict ->
evaluate loop and producing comparable experimental results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

#: Model identifier recorded in run artifacts for the trained linear model.
LINEAR_NAME = "ridge_linear"


class LinearForecaster:
    """Ridge regression mapping a context window to the forecast horizon.

    The horizon is fixed at construction time; :meth:`fit` learns one linear
    model with ``forecast_length`` outputs from the stacked training windows.
    """

    def __init__(
        self, *, context_length: int, forecast_length: int, alpha: float = 1.0
    ) -> None:
        self.context_length = context_length
        self.forecast_length = forecast_length
        self._model = Ridge(alpha=alpha)
        self._fitted = False

    def fit(self, units: list[dict[str, Any]]) -> "LinearForecaster":
        """Fit on ``(context, target)`` units produced by ``build_episodes``."""
        if not units:
            raise ValueError("LinearForecaster.fit requires at least one unit")
        features = np.asarray([unit["context"] for unit in units], dtype=float)
        targets = np.asarray([unit["target"] for unit in units], dtype=float)
        self._model.fit(features, targets)
        self._fitted = True
        return self

    def __call__(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Predict ``horizon`` steps from ``context`` (must be fitted first)."""
        if not self._fitted:
            raise RuntimeError("LinearForecaster must be fit before prediction")
        context = np.asarray(context, dtype=float).reshape(1, -1)
        prediction = np.asarray(self._model.predict(context)[0], dtype=float)
        return prediction[:horizon]
