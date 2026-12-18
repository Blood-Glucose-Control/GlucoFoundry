# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Dependency-light baseline forecasters (numpy + scikit-learn only).

One forecaster class, ``BaselinesForecaster``, implements five point-forecast
variants selected via ``config.model_name``. These are the cheapest performance
floors for the forecasting task: no AutoGluon, no torch model, no GPU, and no
weight downloads.

Variants:
    naive_last     — repeat the last context value across the horizon.
    mean           — repeat the context mean across the horizon.
    drift          — ``last + slope * step`` with ``slope = (last - first) /
                     (len - 1)`` (linear extrapolation of the context trend).
    seasonal_naive — map each forecast step to its value one season
                     (``steps_per_day``) earlier (canonical seasonal naive,
                     ``y_{t+h} = y_{t+h-season}``); falls back to ``naive_last``
                     when the context is shorter than one season.
    linear         — scikit-learn Ridge mapping the context window to the full
                     horizon. This is the only variant that trains; all others
                     support zero-shot inference.

Only ``linear`` carries learnable state (the fitted Ridge), so only it needs a
training pass and a checkpoint on disk; the remaining variants are stateless.
Outputs are always point forecasts of shape ``(forecast_length,)`` — the family
does not support probabilistic / quantile forecasting.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from ...utils.logging_helper import info_print
from ..base import BaseTimeSeriesFoundationModel, TrainingBackend
from ..base.registry import ModelRegistry
from .config import BaselinesConfig

logger = logging.getLogger(__name__)


@ModelRegistry.register("baselines")
class BaselinesForecaster(BaseTimeSeriesFoundationModel):
    """Point-forecast baseline forecaster (numpy + scikit-learn only).

    A single class handling all five variants; ``config.model_name`` selects the
    behavior. ``naive_last``, ``mean``, ``drift``, and ``seasonal_naive`` are
    stateless and zero-shot. ``linear`` fits a scikit-learn Ridge model that maps
    a ``context_length`` window to a ``forecast_length`` horizon and therefore
    requires training before prediction.
    """

    config_class = BaselinesConfig
    config: BaselinesConfig

    _RIDGE_FILENAME = "baselines_ridge.joblib"

    @property
    def training_backend(self) -> TrainingBackend:
        """Return the training strategy this model uses."""
        return TrainingBackend.CUSTOM

    @property
    def supports_zero_shot(self) -> bool:
        """All variants are zero-shot except ``linear``, which trains a Ridge."""
        return self.config.model_name != "linear"

    def parameter_count(self) -> Any:
        """Ridge coefficients and intercepts for ``linear``; 0 otherwise."""
        from src.models.parameters import ParameterCount, no_parameters, unavailable

        if self.config.model_name != "linear":
            return no_parameters(f"baselines:{self.config.model_name}")
        if self._ridge is None:
            return unavailable("linear baseline is not fitted", "baselines:linear")
        n = int(np.size(self._ridge.coef_) + np.size(self._ridge.intercept_))
        return ParameterCount(n, n, "baselines:linear")

    def _initialize_model(self) -> None:
        """Initialize variant state (only ``linear`` holds a fitted Ridge)."""
        self._ridge: Optional[Ridge] = None

    def _prepare_training_data(
        self,
        train_data: Any,
    ) -> Tuple[np.ndarray, np.ndarray, None]:
        """Build sliding ``(context -> horizon)`` windows for the Ridge variant.

        Groups the flat panel by ``patient_col`` (or treats the frame as a single
        series when the column is absent) and slides a window of
        ``context_length + forecast_length`` points with stride 1 over each
        series. Series shorter than one full window are skipped.

        Args:
            train_data: Flat DataFrame with ``target_col`` (and optionally
                ``patient_col``), or an array-like single target series.

        Returns:
            Tuple of ``(X, Y, None)`` where ``X`` has shape
            ``(n_windows, context_length)`` and ``Y`` has shape
            ``(n_windows, forecast_length)``.

        Raises:
            ValueError: If no series is long enough to form a single window.
        """
        context_length = self.config.context_length
        forecast_length = self.config.forecast_length
        window = context_length + forecast_length

        series_list: List[np.ndarray] = []
        if isinstance(train_data, pd.DataFrame):
            target_col = self.config.target_col
            if target_col not in train_data.columns:
                raise ValueError(
                    f"Training data is missing target column '{target_col}'. "
                    f"Available columns: {list(train_data.columns)}"
                )
            patient_col = self.config.patient_col
            if patient_col in train_data.columns:
                for _, group in train_data.groupby(patient_col):
                    ordered = self._ordered(group)
                    series_list.append(ordered[target_col].to_numpy(dtype=float))
            else:
                series_list.append(
                    self._ordered(train_data)[target_col].to_numpy(dtype=float)
                )
        else:
            series_list.append(np.asarray(train_data, dtype=float).ravel())

        x_rows: List[np.ndarray] = []
        y_rows: List[np.ndarray] = []
        for series in series_list:
            n_points = series.shape[0]
            if n_points < window:
                continue
            for start in range(0, n_points - window + 1):
                x_rows.append(series[start : start + context_length])
                y_rows.append(series[start + context_length : start + window])

        if not x_rows:
            raise ValueError(
                "linear baseline needs at least "
                f"context_length + forecast_length ({window}) consecutive "
                "points in a series to build training windows."
            )

        return np.vstack(x_rows), np.vstack(y_rows), None

    def _train_model(
        self,
        train_data: Any,
        output_dir: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Fit the Ridge model for ``linear``; a no-op for stateless variants.

        Args:
            train_data: Flat panel DataFrame from the registry.
            output_dir: Unused; stateless variants write nothing and the Ridge is
                persisted later by :meth:`_save_checkpoint`.
            **kwargs: Ignored.

        Returns:
            Dict with a ``train_metrics`` entry.
        """
        model_name = self.config.model_name
        if model_name != "linear":
            info_print(
                f"BaselinesForecaster ({model_name}): stateless variant, "
                "no training required."
            )
            return {"train_metrics": {"status": "completed", "model_name": model_name}}

        features, targets, _ = self._prepare_training_data(train_data)
        info_print(
            f"Starting BaselinesForecaster (linear) training: "
            f"context={self.config.context_length}, "
            f"forecast={self.config.forecast_length}, "
            f"windows={features.shape[0]}, alpha={self.config.ridge_alpha}"
        )
        ridge = Ridge(alpha=self.config.ridge_alpha)
        ridge.fit(features, targets)
        self._ridge = ridge

        residuals = ridge.predict(features) - targets
        train_rmse = float(np.sqrt(np.mean(np.square(residuals))))
        return {
            "train_metrics": {
                "status": "completed",
                "model_name": model_name,
                "n_windows": int(features.shape[0]),
                "train_rmse": train_rmse,
            }
        }

    def _predict(
        self,
        data: pd.DataFrame,
        quantile_levels: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Produce a point forecast of shape ``(forecast_length,)``.

        Args:
            data: Single-episode DataFrame containing ``config.target_col``.
            quantile_levels: Unused; the family is point-forecast only and the
                base class guards against this being set.
            **kwargs: Ignored.

        Returns:
            1-D float array of length ``forecast_length``.
        """
        context = self._extract_context(data)
        model_name = self.config.model_name
        horizon = self.config.forecast_length

        if model_name == "naive_last":
            return np.full(horizon, context[-1], dtype=float)
        if model_name == "mean":
            return np.full(horizon, float(np.mean(context)), dtype=float)
        if model_name == "drift":
            return self._forecast_drift(context, horizon)
        if model_name == "seasonal_naive":
            return self._forecast_seasonal_naive(context, horizon)
        return self._forecast_linear(context)

    def _save_checkpoint(self, output_dir: str) -> None:
        """Persist the fitted Ridge (``linear`` only); no-op otherwise."""
        if self._ridge is None:
            return
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self._ridge, os.path.join(output_dir, self._RIDGE_FILENAME))
        self.logger.info("Saved Ridge checkpoint to %s", output_dir)

    def _load_checkpoint(self, model_dir: str) -> None:
        """Restore the fitted Ridge when present (``linear`` only)."""
        ridge_path = os.path.join(model_dir, self._RIDGE_FILENAME)
        if os.path.exists(ridge_path):
            self._ridge = joblib.load(ridge_path)
            self.is_fitted = True
            self.logger.info("Loaded Ridge checkpoint from %s", model_dir)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ordered(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return rows in chronological order when ``time_col`` is present.

        Keeps windowing/forecasting correct even if the input panel is not
        already time-sorted; a no-op when the frame has no ``time_col``.
        """
        time_col = self.config.time_col
        if time_col in frame.columns:
            return frame.sort_values(time_col)
        return frame

    def _extract_context(self, data: pd.DataFrame) -> np.ndarray:
        """Return the non-empty target context series from ``data``."""
        target_col = self.config.target_col
        if target_col not in data.columns:
            raise ValueError(
                f"Input data is missing target column '{target_col}'. "
                f"Available columns: {list(data.columns)}"
            )
        context = self._ordered(data)[target_col].to_numpy(dtype=float)
        if context.size == 0:
            raise ValueError("Context window is empty; cannot forecast.")
        return context

    def _forecast_drift(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Linear extrapolation: ``last + slope * step``."""
        n_points = context.shape[0]
        last = context[-1]
        slope = 0.0 if n_points < 2 else (context[-1] - context[0]) / (n_points - 1)
        steps = np.arange(1, horizon + 1, dtype=float)
        return last + slope * steps

    def _forecast_seasonal_naive(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Map each forecast step to its value one season earlier.

        Canonical seasonal naive (``y_{t+h} = y_{t+h-season}``): repeats the last
        full season's values, wrapping if the horizon exceeds one season. Falls
        back to ``naive_last`` when the context spans less than one season.
        """
        season = self.config.steps_per_day
        if context.shape[0] < season:
            return np.full(horizon, context[-1], dtype=float)
        last_season = context[-season:]
        return last_season[np.arange(horizon) % season].astype(float)

    def _forecast_linear(self, context: np.ndarray) -> np.ndarray:
        """Map the context window to the full horizon with the fitted Ridge."""
        if self._ridge is None:
            raise RuntimeError(
                "linear baseline requires training; call fit() or load() first."
            )
        features = self._build_feature_vector(context)
        prediction = self._ridge.predict(features.reshape(1, -1))
        return np.asarray(prediction, dtype=float).ravel()

    def _build_feature_vector(self, context: np.ndarray) -> np.ndarray:
        """Coerce a context series to exactly ``context_length`` features.

        Longer contexts are truncated to the most recent window; shorter
        contexts are left-padded with their first observed value.
        """
        context_length = self.config.context_length
        n_points = context.shape[0]
        if n_points == context_length:
            return context
        if n_points > context_length:
            return context[-context_length:]
        pad = np.full(context_length - n_points, context[0], dtype=float)
        return np.concatenate([pad, context])
