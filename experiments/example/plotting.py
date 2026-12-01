# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""A small plotting helper so the example produces a visible result artifact."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: safe in CI, no display required.

import matplotlib.pyplot as plt  # noqa: E402  (must follow backend selection)
import numpy as np  # noqa: E402


def plot_forecast_comparison(
    context: np.ndarray,
    actual: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    out_path: str | Path,
    *,
    title: str = "Example forecast: trained model vs. baseline",
) -> Path:
    """Plot one window's context, actual future, and each model's forecast.

    Args:
        context: Past observations leading up to the forecast.
        actual: The true future values over the horizon.
        predictions: Mapping of model name -> predicted horizon array.
        out_path: Destination PNG path (parent dirs are created).
        title: Figure title.

    Returns:
        The path the figure was written to.
    """
    context = np.asarray(context, dtype=float)
    actual = np.asarray(actual, dtype=float)
    context_x = np.arange(len(context))
    future_x = np.arange(len(context), len(context) + len(actual))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(context_x, context, color="0.6", label="context")
    ax.plot(future_x, actual, color="black", marker="o", markersize=3, label="actual")
    for name, prediction in predictions.items():
        ax.plot(
            future_x,
            np.asarray(prediction, dtype=float),
            marker="x",
            markersize=4,
            label=name,
        )
    ax.axvline(len(context) - 0.5, color="0.8", linestyle="--")
    ax.set_xlabel("step (5-min samples)")
    ax.set_ylabel("glucose (mg/dL)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize="small")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
