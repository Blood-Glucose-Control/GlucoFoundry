# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Step-to-episode risk aggregation.

A probabilistic forecast yields a per-step risk (e.g. ``P(BG_t < threshold)`` from
:func:`~src.evaluation.metrics.probabilistic.hypo_probabilities`). Collapsing that
horizon of per-step risks into a single episode-level score is a modelling choice:

- ``max`` — the most alarming single step. Sensitive to isolated, noisy spikes.
- ``mean`` — the average risk over the horizon. Smooths spikes, dilutes a short
  but genuine event.
- ``noisy_or`` — ``1 - prod(1 - p_t)``, the probability that *at least one* step is
  an event if steps were independent. A principled "any event" score, but beware:
  over a long horizon it **saturates toward 1** (e.g. 72 steps at p=0.1 gives
  ~0.9995) and real steps are correlated, so it over-counts and can discriminate
  poorly on long horizons — part of what the sensitivity analysis is meant to show.
- ``topk_mean`` — the mean of the ``k`` highest-risk steps. A middle ground: robust
  to a single spike but still focused on the riskiest part of the horizon.

The aggregator is generic (any per-step risk array); choosing *which* aggregation a
recipe uses is recipe policy.
"""

from __future__ import annotations

from typing import List

import numpy as np

from .probabilistic import hypo_probabilities

#: Supported step-to-episode aggregation methods.
AGGREGATIONS = ("max", "mean", "noisy_or", "topk_mean")


def aggregate_step_risk(
    per_step_risk: np.ndarray,
    method: str = "max",
    *,
    k: int = 3,
) -> float:
    """Collapse a per-step risk array into a single episode-level risk.

    Args:
        per_step_risk: 1-D array of per-step risks (each in ``[0, 1]`` for a
            probability, though the ``max``/``mean``/``topk_mean`` methods work for
            any real risk; ``noisy_or`` assumes probabilities in ``[0, 1]``).
        method: One of :data:`AGGREGATIONS`.
        k: Number of top steps for ``topk_mean`` (clamped to the horizon length).
            Ignored by the other methods.

    Returns:
        The episode-level risk as a float (``nan`` for an empty horizon).

    Raises:
        ValueError: If ``method`` is unknown or ``k < 1``.
    """
    risk = np.asarray(per_step_risk, dtype=np.float64).ravel()
    if risk.size == 0:
        return float("nan")
    if method == "max":
        return float(np.max(risk))
    if method == "mean":
        return float(np.mean(risk))
    if method == "noisy_or":
        # 1 - prod(1 - p): P(at least one event) under a step-independence
        # assumption. Clip to [0, 1] so stray out-of-range inputs stay valid.
        clipped = np.clip(risk, 0.0, 1.0)
        return float(1.0 - np.prod(1.0 - clipped))
    if method == "topk_mean":
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        kk = min(k, risk.size)
        topk = np.sort(risk)[-kk:]
        return float(np.mean(topk))
    raise ValueError(
        f"unknown aggregation method {method!r}; expected one of {AGGREGATIONS}"
    )


def episode_risk(
    quantile_forecasts: np.ndarray,
    quantile_levels: List[float],
    *,
    method: str = "max",
    threshold: float = 3.9,
    k: int = 3,
) -> float:
    """Episode-level hypo risk: aggregate per-step ``P(BG < threshold)``.

    Convenience wrapper that computes the per-step hypo probabilities for one
    episode's quantile forecast and aggregates them with
    :func:`aggregate_step_risk`.

    Args:
        quantile_forecasts: Shape ``(n_quantiles, forecast_length)``.
        quantile_levels: Quantile levels in strictly ascending order.
        method: Aggregation method (see :data:`AGGREGATIONS`).
        threshold: BG threshold for the event (mmol/L). Defaults to 3.9.
        k: Top-k for ``topk_mean``.
    """
    p_step = hypo_probabilities(quantile_forecasts, quantile_levels, threshold)
    return aggregate_step_risk(p_step, method, k=k)
