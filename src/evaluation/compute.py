# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Score-versus-compute views for benchmark tables (#175).

Works on any table with one row per model (or run), a score column and a cost
column, such as the nocturnal summarizer's output with ``wql`` and
``forward_flops_per_episode`` or ``n_parameters``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


def pareto_front(
    frame: pd.DataFrame,
    *,
    score: str,
    cost: str,
    higher_is_better: bool = False,
) -> pd.DataFrame:
    """Mark the rows no other row beats on both score and cost.

    A row is dominated when another row costs no more and scores no worse,
    and is strictly better on at least one. Rows with a missing or non-finite
    score or cost are dropped (a model without a cost can't be placed).

    Returns:
        The usable rows sorted by cost, with a boolean ``pareto_optimal``
        column.

    Raises:
        KeyError: If *score* or *cost* is not a column.
    """
    for column in (score, cost):
        if column not in frame.columns:
            raise KeyError(f"column {column!r} not in frame")
    values = frame.assign(
        _score=pd.to_numeric(frame[score], errors="coerce"),
        _cost=pd.to_numeric(frame[cost], errors="coerce"),
    )
    finite = np.isfinite(values["_score"].to_numpy(dtype=float)) & np.isfinite(
        values["_cost"].to_numpy(dtype=float)
    )
    usable = pd.DataFrame(values.loc[finite]).reset_index(drop=True)
    scores = usable["_score"].to_numpy(dtype=float)
    if higher_is_better:
        scores = -scores
    costs = usable["_cost"].to_numpy(dtype=float)
    optimal = np.ones(len(usable), dtype=bool)
    for i in range(len(usable)):
        no_worse = (costs <= costs[i]) & (scores <= scores[i])
        strictly = (costs < costs[i]) | (scores < scores[i])
        if np.any(no_worse & strictly):
            optimal[i] = False
    usable["pareto_optimal"] = optimal
    return (
        usable.sort_values("_cost", kind="stable")
        .drop(columns=["_score", "_cost"])
        .reset_index(drop=True)
    )


def plot_score_vs_compute(
    frame: pd.DataFrame,
    *,
    score: str,
    cost: str,
    label: str = "model",
    higher_is_better: bool = False,
    log_cost: bool = True,
    ax: Optional[Any] = None,
) -> Any:
    """Scatter score against cost, with the Pareto front drawn as a step line.

    With ``log_cost``, the cost axis is logarithmic. If some costs are zero
    (stateless baselines have no parameters), it is symmetric-logarithmic
    instead: linear up to the smallest positive cost, so those rows are drawn
    at zero rather than dropped.

    Returns:
        The matplotlib ``Axes``.
    """
    import matplotlib.pyplot as plt

    table = pareto_front(
        frame, score=score, cost=cost, higher_is_better=higher_is_better
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    dominated = table[~table["pareto_optimal"]]
    front = table[table["pareto_optimal"]]
    ax.scatter(dominated[cost], dominated[score], color="0.6", label="dominated")
    ax.scatter(front[cost], front[score], color="C0", label="Pareto front")
    ax.step(front[cost], front[score], where="post", color="C0", linewidth=1)
    if label in table.columns:
        for _, row in table.iterrows():
            ax.annotate(
                str(row[label]),
                (row[cost], row[score]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    if log_cost:
        costs = table[cost].to_numpy(dtype=float)
        positive = costs[costs > 0]
        if len(positive) == len(costs):
            ax.set_xscale("log")
        else:
            ax.set_xscale(
                "symlog", linthresh=float(positive.min()) if len(positive) else 1.0
            )
    ax.set_xlabel(cost)
    ax.set_ylabel(score)
    ax.legend(frameon=False)
    return ax
