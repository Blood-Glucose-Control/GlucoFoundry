# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Resolve per-episode demographic snapshots from static + time-varying sources.

Analysis is per-episode, and each episode has an anchor timestamp. This module
turns the data layer's two demographic sources — the static per-patient table
(:attr:`DatasetBase.patient_demographics`) and the time-varying interval table
(:attr:`DatasetBase.patient_attributes`) — into one flat per-episode snapshot:
each time-varying field is sampled *as of* the episode's timestamp, and static
fields are joined by ``patient_id``. The result is schema-flat, so downstream
subgroup analysis stays generic regardless of which fields change mid-study.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def resolve_attribute_at(
    intervals: pd.DataFrame,
    patient_id: str,
    field: str,
    timestamp: Any,
) -> Any:
    """Value of ``field`` for ``patient_id`` in effect at ``timestamp`` (or ``None``).

    Picks the latest interval whose ``valid_from <= timestamp`` and
    (``valid_to`` is ``NaT`` or ``timestamp < valid_to``).
    """
    if intervals.empty:
        return None
    ts = pd.Timestamp(timestamp)
    sub = intervals.loc[
        (intervals["patient_id"] == patient_id) & (intervals["field"] == field)
    ]
    sub = sub.loc[sub["valid_from"] <= ts]
    sub = sub.loc[sub["valid_to"].isna() | (ts < sub["valid_to"])]
    if sub.empty:
        return None
    return sub.sort_values("valid_from").iloc[-1]["value"]


def resolve_episode_demographics(
    static: pd.DataFrame,
    intervals: pd.DataFrame,
    episodes: pd.DataFrame,
    *,
    patient_col: str = "patient_id",
    timestamp_col: str = "anchor",
) -> pd.DataFrame:
    """Per-episode demographic snapshot: static fields + time-varying-as-of-anchor.

    Args:
        static: Static per-patient demographics (``patient_id``-indexed), e.g.
            :attr:`DatasetBase.patient_demographics`.
        intervals: Time-varying interval table (columns ``patient_id``, ``field``,
            ``value``, ``valid_from``, ``valid_to``), e.g.
            :attr:`DatasetBase.patient_attributes`.
        episodes: One row per episode; must have ``patient_col`` and
            ``timestamp_col`` (the episode anchor). Other columns (e.g.
            ``episode_id``) are preserved.
        patient_col: Patient id column in ``episodes``.
        timestamp_col: Episode-anchor timestamp column in ``episodes``.

    Returns:
        ``episodes`` (columns unchanged) with one resolved column per time-varying
        field (value in effect at the anchor, ``None`` outside any interval) plus
        the static demographic columns joined by patient id.
    """
    out = episodes.reset_index(drop=True).copy()
    out["_row"] = range(len(out))
    out["_ts"] = pd.to_datetime(out[timestamp_col])

    if not intervals.empty:
        for field in sorted(intervals["field"].unique().tolist()):
            fsub = (
                intervals.loc[
                    intervals["field"] == field,
                    ["patient_id", "valid_from", "valid_to", "value"],
                ]
                .rename(columns={"patient_id": patient_col})
                .sort_values("valid_from")
                .reset_index(drop=True)
            )
            left = out.loc[:, ["_row", patient_col, "_ts"]].sort_values("_ts")
            merged = pd.merge_asof(
                left,
                fsub,
                left_on="_ts",
                right_on="valid_from",
                by=patient_col,
                direction="backward",
            )
            # Drop matches that fall outside the interval's (exclusive) end.
            expired = merged["valid_to"].notna() & (merged["_ts"] >= merged["valid_to"])
            merged.loc[expired, "value"] = None
            resolved = merged.set_index("_row")["value"].rename(field)
            out = out.join(resolved, on="_row")

    out = out.drop(columns=["_row", "_ts"])
    if not static.empty:
        static_reset = static.reset_index()
        if patient_col not in static_reset.columns and static.index.name:
            static_reset = static_reset.rename(columns={static.index.name: patient_col})
        out = out.merge(static_reset, how="left", on=patient_col)
    return out
