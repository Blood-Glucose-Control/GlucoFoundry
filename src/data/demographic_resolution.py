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


def _comparable_timestamps(values: Any) -> pd.Series:
    """Parse to datetimes on a common basis: tz-aware -> UTC, nanosecond unit.

    ISO strings from a named timezone parse as fixed offsets (mixed across a DST
    change), so aware values are converted to UTC to make anchors and interval
    bounds directly comparable for ``merge_asof``.
    """
    try:
        parsed = pd.to_datetime(values)
    except ValueError:  # mixed UTC offsets raise in pandas 3
        parsed = pd.to_datetime(values, utc=True)
    else:
        # pandas 2 returns object dtype for mixed offsets rather than raising.
        if parsed.dtype == object:
            parsed = pd.to_datetime(values, utc=True)
    ts = pd.Series(parsed, index=values.index)
    if _is_tz_aware(ts):
        return ts.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    return ts.astype("datetime64[ns]")


def _is_tz_aware(ts: pd.Series) -> bool:
    return isinstance(ts.dtype, pd.DatetimeTZDtype)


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

    Raises:
        ValueError: If ``episodes`` already has a column named like a demographic
            field (it would otherwise be overwritten or suffixed), or if anchors
            and interval bounds mix timezone-aware and timezone-naive values.
    """
    fields = sorted(intervals["field"].unique().tolist()) if not intervals.empty else []
    static_fields = [] if static.empty else [str(c) for c in static.columns]
    overlap = sorted(
        (set(fields) | set(static_fields)) & (set(episodes.columns) - {patient_col})
    )
    if overlap:
        raise ValueError(
            f"episodes already has demographic column(s) {overlap}; "
            "rename or drop them before resolving"
        )

    out = episodes.reset_index(drop=True).copy()
    anchor_ts = _comparable_timestamps(out[timestamp_col])
    # Working keys live in their own frame so caller columns are never touched.
    keys = pd.DataFrame(
        {
            "row": range(len(out)),
            "patient_id": out[patient_col],
            "ts": anchor_ts,
        }
    ).sort_values("ts")

    if fields:
        valid_from = _comparable_timestamps(intervals["valid_from"])
        valid_to = _comparable_timestamps(intervals["valid_to"])
        if bool(valid_to.isna().to_numpy().all()):
            valid_to = pd.Series(pd.NaT, index=valid_to.index, dtype=valid_from.dtype)
        if _is_tz_aware(anchor_ts) != _is_tz_aware(valid_from):
            raise ValueError(
                "episode anchors and demographic intervals mix timezone-aware and "
                "timezone-naive timestamps"
            )
        bounds = pd.DataFrame(
            {
                "patient_id": intervals["patient_id"],
                "field": intervals["field"],
                "value": intervals["value"],
                "valid_from": valid_from,
                "valid_to": valid_to,
            }
        )
        for field in fields:
            fsub = (
                bounds.loc[
                    bounds["field"] == field,
                    ["patient_id", "valid_from", "valid_to", "value"],
                ]
                .sort_values("valid_from")
                .reset_index(drop=True)
            )
            merged = pd.merge_asof(
                keys,
                fsub,
                left_on="ts",
                right_on="valid_from",
                by="patient_id",
                direction="backward",
            )
            # Drop matches that fall outside the interval's (exclusive) end.
            expired = merged["valid_to"].notna() & (merged["ts"] >= merged["valid_to"])
            merged.loc[expired, "value"] = None
            out[field] = merged.set_index("row")["value"].reindex(out.index)

    if not static.empty:
        static_reset = static.reset_index()
        if patient_col not in static_reset.columns and static.index.name:
            static_reset = static_reset.rename(columns={static.index.name: patient_col})
        out = out.merge(static_reset, how="left", on=patient_col)
    return out
