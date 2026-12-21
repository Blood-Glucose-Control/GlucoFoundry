# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Check which BIG IDEAs glucose recording each food log belongs to.

A food log that belongs to a glucose recording shows glucose rising after
carbohydrate-rich meals. For every meal with at least 20 g of carbohydrate,
this script takes the mean glucose 30-60 minutes after the meal minus the mean
over the 15 minutes before it, and averages over meals.

It prints, step by step:
1. each participant's glucose and food-log dates;
2. the rise for participants 001-014 with their own logs, and how it collapses
   when a log is moved by whole days (so the test can tell a wrong placement);
3. the rise for the 015 and 016 logs on each glucose recording, at each whole-day
   shift, which shows where they fit;
4. how sharply 015's log fits 016's glucose, moving it by hours.

Usage:
    python scripts/data_processing/big_ideas_food_log_check.py [raw_dir]

raw_dir defaults to cache/data/big_ideas/raw (PhysioNet v1.1.3, as the loader
downloads it).
"""

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.diabetes_datasets.big_ideas.data_cleaner import (
    dexcom_path,
    food_log_path,
    read_dexcom_csv,
    read_food_log,
)

MIN_CARBS_G = 20.0
DAY = timedelta(days=1)
HOUR = timedelta(hours=1)


def glucose(raw: Path, participant: int) -> pd.Series:
    """Glucose (mg/dL) on a regular 5-minute grid."""
    readings = read_dexcom_csv(dexcom_path(raw, participant))
    g = pd.Series(readings.groupby(readings.index.to_series().dt.round("5min")).mean())
    return g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="5min"))


def meals(raw: Path, participant: int) -> pd.Series:
    """Carbohydrate (g) per meal: items within 30 minutes of a meal's first item."""
    items = read_food_log(food_log_path(raw, participant)).fillna(0).sort_index()
    starts: list[pd.Timestamp] = []
    totals: list[float] = []
    for t, carbs in zip(pd.DatetimeIndex(items.index), items.to_numpy(dtype=float)):
        if starts and t - starts[-1] <= timedelta(minutes=30):
            totals[-1] += carbs
        else:
            starts.append(t)
            totals.append(carbs)
    return pd.Series(totals, index=pd.DatetimeIndex(starts))


def rise(g: pd.Series, meal: pd.Series, shift: timedelta) -> tuple[float, int]:
    """Mean glucose rise (mg/dL) after meals >= 20 g, with the log moved by shift."""
    changes: list[float] = []
    big = pd.DatetimeIndex(meal.index)[meal.to_numpy() >= MIN_CARBS_G]
    for t in big + shift:
        before = g[t - timedelta(minutes=15) : t].mean()
        after = g[t + timedelta(minutes=30) : t + timedelta(minutes=60)].mean()
        if pd.notna(before) and pd.notna(after):
            changes.append(after - before)
    return (float(np.mean(changes)) if changes else float("nan")), len(changes)


def main(raw: Path) -> None:
    G = {i: glucose(raw, i) for i in range(1, 17)}
    M = {i: meals(raw, i) for i in range(1, 17)}

    print("Step 1. Dates of each participant's glucose and food log (v1.1.3)")
    for i in range(1, 17):
        g, m = pd.DatetimeIndex(G[i].index), pd.DatetimeIndex(M[i].index)
        inside = ((m >= g[0]) & (m <= g[-1])).mean()
        print(
            f"  {i:03d}  glucose {g[0]:%m-%d} to {g[-1]:%m-%d}   "
            f"food log {m[0]:%m-%d} to {m[-1]:%m-%d}   "
            f"meals inside the glucose recording: {inside:4.0%}"
        )

    print("\nStep 2. The test on participants 001-014, own log, moved by whole days")
    print("  Rise in mg/dL (meals scored). A correct log peaks at 0 days.")
    print("        -3d    -2d    -1d     0d    +1d    +2d    +3d")
    peaks_at_zero = 0
    for i in range(1, 15):
        r = [rise(G[i], M[i], d * DAY)[0] for d in range(-3, 4)]
        peaks_at_zero += all(r[3] > x for j, x in enumerate(r) if j != 3)
        print(f"  {i:03d} " + " ".join(f"{x:+6.1f}" for x in r))
    print(
        f"  Own log as published beats every shift of 1-3 days: {peaks_at_zero} of 14"
    )

    print(
        "\nStep 3. The 015 and 016 logs on each glucose recording, by whole-day shift"
    )
    for log in (15, 16):
        for rec in (15, 16):
            rows = []
            for d in range(-20, 21):
                r, n = rise(G[rec], M[log], d * DAY)
                if n >= 5:
                    rows.append((d, r, n))
            best = max(rows, key=lambda x: x[1]) if rows else None
            listing = ", ".join(f"{d:+d}d: {r:+.1f} ({n})" for d, r, n in rows)
            print(f"  Food_Log_{log:03d} on Dexcom_{rec:03d}: {listing}")
            if best:
                print(
                    f"    highest: {best[0]:+d} days, {best[1]:+.1f} mg/dL over {best[2]} meals"
                )

    print("\nStep 4. Food_Log_015 on Dexcom_016 at +11 days, moved by hours")
    hours = range(-6, 7, 2)
    r = [rise(G[16], M[15], 11 * DAY + h * HOUR)[0] for h in hours]
    print("  " + ", ".join(f"{h:+d}h: {x:+.1f}" for h, x in zip(hours, r)))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("cache/data/big_ideas/raw"))
