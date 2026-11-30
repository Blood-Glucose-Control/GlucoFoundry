# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Deterministic synthetic CGM data for the ``example`` smoke experiment.

Generated entirely in-process with NumPy so a fresh clone can run the example
end-to-end on the base dependencies, with no dataset download and no
model-family virtual environment. The series is a diurnal sine curve around a
euglycemic mean with bounded Gaussian noise, clipped to a physiologic range.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Sampling cadence of the synthetic series, in minutes.
SAMPLING_INTERVAL_MINUTES = 5

#: Canonical value column used across the toolkit.
TARGET_COL = "target"


def make_synthetic_cgm(
    *,
    num_patients: int = 3,
    days: int = 1,
    seed: int = 0,
    sampling_interval_minutes: int = SAMPLING_INTERVAL_MINUTES,
) -> pd.DataFrame:
    """Return a tidy multi-patient synthetic CGM frame.

    Args:
        num_patients: Number of distinct synthetic subjects.
        days: Length of each subject's series, in days.
        seed: Seed for the NumPy generator (deterministic output).
        sampling_interval_minutes: Spacing between samples.

    Returns:
        A DataFrame with columns ``[patient_id, datetime, target]`` sorted by
        ``patient_id`` then ``datetime``.
    """
    if num_patients < 1 or days < 1:
        raise ValueError("num_patients and days must both be >= 1")

    rng = np.random.default_rng(seed)
    steps_per_day = (24 * 60) // sampling_interval_minutes
    n = days * steps_per_day

    frames: list[pd.DataFrame] = []
    for patient in range(num_patients):
        timestamps = pd.date_range(
            "2025-01-01", periods=n, freq=f"{sampling_interval_minutes}min"
        )
        diurnal = 120.0 + 30.0 * np.sin(
            np.linspace(0.0, 2.0 * np.pi * days, n) + patient
        )
        noise = rng.normal(0.0, 8.0, n)
        target = np.clip(diurnal + noise, 40.0, 400.0)
        frames.append(
            pd.DataFrame(
                {
                    "patient_id": f"p{patient:02d}",
                    "datetime": timestamps,
                    TARGET_COL: target,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)
