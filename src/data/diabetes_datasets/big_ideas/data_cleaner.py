# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the BIG IDEAs dataset (PhysioNet v1.1.3).

Raw files used, per participant ``NNN``:
- ``NNN/Dexcom_NNN.csv``: Dexcom Clarity export. Glucose readings are the rows
  with ``Event Type == "EGV"``; the others are metadata, alerts and exercise.
- ``NNN/Food_Log_NNN.csv``: one row per logged food item.
and ``Demographics.csv`` with sex and HbA1c. The optional wristband files are
described in ``wristband.py``.

Quirks in the source files:
- Two food logs (007 and 013) name the time column ``time_of_day`` instead of
  ``time``.
- Two times just after midnight are stored as ``1900-01-01 HH:MM:SS``. The
  ``date`` column is right, as ``time_begin`` confirms.
- Participant 003's food log has no header and only 11 columns. Foods that also
  appear in other logs identify them (see ``HEADERLESS_FOOD_COLUMNS``).

Participants 015 and 016 are excluded: in v1.1.3, 015's food log is dated two
weeks before their glucose recording, and it is not known which participant
each of the two food logs belongs to. See the README.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id

DATASET_NAME = "big_ideas"
INTERVAL = "5min"
# 015 and 016 are excluded until the source corrects their food logs (see the README)
EXCLUDED_PARTICIPANTS = frozenset({15, 16})
PARTICIPANTS = tuple(p for p in range(1, 17) if p not in EXCLUDED_PARTICIPANTS)
DEMOGRAPHICS_FILENAME = "Demographics.csv"

TIMESTAMP_COL = "Timestamp (YYYY-MM-DDThh:mm:ss)"
GLUCOSE_COL = "Glucose Value (mg/dL)"

HEADERLESS_FOOD_COLUMNS = [
    "date",
    "time",
    "time_begin",
    "logged_food",
    "amount",
    "unit",
    "searched_food",
    "calorie",
    "total_carb",
    "sugar",
    "protein",
]


def dexcom_path(raw_path: Path, participant: int) -> Path:
    """Path of a participant's Dexcom export under ``raw/``."""
    return raw_path / f"{participant:03d}" / f"Dexcom_{participant:03d}.csv"


def food_log_path(raw_path: Path, participant: int) -> Path:
    """Path of a participant's food log under ``raw/``."""
    return raw_path / f"{participant:03d}" / f"Food_Log_{participant:03d}.csv"


def read_dexcom_csv(path: Path) -> pd.Series:
    """Glucose readings (mg/dL) indexed by time."""
    df = pd.read_csv(path, dtype=str)
    readings = df.loc[df["Event Type"] == "EGV"]
    return pd.Series(
        np.asarray(pd.to_numeric(readings[GLUCOSE_COL]), dtype=float),
        index=pd.DatetimeIndex(pd.to_datetime(readings[TIMESTAMP_COL])),
    )


def read_food_log(path: Path) -> pd.Series:
    """Carbohydrates (g) of each logged item, indexed by time.

    Uses ``date`` and the time of day, because one ``time_begin`` is blank.
    """
    df = pd.read_csv(path, dtype=str)
    if "date" not in df.columns:
        df = pd.read_csv(path, dtype=str, header=None, names=HEADERLESS_FOOD_COLUMNS)
    df = df.rename(columns={"time_of_day": "time"})
    time_of_day = df["time"].str[-len("HH:MM:SS") :]
    return pd.Series(
        np.asarray(pd.to_numeric(df["total_carb"]), dtype=float),
        index=pd.DatetimeIndex(pd.to_datetime(df["date"] + " " + time_of_day)),
    )


def diabetes_type_from_hba1c(hba1c_pct: float) -> str:
    """Diabetes status by the source's HbA1c groups (Bent et al. 2021)."""
    if 5.2 <= hba1c_pct <= 5.6:
        return "normoglycemic"
    if 5.7 <= hba1c_pct <= 6.4:
        return "prediabetes"
    return "unknown"


def load_demographics(path: Path) -> dict[str, dict[str, object]]:
    """Read canonical demographic fields per patient ID."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    return {
        format_patient_id(DATASET_NAME, participant): {
            "sex": {"MALE": "M", "FEMALE": "F"}[gender],
            "hba1c_pct": float(hba1c),
            "diabetes_type": diabetes_type_from_hba1c(float(hba1c)),
        }
        for participant, gender, hba1c in zip(df["ID"], df["Gender"], df["HbA1c"])
    }


def _nearest_mark(series: pd.Series) -> pd.Series:
    """Nearest 5-minute mark of each entry's time."""
    return series.index.to_series().dt.round(INTERVAL)


def clean_participant_data(
    glucose: pd.Series,
    carbs: pd.Series,
    patient_id: str,
    wristband: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Combine one participant's glucose and food log on a regular 5-min grid.

    Readings and food items are assigned to the nearest 5-minute mark. Food
    logged outside the CGM recording is dropped.

    ``wristband`` holds wristband signals already on 5-minute marks (see
    ``wristband.py``). Its columns are added as they are; marks outside the
    CGM recording are dropped.
    """
    glucose = pd.Series(glucose.groupby(_nearest_mark(glucose)).mean())
    grid = pd.date_range(
        glucose.index.min(),
        glucose.index.max(),
        freq=INTERVAL,
        name=ColumnNames.DATETIME.value,
    )
    carbs = pd.Series(carbs.groupby(_nearest_mark(carbs)).sum())
    carbs = carbs.reindex(grid)
    is_meal = carbs.notna()
    cleaned = pd.DataFrame(
        {
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: mg_dl_to_mmol_l(glucose.reindex(grid)),
            ColumnNames.CARBOHYDRATE_G.value: carbs.fillna(0.0),
            ColumnNames.MSG_TYPE.value: np.where(is_meal, "ANNOUNCE_MEAL", ""),
        },
        index=grid,
    )
    if wristband is None:
        return cleaned
    on_grid = wristband.reindex(grid)
    if on_grid.isna().all(axis=None):
        raise ValueError(
            f"The wristband recording of {patient_id} has no value inside the "
            "glucose recording"
        )
    return cleaned.join(on_grid)


def process_participant(
    glucose: pd.Series,
    carbs: pd.Series,
    patient_id: str,
    demographics: dict[str, object],
    wristband: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean one participant, derive features and add demographics.

    Demographics are added after the pipeline, so they are never aggregated.
    """
    processed = preprocessing_pipeline(
        patient_id, clean_participant_data(glucose, carbs, patient_id, wristband)
    )
    return processed.assign(**demographics)
