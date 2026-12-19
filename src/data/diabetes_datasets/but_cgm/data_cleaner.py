# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the BUT CGM dataset (PhysioNet v1.0.0).

Raw files used:
- ``RRRRRR/RRRRRR_CGM.csv``: one recording, ``;``-separated, with columns
  ``Timestamp`` and ``Glycemia``. The unit is not stated; the values (2.2-17.0)
  are mmol/L.
- ``subject-info.csv``: ``;``-separated, one row per recording.

A record ID is a 3-digit participant number followed by a 3-digit session
number. Participants 154 and 155 were recorded several times.
"""

from pathlib import Path

import pandas as pd

from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id

DATASET_NAME = "but_cgm"
INTERVAL_MINS = 5
SUBJECT_INFO_FILENAME = "subject-info.csv"
CGM_GLOB = "*/*_CGM.csv"


def patient_id_from_record(record_id: str) -> str:
    """Patient ID of a record's participant (``154002`` -> ``but_154``)."""
    return format_patient_id(DATASET_NAME, record_id[:3])


def load_raw_cgm(raw_path: Path) -> dict[str, pd.DataFrame]:
    """Read every recording, with all sessions of a participant in one frame."""
    sessions: dict[str, list[pd.DataFrame]] = {}
    for path in sorted(raw_path.glob(CGM_GLOB)):  # sorted, so in session order
        patient_id = patient_id_from_record(path.parent.name)
        frame = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        sessions.setdefault(patient_id, []).append(frame)
    if not sessions:
        raise FileNotFoundError(f"No {CGM_GLOB} files in {raw_path}")
    return {pid: pd.concat(frames) for pid, frames in sessions.items()}


def load_demographics(path: Path) -> dict[str, dict[str, object]]:
    """Read canonical demographic fields per patient ID.

    Everyone is ``no_diagnosis``: the source recruited healthy volunteers and
    did no glycemic testing. Repeated sessions list the same values.
    """
    info = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype={"ID": str})
    return {
        patient_id_from_record(record): {
            "age_years": float(age),
            "sex": sex,
            "bmi": float(bmi),
            "diabetes_type": "no_diagnosis",
        }
        for record, age, sex, bmi in zip(
            info["ID"], info["age"], info["sex"], info["BMI"]
        )
    }


def clean_participant_data(raw_df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    """Convert one participant's readings to ``patient_id`` and ``bg_mM`` by time."""
    return (
        pd.DataFrame(
            {
                ColumnNames.DATETIME.value: pd.to_datetime(raw_df["Timestamp"]),
                ColumnNames.P_NUM.value: patient_id,
                ColumnNames.BG.value: pd.to_numeric(raw_df["Glycemia"]),
            }
        )
        .set_index(ColumnNames.DATETIME.value)
        .sort_index()
    )


def process_participant(
    raw_df: pd.DataFrame, patient_id: str, demographics: dict[str, object]
) -> pd.DataFrame:
    """Clean one participant, put them on a 5-min grid and add demographics.

    Demographics are added after resampling, so they are never aggregated.
    """
    processed = preprocessing_pipeline(
        patient_id,
        clean_participant_data(raw_df, patient_id),
        use_aggregation=True,
        freq_mins=INTERVAL_MINS,
    )
    return processed.assign(**demographics)
