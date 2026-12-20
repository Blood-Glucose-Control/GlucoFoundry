# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the Hall 2018 dataset ("Glucotypes", PLOS Biology).

Raw files, from the paper's Supporting Information:
- S1 Data: gzipped TSV of CGM readings for all participants, with columns
  ``DisplayTime``, ``GlucoseValue`` (mg/dL or ``Low``), ``subjectId`` and
  ``InternalTime``
- S5 Data: SQLite database whose ``clinical`` table has one row per participant

Notes:
- ``DisplayTime`` is the local clock time. ``InternalTime`` is the receiver's
  own clock, which is wrong for some participants, so it is not used.
- A few participants wore the CGM more than once, up to 14 months apart. They
  keep one series, with missing glucose between the recordings.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id

DATASET_NAME = "hall_2018"
INTERVAL_MINS = 5

CGM_FILENAME = "pbio.2005143.s010.tsv.gz"
CLINICAL_FILENAME = "pbio.2005143.s014.db"

# Reported by the receiver when glucose is below its 40 mg/dL range
LOW_READING = "Low"

# clinical column -> canonical demographic field
CLINICAL_COLUMNS: dict[str, str] = {
    "Age": "age_years",
    "BMI": "bmi",
    "A1C": "hba1c_pct",
    "diagnosis": "diabetes_type",
}


def patient_id_from_subject(subject_id: str) -> str:
    """Patient ID from all digits of a subject ID (``2133-001`` -> ``hal_2133001``).

    The last group of digits is not enough: ``1636-69-001`` and ``2133-001`` are
    different people.
    """
    return format_patient_id(DATASET_NAME, subject_id.replace("-", ""))


def load_raw_cgm(path: Path) -> dict[str, pd.DataFrame]:
    """Read the CGM file into one raw DataFrame per patient ID."""
    df = pd.read_csv(path, sep="\t", dtype=str)
    return {
        patient_id_from_subject(str(subject)): rows.reset_index(drop=True)
        for subject, rows in df.groupby("subjectId")
    }


def load_demographics(path: Path) -> dict[str, dict[str, object]]:
    """Read canonical demographic fields per patient ID from the clinical table.

    ``diabetes_type`` keeps the source's labels; the loader's
    ``DEMOGRAPHIC_VALUE_MAP`` translates them.
    """
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
        clinical = pd.read_sql_query("SELECT * FROM clinical", connection)
    fields = clinical.loc[:, list(CLINICAL_COLUMNS)].rename(columns=CLINICAL_COLUMNS)
    patient_ids = clinical["userID"].map(patient_id_from_subject)
    return dict(zip(patient_ids, fields.to_dict("records")))


def clean_participant_data(raw_df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    """Convert one participant's readings to ``patient_id`` and ``bg_mM`` by time."""
    glucose = raw_df["GlucoseValue"].where(raw_df["GlucoseValue"] != LOW_READING)
    return (
        pd.DataFrame(
            {
                ColumnNames.DATETIME.value: pd.to_datetime(raw_df["DisplayTime"]),
                ColumnNames.P_NUM.value: patient_id,
                # Raises on any text other than the documented "Low"
                ColumnNames.BG.value: mg_dl_to_mmol_l(pd.to_numeric(glucose)),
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
