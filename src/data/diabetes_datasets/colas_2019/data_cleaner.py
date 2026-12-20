# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the Colás 2019 dataset (PLOS ONE).

Raw files, from the paper's Supporting Information S1:
- ``S1/case  N.csv`` (two spaces): one participant's recording with ``hora``
  (time of day, no date) and ``glucemia`` (mg/dL, sometimes blank)
- ``S1/clinical_data.txt``: one row per participant, in case-number order

The source gives no dates. Recordings start on ``ANCHOR_DATE``, and the day
advances whenever the time of day goes backwards.
"""

import re
from pathlib import Path

import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id

DATASET_NAME = "colas_2019"
INTERVAL_MINS = 5
RAW_SUBDIR = "S1"
CLINICAL_FILENAME = "clinical_data.txt"

#: Made-up first day of every recording. Time of day is real; the date is not.
ANCHOR_DATE = pd.Timestamp("2000-01-01")


def load_raw_cgm(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read every case file into one raw DataFrame per patient ID."""
    raw: dict[str, pd.DataFrame] = {}
    for path in data_dir.glob("case*.csv"):
        match = re.fullmatch(r"case\s+(\d+)", path.stem)
        if match:
            raw[format_patient_id(DATASET_NAME, match.group(1))] = pd.read_csv(path)
    if not raw:
        raise FileNotFoundError(f"No 'case  N.csv' files in {data_dir}")
    return raw


def load_clinical_data(path: Path) -> dict[str, dict[str, object]]:
    """Read demographics and the follow-up outcome per patient ID.

    Everyone is ``no_diagnosis``: having no diabetes diagnosis was an inclusion
    criterion, and the source did not classify participants at baseline.
    Rows are matched to cases by position, as the source's readme says. The row
    labels can't be used: they skip 79, so later ones are one too high.
    ``T2DM`` records a diagnosis made during follow-up, so it is kept apart.
    """
    clinical = pd.read_csv(path, sep=r"\s+")
    return {
        format_patient_id(DATASET_NAME, case): {
            "age_years": float(age),
            "sex": {0: "M", 1: "F"}[gender],
            "bmi": float(bmi),
            "hba1c_pct": float(hba1c),
            "diabetes_type": "no_diagnosis",
            "follow_up_days": float(follow_up),
            "t2d_at_follow_up": bool(t2d),
        }
        for case, gender, age, bmi, hba1c, follow_up, t2d in zip(
            range(1, len(clinical) + 1),
            clinical["gender"],
            clinical["age"],
            clinical["BMI"],
            clinical["HbA1c"],
            clinical["follow.up"],
            clinical["T2DM"],
        )
    }


def clean_participant_data(raw_df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    """Convert one participant's readings to ``patient_id`` and ``bg_mM`` by time."""
    time_of_day = pd.Series(
        pd.to_timedelta(raw_df["hora"].tolist()), index=raw_df.index
    )
    day = (time_of_day.diff() < pd.Timedelta(0)).cumsum()
    return pd.DataFrame(
        {
            ColumnNames.DATETIME.value: ANCHOR_DATE
            + pd.to_timedelta(day, unit="D")
            + time_of_day,
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: mg_dl_to_mmol_l(pd.to_numeric(raw_df["glucemia"])),
        }
    ).set_index(ColumnNames.DATETIME.value)


def process_participant(
    raw_df: pd.DataFrame, patient_id: str, clinical: dict[str, object]
) -> pd.DataFrame:
    """Clean one participant, put them on a 5-min grid and add clinical data.

    Clinical data is added after resampling, so it is never aggregated.
    """
    processed = preprocessing_pipeline(
        patient_id,
        clean_participant_data(raw_df, patient_id),
        use_aggregation=True,
        freq_mins=INTERVAL_MINS,
    )
    return processed.assign(**clinical)
