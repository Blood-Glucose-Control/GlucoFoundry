# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the Shah 2019 dataset (CGMND, Jaeb Center).

Raw files used, from the Jaeb public dataset "Glucose Sensor Profiles in Healthy
Non-Diabetic Subjects":
- ``NonDiabDeviceCGM.csv``: one row per sensor reading or calibration, with the
  day counted from enrolment, the time of day and the value in mg/dL
- ``NonDiabPtRoster.csv``: age at enrolment
- ``NonDiabScreening.csv``: sex, race, ethnicity, weight and height
- ``NonDiabSampleResults.csv``: central-laboratory HbA1c

The source gives no dates, only days from enrolment. Day 0 is ``ANCHOR_DATE``.

``EXCLUDED_PARTICIPANTS`` are left out; the README gives the reasons.
"""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id

DATASET_NAME = "shah_2019"
INTERVAL_MINS = 5
CGM_DEVICE = "Dexcom G6"

CGM_FILENAME = "NonDiabDeviceCGM.csv"
ROSTER_FILENAME = "NonDiabPtRoster.csv"
SCREENING_FILENAME = "NonDiabScreening.csv"
LAB_FILENAME = "NonDiabSampleResults.csv"

#: Made-up date of enrolment (day 0). Time of day and day order are real; the
#: date is not. The other Jaeb loader with day offsets (Aleppo) uses the same one.
ANCHOR_DATE = pd.Timestamp("2020-01-01")

# The sensor reports 40-400 mg/dL; the file stores readings outside it as 39 and 401
SENSOR_LOW_CODE = 39
SENSOR_HIGH_CODE = 401

# The study counted a participant as non-diabetic only below this central-lab HbA1c
HBA1C_NORMAL_BELOW_PCT = 5.7

# The paper analysed 153 of the 169 participants with sensor data. Its 16
# exclusions are followed here; "Excluded participants" in the README says how
# they were identified.
#: Not in the paper's healthy cohort: a central-lab HbA1c of 5.7%, or an islet
#: autoantibody
_NOT_HEALTHY = frozenset({12, 13, 17, 68, 70, 93, 109, 139, 159, 160, 170, 189})
#: Under the paper's minimum of 24 hours of readings between midnight and 6 am
_TOO_LITTLE_DATA = frozenset({43, 127, 156, 190})
#: Sensor readings dated a month before enrolment. The paper kept this participant
_MISDATED_READINGS = frozenset({157})

#: Source participant IDs that are not loaded
EXCLUDED_PARTICIPANTS = _NOT_HEALTHY | _TOO_LITTLE_DATA | _MISDATED_READINGS

CGM_RECORD_TYPE = "CGM"
# Meter values entered into the sensor; they are not sensor readings
CALIBRATION_RECORD_TYPE = "Calibration"


def _read_table(raw_path: Path, filename: str, columns: list[str]) -> pd.DataFrame:
    """Read the named columns of one raw table, without excluded participants."""
    # Some of the files start with a UTF-8 byte-order mark and some don't
    table = pd.read_csv(raw_path / filename, encoding="utf-8-sig")
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(
            f"{filename} lacks the column(s) {missing}. The loader was written for "
            "the release with 14 'NonDiab*.csv' tables; see the README."
        )
    kept = table[~table["PtID"].isin(sorted(EXCLUDED_PARTICIPANTS))]
    return pd.DataFrame(kept[columns])


def load_raw_cgm(raw_path: Path) -> dict[str, pd.DataFrame]:
    """Read the sensor readings into one raw DataFrame per patient ID."""
    columns = ["PtID", "DeviceDtDaysFromEnroll", "DeviceTm", "RecordType", "Value"]
    table = _read_table(raw_path, CGM_FILENAME, columns)
    unknown = set(table["RecordType"]) - {CGM_RECORD_TYPE, CALIBRATION_RECORD_TYPE}
    if unknown:
        raise ValueError(f"Unknown RecordType in {CGM_FILENAME}: {sorted(unknown)}")
    readings = table[table["RecordType"] == CGM_RECORD_TYPE]
    return {
        format_patient_id(DATASET_NAME, str(participant)): pd.DataFrame(
            rows
        ).reset_index(drop=True)
        for participant, rows in readings.groupby("PtID")
    }


def load_demographics(
    raw_path: Path, patient_ids: Iterable[str]
) -> dict[str, dict[str, object]]:
    """Read canonical demographic fields for the given patient IDs.

    Everyone is ``normoglycemic``: the study enrolled people with a point-of-care
    HbA1c below 5.7% and kept those whose central-lab HbA1c was also below 5.7%.
    A participant without that confirmation is an error, not a label to guess.
    """
    roster = _read_table(raw_path, ROSTER_FILENAME, ["PtID", "AgeAsOfEnrollDt"])
    screening = _read_table(
        raw_path,
        SCREENING_FILENAME,
        ["PtID", "Gender", "Race", "Ethnicity", "Weight", "Height"],
    )
    labs = _read_table(raw_path, LAB_FILENAME, ["PtID", "ResultName", "Value"])
    hba1c = pd.Series(
        labs.loc[labs["ResultName"] == "HbA1c", "Value"].to_numpy(),
        index=labs.loc[labs["ResultName"] == "HbA1c", "PtID"].to_numpy(),
    )
    if hba1c.index.has_duplicates:
        raise ValueError(f"{LAB_FILENAME} has more than one HbA1c for a participant")

    fields = screening.merge(roster, on="PtID", validate="one_to_one")
    fields["hba1c_pct"] = hba1c.reindex(fields["PtID"].to_numpy()).to_numpy()
    fields.index = pd.Index(
        [
            format_patient_id(DATASET_NAME, str(participant))
            for participant in fields["PtID"]
        ]
    )

    wanted = list(patient_ids)
    unknown = sorted(set(wanted) - set(fields.index))
    if unknown:
        raise ValueError(
            f"Participants with sensor readings but no roster or screening row: "
            f"{unknown}"
        )
    fields = fields.loc[wanted]
    unconfirmed = fields.index[~(fields["hba1c_pct"] < HBA1C_NORMAL_BELOW_PCT)].tolist()
    if unconfirmed:
        raise ValueError(
            f"No central-lab HbA1c below {HBA1C_NORMAL_BELOW_PCT}% for {unconfirmed}, "
            "so they can't be labelled normoglycemic. This is not the release the "
            "loader was written for; see the README."
        )

    return {
        str(patient_id): {
            "age_years": float(age),
            "sex": sex,
            # The source gives weight (kg) and height (cm), not BMI
            "bmi": float(weight) / (float(height) / 100) ** 2,
            "hba1c_pct": float(hba1c_pct),
            "ethnicity": f"{race}, {ethnicity}",
            "diabetes_type": "normoglycemic",
            "device": CGM_DEVICE,
        }
        for patient_id, age, sex, weight, height, hba1c_pct, race, ethnicity in zip(
            fields.index,
            fields["AgeAsOfEnrollDt"],
            fields["Gender"],
            fields["Weight"],
            fields["Height"],
            fields["hba1c_pct"],
            fields["Race"],
            fields["Ethnicity"],
        )
    }


def clean_participant_data(raw_df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    """Convert one participant's readings to ``patient_id`` and ``bg_mM`` by time."""
    days = pd.to_timedelta(raw_df["DeviceDtDaysFromEnroll"].to_numpy(), unit="D")
    time_of_day = pd.to_timedelta(raw_df["DeviceTm"].tolist())
    out_of_range = raw_df["Value"].isin([SENSOR_LOW_CODE, SENSOR_HIGH_CODE])
    return pd.DataFrame(
        {
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: mg_dl_to_mmol_l(
                raw_df["Value"].where(~out_of_range)
            ).to_numpy(),
        },
        index=pd.DatetimeIndex(
            ANCHOR_DATE + days + time_of_day, name=ColumnNames.DATETIME.value
        ),
    ).sort_index()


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
