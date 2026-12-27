# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the DuBose 2022 dataset (CGMND young children, Jaeb Center).

Raw files used, from the Jaeb public dataset "A Study to Assess Continuous Glucose
Sensor Profiles in Healthy Non-Diabetic Participants Aged <7 Years". All are
pipe-delimited text in the release's ``Data Tables`` folder:
- ``CGMNDDeviceCGM.txt``: one row per sensor reading, with the upload it came
  from, a date and time, and the value in mg/dL
- ``CGMNDScreening.txt``: one row per visit, with the sensor lot placed at it.
  The first visit also has age, sex, race, ethnicity and BMI
- ``CGMNDTestResults.txt``: laboratory HbA1c and islet autoantibody results

The loader follows the paper's exclusions (:func:`select_cohort`); the README
gives the counts.
"""

import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ...utils.patient_id import format_patient_id
from ..cgmnd import (
    HBA1C_NORMAL_BELOW_PCT,
    put_on_grid,
    race_and_ethnicity,
    readings_frame,
    require_columns,
)

logger = logging.getLogger(__name__)

DATASET_NAME = "dubose_2022"
CGM_DEVICE = "Dexcom G6 Pro"

CGM_FILENAME = "Data Tables/CGMNDDeviceCGM.txt"
SCREENING_FILENAME = "Data Tables/CGMNDScreening.txt"
LAB_FILENAME = "Data Tables/CGMNDTestResults.txt"

_RELEASE = "the release with five 'CGMND*.txt' tables in 'Data Tables'"

# The paper left out the readings of one sensor lot, whose sensors read high, and
# one more wear with a mean of 151 mg/dL. It names neither; "Excluded readings"
# in the README says how they were identified.
#: ``CGMLotNumber`` of the lot the paper left out
EXCLUDED_CGM_LOT = 5277574
#: ``ParentRDeviceUploadsID`` of the wear the paper left out
EXCLUDED_UPLOADS = frozenset({143})

# The paper analysed participants with at least 72 hours of usable readings, 24 of
# them at night, which it defines as 10 pm to 5:59 am. A reading stands for 5 minutes.
MIN_READINGS = 72 * 12
MIN_NIGHT_READINGS = 24 * 12
NIGHT_STARTS_HOUR = 22
NIGHT_ENDS_HOUR = 6

ANTIBODY_STATUS_COLUMNS = ("IAAStatus", "IA2Status", "GAD65Status", "ZnT8Status")

_SOURCE_TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"
_SOURCE_DATE_FORMAT = "%m/%d/%Y"


def _read_table(raw_path: Path, filename: str, columns: list[str]) -> pd.DataFrame:
    """Read the named columns of one raw table. The source writes ``.`` for missing."""
    table = pd.read_csv(raw_path / filename, sep="|", na_values=["."])
    require_columns(table, filename, columns, release=_RELEASE)
    return pd.DataFrame(table[columns])


def _read_cgm(raw_path: Path) -> pd.DataFrame:
    """Read every sensor reading, with ``DeviceDtTm`` as a timestamp."""
    columns = [
        "DeidentID",
        "ParentRDeviceUploadsID",
        "DeviceDtTm",
        "RecordType",
        "Value",
        "Units",
        "Unusable",
    ]
    table = _read_table(raw_path, CGM_FILENAME, columns)
    expected = {"RecordType": "CGM", "Units": "mg/dL", "Unusable": "False"}
    for column, value in expected.items():
        odd = set(table[column].astype(str)) - {value}
        if odd:
            raise ValueError(
                f"{CGM_FILENAME} has {column} value(s) {sorted(odd)}. The loader "
                f"was written for {_RELEASE}, where every row is a usable sensor "
                "reading in mg/dL; see the README."
            )
    table["DeviceDtTm"] = pd.to_datetime(
        table["DeviceDtTm"], format=_SOURCE_TIME_FORMAT
    )
    return table.drop(columns=list(expected))


def _read_visits(raw_path: Path, columns: list[str]) -> pd.DataFrame:
    """Read the screening rows of enrolled participants, in visit order."""
    table = _read_table(
        raw_path, SCREENING_FILENAME, ["DeidentID", "VisitDt", "PtEligible", *columns]
    )
    visits = pd.DataFrame(table[table["PtEligible"] == "Yes"])
    visits["VisitDt"] = pd.to_datetime(visits["VisitDt"], format=_SOURCE_DATE_FORMAT)
    return visits.sort_values(["VisitDt", "DeidentID"]).drop(columns="PtEligible")


def _read_labs(raw_path: Path) -> pd.DataFrame:
    """Read the laboratory results, one row per participant, indexed by source ID."""
    labs = _read_table(
        raw_path, LAB_FILENAME, ["DeidentID", "Hba1cValue", *ANTIBODY_STATUS_COLUMNS]
    )
    if labs["DeidentID"].duplicated().any():
        raise ValueError(f"{LAB_FILENAME} has more than one row for a participant")
    for column in ANTIBODY_STATUS_COLUMNS:
        # The source writes one status in lower case
        labs[column] = labs[column].str.lower()
    return labs.set_index("DeidentID")


def _outside_healthy_cohort(
    labs: pd.DataFrame, participants: Iterable[int]
) -> dict[int, str]:
    """Why each participant with a raised HbA1c or a positive antibody is left out.

    The paper analysed only participants with no islet autoantibodies and a
    laboratory HbA1c below 5.7%. The source gives each antibody result as
    positive or negative.

    Raises:
        ValueError: If a participant has no HbA1c value or an antibody status
            that is neither positive nor negative.
    """
    wanted = sorted(participants)
    results = labs.reindex(wanted)
    statuses = results[list(ANTIBODY_STATUS_COLUMNS)]
    incomplete = results.index[
        results["Hba1cValue"].isna()
        | ~statuses.isin(["positive", "negative"]).all(axis=1)
    ].tolist()
    if incomplete:
        raise ValueError(
            f"{LAB_FILENAME} has no complete HbA1c and islet autoantibody result "
            f"for participant(s) {incomplete}, so they can be neither labelled "
            "normoglycemic nor left out. This is not the release the loader was "
            "written for; see the README."
        )
    reasons = {}
    for participant, row in results.iterrows():
        found = []
        if not row["Hba1cValue"] < HBA1C_NORMAL_BELOW_PCT:
            found.append(f"laboratory HbA1c of {HBA1C_NORMAL_BELOW_PCT}% or more")
        if (row[list(ANTIBODY_STATUS_COLUMNS)] == "positive").any():
            found.append("positive islet autoantibody")
        if found:
            reasons[int(str(participant))] = "; ".join(found)
    return reasons


def _usable_readings(cgm: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """Drop the readings the paper left out: one sensor lot and one more wear.

    The lot number is recorded per visit. An upload belongs to the latest visit
    on or before its first reading.

    Raises:
        ValueError: If an upload starts before the participant's first visit, or
            its visit has no lot number.
    """
    # The first reading of each upload, in time order
    uploads = cgm.sort_values(["DeviceDtTm", "DeidentID"]).drop_duplicates(
        ["DeidentID", "ParentRDeviceUploadsID"]
    )
    with_lot = pd.merge_asof(
        uploads[["DeidentID", "ParentRDeviceUploadsID", "DeviceDtTm"]],
        visits[["DeidentID", "VisitDt", "CGMLotNumber"]],
        left_on="DeviceDtTm",
        right_on="VisitDt",
        by="DeidentID",
        direction="backward",
    )
    unknown = sorted(set(with_lot.loc[with_lot["CGMLotNumber"].isna(), "DeidentID"]))
    if unknown:
        raise ValueError(
            f"No sensor lot for the readings of participant(s) {unknown}: "
            f"{SCREENING_FILENAME} has no visit with a lot number on or before the "
            "day they start. This is not the release the loader was written for; "
            "see the README."
        )
    left_out = with_lot.loc[
        (with_lot["CGMLotNumber"] == EXCLUDED_CGM_LOT)
        | with_lot["ParentRDeviceUploadsID"].isin(sorted(EXCLUDED_UPLOADS)),
        "ParentRDeviceUploadsID",
    ]
    return pd.DataFrame(cgm[~cgm["ParentRDeviceUploadsID"].isin(left_out.tolist())])


def _too_little_data(usable: pd.DataFrame, participants: Iterable[int]) -> set[int]:
    """Participants under the paper's minimum of usable readings."""
    hour = usable["DeviceDtTm"].dt.hour
    at_night = (hour >= NIGHT_STARTS_HOUR) | (hour < NIGHT_ENDS_HOUR)
    wanted = sorted(participants)
    total = usable.groupby("DeidentID").size().reindex(wanted, fill_value=0)
    night = usable[at_night].groupby("DeidentID").size().reindex(wanted, fill_value=0)
    too_few = (total < MIN_READINGS) | (night < MIN_NIGHT_READINGS)
    return {participant for participant, few in zip(wanted, too_few.tolist()) if few}


def select_cohort(raw_path: Path) -> tuple[dict[str, pd.DataFrame], dict[int, str]]:
    """Read the sensor readings and apply the paper's exclusions.

    In the paper's order: the readings of one sensor lot and of one more wear
    are dropped; then participants with under 72 hours of readings left, or
    under 24 at night, are left out, as are those with a laboratory HbA1c of
    5.7% or more or a positive islet autoantibody.

    Args:
        raw_path: Folder the release was unzipped into.

    Returns:
        The usable readings of each loaded participant by patient ID, and the
        reason for each source participant ID that is left out.
    """
    cgm = _read_cgm(raw_path)
    participants = set(cgm["DeidentID"])
    usable = _usable_readings(cgm, _read_visits(raw_path, ["CGMLotNumber"]))

    excluded = _outside_healthy_cohort(_read_labs(raw_path), participants)
    too_little = (
        "under 72 hours of usable sensor readings, or under 24 hours of them "
        "between 10 pm and 6 am"
    )
    for participant in sorted(_too_little_data(usable, participants)):
        reasons = [excluded[participant]] if participant in excluded else []
        excluded[participant] = "; ".join([*reasons, too_little])
    excluded = dict(sorted(excluded.items()))

    kept = usable[~usable["DeidentID"].isin(sorted(excluded))]
    readings = {
        format_patient_id(DATASET_NAME, str(participant)): pd.DataFrame(
            rows
        ).reset_index(drop=True)
        for participant, rows in kept.groupby("DeidentID")
    }
    logger.info(
        "DuBose 2022: %d participants loaded, %d left out, %d of %d readings dropped "
        "with the excluded lot and wear",
        len(readings),
        len(excluded),
        len(cgm) - len(usable),
        len(cgm),
    )
    return readings, excluded


def load_raw_cgm(raw_path: Path) -> dict[str, pd.DataFrame]:
    """Read the usable sensor readings into one raw DataFrame per patient ID."""
    return select_cohort(raw_path)[0]


def load_demographics(
    raw_path: Path, patient_ids: Iterable[str]
) -> dict[str, dict[str, object]]:
    """Read canonical demographic fields for the given patient IDs.

    The values are from the first visit; a second wear months later has none of
    its own. ``sex`` keeps the source's labels, which the loader's
    ``DEMOGRAPHIC_VALUE_MAP`` translates.

    Everyone is ``normoglycemic``: the study enrolled children with a
    point-of-care HbA1c below 5.7% and analysed those whose laboratory HbA1c was
    also below 5.7% and who had no islet autoantibody. Asking for anyone else is
    an error, not a label to guess.
    """
    visits = _read_visits(raw_path, ["Age", "Gender", "Race", "Ethnicity", "BMI"])
    fields = visits.drop_duplicates("DeidentID", keep="first").set_index("DeidentID")
    labs = _read_labs(raw_path)
    by_patient_id = {
        format_patient_id(DATASET_NAME, str(participant)): int(str(participant))
        for participant in fields.index
    }

    wanted = list(patient_ids)
    unknown = sorted(set(wanted) - set(by_patient_id))
    if unknown:
        raise ValueError(f"Participants with no eligible screening row: {unknown}")
    participants = [by_patient_id[patient_id] for patient_id in wanted]
    not_healthy = _outside_healthy_cohort(labs, participants)
    if not_healthy:
        raise ValueError(
            f"Participants outside the study's healthy cohort can't be labelled "
            f"normoglycemic: {not_healthy}"
        )

    fields = fields.loc[participants]
    hba1c = labs["Hba1cValue"].reindex(participants)
    return {
        patient_id: {
            "age_years": float(age),
            "sex": sex,
            # Missing for a child under 2: the source gives no BMI
            "bmi": float(bmi),
            "hba1c_pct": float(hba1c_pct),
            "ethnicity": race_and_ethnicity(race, ethnicity),
            "diabetes_type": "normoglycemic",
            "device": CGM_DEVICE,
        }
        for patient_id, age, sex, bmi, hba1c_pct, race, ethnicity in zip(
            wanted,
            fields["Age"],
            fields["Gender"],
            fields["BMI"],
            hba1c,
            fields["Race"],
            fields["Ethnicity"],
        )
    }


def clean_participant_data(raw_df: pd.DataFrame, patient_id: str) -> pd.DataFrame:
    """Convert one participant's readings to ``patient_id`` and ``bg_mM`` by time."""
    return readings_frame(
        pd.DatetimeIndex(raw_df["DeviceDtTm"]), pd.Series(raw_df["Value"]), patient_id
    )


def process_participant(
    raw_df: pd.DataFrame, patient_id: str, demographics: dict[str, object]
) -> pd.DataFrame:
    """Clean one participant, put them on a 5-min grid and add demographics.

    A second wear stays in the same series, with missing glucose in between.
    """
    return put_on_grid(
        clean_participant_data(raw_df, patient_id), patient_id, demographics
    )
