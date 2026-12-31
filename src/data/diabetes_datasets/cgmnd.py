# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Code shared by the two CGMND loaders (Jaeb Center).

``shah_2019`` (ages 7 to 80) and ``dubose_2022`` (ages 1 to 6) are the same kind
of study: blinded Dexcom G6 sensors on healthy people without diabetes, released
by the Jaeb Center. The file layouts differ, so each loader reads its own files.
What they share is here: the sensor's out-of-range codes, the study's HbA1c
limit, and the steps from clean readings to a processed frame.
"""

from collections.abc import Iterable, Mapping

import pandas as pd

from ...utils.unit import mg_dl_to_mmol_l
from ..models import ColumnNames
from ..preprocessing.pipeline import preprocessing_pipeline

INTERVAL_MINS = 5

# The sensor reports 40-400 mg/dL; the files store readings outside it as 39 and 401
SENSOR_LOW_CODE = 39
SENSOR_HIGH_CODE = 401

# Both studies counted a participant as non-diabetic only below this laboratory HbA1c
HBA1C_NORMAL_BELOW_PCT = 5.7


def require_columns(
    table: pd.DataFrame, filename: str, columns: Iterable[str], release: str
) -> None:
    """Raise if ``table`` lacks a column the loader reads.

    Args:
        table: A raw table as read from ``filename``.
        filename: Name of the file, for the message.
        columns: Columns the loader reads.
        release: What the release the loader was written for looks like.

    Raises:
        ValueError: If a column is missing.
    """
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(
            f"{filename} lacks the column(s) {missing}. The loader was written for "
            f"{release}; see the README."
        )


def readings_frame(
    timestamps: pd.DatetimeIndex, values_mg_dl: pd.Series, patient_id: str
) -> pd.DataFrame:
    """Build ``patient_id`` and ``bg_mM`` by time from sensor readings in mg/dL.

    The out-of-range codes become missing values, and nothing is rounded.

    Args:
        timestamps: Time of each reading.
        values_mg_dl: The readings, in the same order.
        patient_id: Standard patient ID.

    Returns:
        One row per reading, indexed by ``datetime`` in time order.
    """
    out_of_range = values_mg_dl.isin([SENSOR_LOW_CODE, SENSOR_HIGH_CODE])
    return pd.DataFrame(
        {
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: mg_dl_to_mmol_l(
                values_mg_dl.where(~out_of_range)
            ).to_numpy(),
        },
        index=pd.DatetimeIndex(timestamps, name=ColumnNames.DATETIME.value),
    ).sort_index()


def put_on_grid(
    readings: pd.DataFrame, patient_id: str, demographics: Mapping[str, object]
) -> pd.DataFrame:
    """Put one participant's readings on a 5-minute grid and add demographics.

    Demographics are added after resampling, so they are never aggregated.

    Args:
        readings: Output of :func:`readings_frame`.
        patient_id: Standard patient ID.
        demographics: Canonical demographic fields, one value each.

    Returns:
        The processed frame for this participant.
    """
    processed = preprocessing_pipeline(
        patient_id,
        readings,
        use_aggregation=True,
        freq_mins=INTERVAL_MINS,
    )
    return processed.assign(**demographics)


def race_and_ethnicity(race: object, ethnicity: object) -> str:
    """Join the source's race and ethnicity answers into the one ``ethnicity`` field."""
    return f"{race}, {ethnicity}"
