# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the Sugimoto 2025 dataset (Communications Medicine).

The raw file is one wide CSV: a row per participant with ``ID`` (1-64), then one
column per reading named by its minutes since the start of the recording (``0``,
``5``, ... ``4315``). The unit is not stated; the values (53-266) are mg/dL.

The source gives neither dates nor clock times. Recordings start at
``ANCHOR_TIME``, and the time-of-day features are set to missing.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id

DATASET_NAME = "sugimoto_2025"
INTERVAL_MINS = 5
CGM_FILENAME = "CGM_data.csv"

#: Made-up start of every recording. Neither the date nor the time is real.
ANCHOR_TIME = pd.Timestamp("2000-01-01 00:00:00")


def load_raw_cgm(path: Path) -> dict[str, pd.Series]:
    """Glucose (mg/dL) by minutes since the start, per patient ID."""
    wide = pd.read_csv(path).set_index("ID")
    wide.columns = wide.columns.astype(int)
    return {
        format_patient_id(DATASET_NAME, str(participant)): pd.Series(
            row.to_numpy(), index=wide.columns
        )
        for participant, row in wide.iterrows()
    }


def process_participant(glucose: pd.Series, patient_id: str) -> pd.DataFrame:
    """Put one participant on the standard schema, starting at ``ANCHOR_TIME``.

    Everyone is ``no_diagnosis``: they had no previous diabetes diagnosis, and
    the paper's test results are not released per participant.
    """
    cleaned = pd.DataFrame(
        {
            ColumnNames.DATETIME.value: ANCHOR_TIME
            + pd.to_timedelta(glucose.index.to_numpy(), unit="min"),
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: np.asarray(mg_dl_to_mmol_l(glucose), dtype=float),
        }
    ).set_index(ColumnNames.DATETIME.value)
    processed = preprocessing_pipeline(
        patient_id, cleaned, use_aggregation=True, freq_mins=INTERVAL_MINS
    )
    return processed.assign(
        **{
            ColumnNames.HOUR_SIN.value: np.nan,
            ColumnNames.HOUR_COS.value: np.nan,
            "diabetes_type": "no_diagnosis",
        }
    )
