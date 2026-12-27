# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from ....utils.os_helper import get_project_root
from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.generic_cleaning import erase_consecutive_nan_values
from ...preprocessing.pipeline import preprocessing_pipeline
from ...preprocessing.time_processing import get_most_common_time_interval
from ...utils.patient_id import format_patient_id

logger = logging.getLogger(__name__)


class PreprocessConfig(BaseModel):
    day_start_time_hours: int = 4
    gap_threshold: timedelta = timedelta(hours=2)
    min_sample_size: int = 100
    sampling_frequency_min: int = 5
    # sampling_interpolation: InterpolationMethod = InterpolationMethod.LINEAR


default_config = PreprocessConfig()

# Interim column: minutes over which a bolus was delivered (see preprocess.py).
# spread_extended_boluses() uses it and removes it, so it is not an output column.
BOLUS_DURATION_MINS = "bolusDurationMins"


# 	pid	date	tableType	bolusType	normalBolus	expectedNormalBolus	extendedBolus	expectedExtendedBolus	bolusDurationMins	bgInput	foodG	iob	cr	isf	bgMgdl	rate	suprBasalType	suprRate
def data_translation(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    'pid' -> patient_id
    'date' -> datetime
    'tableType' -> msg_type (bolus, wizard, cgm). wizard contains information like carbs intake
    'eventType': This is bolus type
    'normal': Number of units of normal bolus
    'expectedNormal'
    'extended': Number of units for extended delivery
    'expectedExtended'
    'bolusDurationMins': Minutes over which the bolus was delivered (kept as is)
    'bgInput' -> Blood glucose as inputted into wizard in mg
    'carbInput' -> Carbohydrates as inputted into wizard in mg
    'iob': Units of insulin on board
    'cr': Number of mg carbs covered by unit of insulin. Not used yet but we can find a way to give model a hint about the slope of the glucose curve
    'isf': Number of bgs covered by unit of insulin. Same as above
    'recordType': CGM | CALIBRATION
    'glucoseValue' -> bg_mM
    """
    if BOLUS_DURATION_MINS not in df_raw.columns:
        raise ValueError(
            f"Aleppo interim data has no {BOLUS_DURATION_MINS} column. The interim "
            "files were written before extended boluses were added to dose_units: "
            "delete cache/data/aleppo_2017/interim and rebuild from the raw tables."
        )
    df = df_raw.copy()
    # TODO: Rename to the correct column names
    df = df.rename(
        columns={
            "pid": ColumnNames.P_NUM.value,
            "date": ColumnNames.DATETIME.value,
            "tableType": ColumnNames.MSG_TYPE.value,
            "normalBolus": ColumnNames.DOSE_UNITS.value,
            # "expectedNormalBolus": ColumnNames.EXPECTED_NORMAL.value,
            # "extendedBolus": ColumnNames.EXTENDED.value,
            # "expectedExtendedBolus": ColumnNames.EXPECTED_EXTENDED.value,
            # "bgInput": ColumnNames.BG.value, todo: Maybe tag the record type as bgInput
            "foodG": ColumnNames.CARBOHYDRATE_G.value,
            "iob": ColumnNames.IOB.value,
            # "cr": ColumnNames.INSULIN_CARB_RATIO.value,
            # "isf": ColumnNames.ISF.value,
            "recordType": ColumnNames.RECORD_TYPE.value,
            "bgMgdl": ColumnNames.BG.value,
            # "rate": ColumnNames.RATE.value,
            "basalDurationMins": ColumnNames.BASAL_DURATION_MINS.value,
            "suprBasalType": ColumnNames.SUPR_BASAL_TYPE.value,
            "suprRate": ColumnNames.SUPR_RATE.value,
        }
    )
    # Drop the expected columns for now
    df.drop(columns=["expectedNormalBolus", "expectedExtendedBolus"], inplace=True)
    df.set_index(ColumnNames.DATETIME.value, inplace=True)
    df.sort_index(inplace=True)
    df.index = pd.to_datetime(df.index)

    # Convert blood glucose from mg/dL to mmol/L
    df[ColumnNames.BG.value] = mg_dl_to_mmol_l(df[ColumnNames.BG.value])

    return df


def spread_extended_boluses(patient_df: pd.DataFrame, freq_mins: int) -> pd.DataFrame:
    """Add each extended bolus to ``dose_units``, spread over its delivery time.

    A pump delivers the extended part of a ``dual/square`` bolus, and all of a
    ``square`` bolus, evenly over a set time. The recorded (delivered) amount is
    split into equal shares over the whole ``freq_mins`` steps its duration
    covers, as basal rollover counts them: the first share goes on the bolus's
    own row, each later share on a new row one grid step after the last. A
    duration shorter than two steps delivers in the bolus's own step.

    The later rows are stamped with grid times, counted from the step the
    bolus's own row is resampled into. Stamping them at the bolus time plus
    whole steps would not do: resampling rounds a time exactly half-way between
    two steps to the even one, so a bolus at hh:02:30 and its share at hh:07:30
    round in opposite directions and shares pair up in every second step.

    The new rows carry only ``patient_id`` and ``dose_units``. Shares that fall
    after the step of the patient's last record are left out, as a basal rate
    stops at the end of the data.

    Args:
        patient_df: One patient's frame from :func:`data_translation` (datetime
            index), with ``dose_units`` holding the immediate bolus amounts.
        freq_mins: Step of the grid the frame will be resampled to, in minutes.

    Returns:
        A copy in time order, without the ``bolusDurationMins`` column;
        ``extendedBolus`` keeps the recorded amounts.

    Raises:
        ValueError: If ``freq_mins`` is not positive, or an extended bolus has
            no delivery time.
    """
    if freq_mins <= 0:
        raise ValueError(f"freq_mins must be a positive number of minutes: {freq_mins}")

    dose_col = ColumnNames.DOSE_UNITS.value
    df = patient_df.drop(columns=[BOLUS_DURATION_MINS])
    extended = pd.to_numeric(patient_df[ColumnNames.EXTENDED_BOLUS.value]).to_numpy(
        dtype=float
    )
    is_extended = extended > 0
    if not is_extended.any():
        return df

    amounts = extended[is_extended]
    durations = pd.to_numeric(patient_df[BOLUS_DURATION_MINS]).to_numpy(dtype=float)[
        is_extended
    ]
    missing = np.isnan(durations) | (durations < 0)
    if missing.any():
        pid = patient_df[ColumnNames.P_NUM.value].iloc[0]
        raise ValueError(
            f"Aleppo patient {pid}: {int(missing.sum())} extended bolus(es) with "
            "no delivery time (a missing or negative duration, or an upload "
            "source whose duration unit the dataset does not state)."
        )

    steps = np.maximum(1, np.floor(durations / freq_mins)).astype(int)
    shares = amounts / steps

    # First share: on the bolus's own row, with any immediate part.
    dose = pd.to_numeric(df[dose_col]).to_numpy(dtype=float, copy=True)
    dose[is_extended] = np.nan_to_num(dose[is_extended]) + shares
    df[dose_col] = dose

    # Later shares: one new row per step.
    later = steps - 1
    if not later.any():
        return df
    # Same rounding as the resampling in preprocessing/sampling.py.
    freq = f"{freq_mins}min"
    first_step = df.index[is_extended].round(freq)
    step_number = np.concatenate([np.arange(1, n) for n in steps])
    times = np.repeat(first_step, later) + pd.to_timedelta(
        step_number * freq_mins, unit="min"
    )
    added = pd.DataFrame(
        {
            ColumnNames.P_NUM.value: patient_df[ColumnNames.P_NUM.value].iloc[0],
            dose_col: np.repeat(shares, later),
        },
        index=pd.DatetimeIndex(times, name=df.index.name),
    )
    added = added[added.index <= df.index.max().round(freq)]
    return pd.concat([df, added]).sort_index(kind="stable")


def keep_overlapping_data(patient_df: pd.DataFrame) -> pd.DataFrame | None:
    """
    Args:
        patient_df: A dataframe that has been through data_translation (datetime is the index)

    Keep data that has overlapping time windows for all table types.
    Note that not all patients have data for all table types so we only consider the table types that are present.

    Don't think we are losing too much data here. Most patients still have at least 6 months worth of data after this step except for some patients.
    - p216, p019, p081, p289, p138 (check 3.18 notebook for more details)
    """
    table_types = patient_df[ColumnNames.MSG_TYPE.value].unique()
    start_datetime = None  # This should be the max of all the min datetimes
    end_datetime = None  # This should be the min of all the max datetimes

    for table_type in table_types:
        table_data = patient_df[patient_df[ColumnNames.MSG_TYPE.value] == table_type]
        if table_data.empty:
            continue

        min_datetime = table_data.index.min()
        max_datetime = table_data.index.max()

        # Find the latest start time of all table types
        if start_datetime is None or min_datetime > start_datetime:
            start_datetime = min_datetime

        # Find the earliest end time of all table types
        if end_datetime is None or max_datetime < end_datetime:
            end_datetime = max_datetime

    if start_datetime is None or end_datetime is None:
        return None

    has_overlap = start_datetime < end_datetime
    if not has_overlap:
        # This shouldn't happen
        logger.warning(
            f"Patient {patient_df[ColumnNames.P_NUM.value].iloc[0]} has no overlapping data"
        )
        return None

    # Filter using the index (datetime)
    return patient_df[
        (patient_df.index >= start_datetime) & (patient_df.index <= end_datetime)
    ]


def process_one_patient(
    df_raw: pd.DataFrame, debug: bool = False, verbose: bool = False
) -> pd.DataFrame | None:
    """
    Process the raw data for one patient:
        1. Translate the data (columns and units)
        2. Keep overlapping data (for bolus, wizard, cgm and basal)
        3. Spread each extended bolus over its delivery time into dose_units
        4. Rollover basal rate to the next few rows if the rate is not null
        5. preprocessing_pipeline (This include resampling and deriving cob and iob)
    """
    HOURS_OF_CONSECUTIVE_NAN_VALUES = 6
    df = df_raw.copy()

    # Translate the data
    df = data_translation(df)
    pid = df[ColumnNames.P_NUM.value].iloc[0]

    # Keep overlapping data
    logger.info(f"Keeping overlapping data for patient {pid}")
    df = keep_overlapping_data(df)
    if df is None:
        return None

    # Print data meta: span of datetime index and number of rows
    if verbose:
        start_dt = df.index.min()
        end_dt = df.index.max()
        carb_rows = df[df[ColumnNames.CARBOHYDRATE_G.value].notna()]
        bolus = df[df[ColumnNames.DOSE_UNITS.value].notna()]
        logger.info(
            f"Patient {pid} processed data spans from {start_dt} to {end_dt} ({(end_dt - start_dt)})"
        )
        logger.info(f"Number of rows with carbohydrate intake: {len(carb_rows)}")
        logger.info(f"Number of rows with bolus: {len(bolus)}")

    # Extended boluses enter dose_units over their delivery time. The step is
    # taken from the recorded rows, before any are added, and handed on so the
    # resampling grid is the one those rows give.
    freq_mins = get_most_common_time_interval(df)
    df = spread_extended_boluses(df, freq_mins)

    # Resampling to constant interval, rollover basal rate and derive cob and iob
    df = preprocessing_pipeline(
        pid,
        df,
        use_aggregation=True,
        basal_delivery_type="temp",
        freq_mins=freq_mins,
    )

    # Drop days with more than 6 hours of consecutive NaN values
    freq_mins = get_most_common_time_interval(df)
    max_consecutive_nan_values_per_day = (
        HOURS_OF_CONSECUTIVE_NAN_VALUES * 60
    ) // freq_mins
    # Note that it is possible that we have bolus from the deleted days. because we rollover first then delete.
    df = erase_consecutive_nan_values(
        df, max_consecutive_nan_values_per_day=max_consecutive_nan_values_per_day
    )

    # Debug only
    if debug:
        debug_dir = get_project_root() / "cache" / "data" / "aleppo_2017" / "debug"
        os.makedirs(debug_dir, exist_ok=True)
        df.to_csv(debug_dir / f"p{pid}.csv", index=True)
    return df


def process_single_patient_file(patient_file_tuple: tuple) -> tuple:
    """
    Process a single patient file for parallel execution.

    Note: Standalone function created to support multiprocessing, as corruption issues
    occur when using class methods with ProcessPoolExecutor.

    Args:
        patient_file_tuple (tuple): Tuple containing (filename, interim_path) where
            filename is the CSV filename and interim_path is the source directory.

    Returns:
        tuple: Tuple containing (patient_id, df) where patient_id is the patient ID
            and df is the processed DataFrame, or ``(None, None)`` when cleaning
            leaves no data for the patient. Saving is left to the caller, which
            publishes all patients together as one processed snapshot.
    """
    filename, interim_path = patient_file_tuple

    df = pd.read_csv(interim_path / filename)

    # Process the patient first to get the formatted patient_id
    df = process_one_patient(df)

    if df is None or df.empty:
        logger.warning(f"No data left after cleaning patient file {filename}; skipped")
        return (None, None)

    raw_patient_id = df[ColumnNames.P_NUM.value].iloc[0]
    patient_id = format_patient_id("aleppo_2017", raw_patient_id)
    df[ColumnNames.P_NUM.value] = patient_id
    logger.info(f"Done processing pid {patient_id}")

    return (patient_id, df)


# We can parallelize this by using multiprocessing because each patient is independent of each other.
def clean_all_patients(
    interim_path: Path,
    parallel: bool = True,
    max_workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Clean all patients' data in the interim path.

    Args:
        interim_path: Path to directory containing interim patient data files
        parallel: Whether to use parallel processing (default: True)
        max_workers: Maximum number of worker processes (None = use default)

    Returns:
        Dictionary mapping patient IDs to processed DataFrames. Patients with no
        data left after cleaning are skipped with a warning.

    Raises:
        RuntimeError: If cleaning any patient fails. Every patient is still
            attempted first, so the error lists all failures; nothing is
            returned, so no partial dataset can be cached as complete.
    """
    processed_data = {}
    failures: list[tuple[str, BaseException]] = []

    # Get all filenames
    filenames = list(os.listdir(interim_path))
    total_patients = len(filenames)

    if parallel:
        logger.info(
            f"Processing {total_patients} patients in parallel with {max_workers} workers"
        )
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_filename = {
                executor.submit(
                    process_single_patient_file, (filename, interim_path)
                ): filename
                for filename in filenames
            }

            # Collect results
            for index, future in enumerate(as_completed(future_to_filename), 1):
                filename = future_to_filename[future]
                progress = f"({index}/{total_patients})"
                try:
                    patient_id, df = future.result()
                except Exception as exc:
                    logger.error(
                        f"Error processing patient {filename} {progress}: {exc}"
                    )
                    failures.append((filename, exc))
                    continue
                if patient_id is not None:
                    processed_data[patient_id] = df
                    logger.info(
                        f"Successfully processed patient {patient_id} from {filename} {progress}"
                    )
    else:
        for index, filename in enumerate(filenames, 1):
            progress = f"({index}/{total_patients})"
            try:
                patient_id, df = process_single_patient_file((filename, interim_path))
            except Exception as exc:
                logger.error(f"Error processing patient {filename} {progress}: {exc}")
                failures.append((filename, exc))
                continue
            if patient_id is not None:
                processed_data[patient_id] = df
                logger.info(
                    f"{'-' * 10}Done processing pid {patient_id} {progress} {'-' * 10}"
                )

    if failures:
        listed = "; ".join(f"{name}: {exc}" for name, exc in failures[:5])
        more = f" (and {len(failures) - 5} more)" if len(failures) > 5 else ""
        raise RuntimeError(
            f"Failed to clean {len(failures)} of {total_patients} Aleppo patients: "
            f"{listed}{more}"
        ) from failures[0][1]
    return processed_data


def clean_dataset_data(
    interim_path: Path,
    parallel: bool = True,
    max_workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Canonical cleaner helper name for Aleppo 2017 raw inputs."""
    return clean_all_patients(
        interim_path=interim_path,
        parallel=parallel,
        max_workers=max_workers,
    )
