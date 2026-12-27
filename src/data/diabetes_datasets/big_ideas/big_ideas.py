# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the BIG IDEAs glycemic variability dataset (PhysioNet)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ...utils.patient_id import format_patient_id
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import (
    DATASET_NAME,
    DEMOGRAPHICS_FILENAME,
    PARTICIPANTS,
    dexcom_path,
    food_log_path,
    load_demographics,
    process_participant,
    read_dexcom_csv,
    read_food_log,
)
from .wristband import WRISTBAND_COLUMNS, load_wristband

logger = logging.getLogger(__name__)


class BigIdeasDataLoader(DatasetBase):
    """Data loader for BIG IDEAs: CGM and logged carbohydrates, no insulin.

    The dataset is small, so participants are processed sequentially.

    Attributes:
        keep_columns: Specific columns to load from the dataset.
        use_cached: Whether to use cached processed data if available.
        wristband: Whether the Empatica E4 wristband signals are included.
    """

    def __init__(
        self,
        keep_columns: list[str] | None = None,
        use_cached: bool = True,
        wristband: bool = False,
    ):
        """Initialize the loader and load the data.

        Args:
            keep_columns: Optional list of columns to retain per patient.
            use_cached: Whether to load cached processed data when available.
            wristband: Add the wristband signals (``WRISTBAND_COLUMNS`` in
                ``wristband.py``) on the 5-minute grid. The first time, this
                downloads the wristband files, which are far larger than the
                glucose and food files (see the README). Off by default.
        """
        super().__init__()
        self.keep_columns = keep_columns
        self.use_cached = use_cached
        self.wristband = wristband
        self.cache_manager = get_cache_manager()
        self.dataset_config: DatasetConfig = get_dataset_config(self.dataset_name)
        self.raw_data = None
        self.processed_data = None
        self.load_data()

    @property
    def dataset_name(self) -> str:
        return "big_ideas"

    @property
    def description(self) -> str:
        return (
            "BIG IDEAs Lab Glycemic Variability and Wearable Device Data "
            "(PhysioNet v1.1.3): 14 of 16 adults with HbA1c 5.2-6.4% (015 and 016 "
            "excluded), Dexcom G6 every "
            "5 minutes for 8-10 days, with food logs. Wristband heart rate is "
            "loaded with wristband=True."
        )

    def load_raw(self) -> dict[str, tuple[pd.Series, pd.Series]]:
        """Return (glucose mg/dL, carbohydrate g) series per patient ID.

        Downloads the files if they are missing.
        """
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return {
            format_patient_id(DATASET_NAME, participant): (
                read_dexcom_csv(dexcom_path(raw_path, participant)),
                read_food_log(food_log_path(raw_path, participant)),
            )
            for participant in PARTICIPANTS
        }

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        raw_by_patient = self.load_raw()
        raw_path = self.cache_manager.get_absolute_path_by_type(
            self.dataset_name, "raw"
        )
        interim_path = self.cache_manager.get_absolute_path_by_type(
            self.dataset_name, "interim"
        )
        demographics = load_demographics(raw_path / DEMOGRAPHICS_FILENAME)

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {}
        for participant in PARTICIPANTS:
            patient_id = format_patient_id(DATASET_NAME, participant)
            glucose, carbs = raw_by_patient[patient_id]
            processed[patient_id] = process_participant(
                glucose,
                carbs,
                patient_id,
                demographics[patient_id],
                load_wristband(participant, raw_path, interim_path)
                if self.wristband
                else None,
            )
        self.processed_data = processed
        with self.cache_manager.write_snapshot(self.dataset_name) as writer:
            writer.extra["wristband"] = self.wristband
            writer.write_patients(processed)
        logger.info("Processed and cached %d BIG IDEAs patients", len(processed))
        return processed

    def _load_cached_processed_data(self) -> ProcessedPatientDataFrames | None:
        """Load the current snapshot if it has what this loader was asked for.

        A snapshot without the wristband signals is a miss for
        ``wristband=True``. A snapshot with them serves ``wristband=False``
        once their columns are dropped: the other columns are the same.
        """
        cached = super()._load_cached_processed_data()
        if cached is None or self._cache_snapshot is None:
            return None
        has_wristband = bool(self._cache_snapshot.extra.get("wristband"))
        if self.wristband and not has_wristband:
            self._cache_snapshot = None
            return None
        if has_wristband and not self.wristband:
            return {
                patient_id: frame.drop(columns=list(WRISTBAND_COLUMNS), errors="ignore")
                for patient_id, frame in cached.items()
            }
        return cached
