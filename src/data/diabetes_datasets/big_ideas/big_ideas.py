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

logger = logging.getLogger(__name__)


class BigIdeasDataLoader(DatasetBase):
    """Data loader for BIG IDEAs: CGM and logged carbohydrates, no insulin.

    The dataset is small, so participants are processed sequentially.

    Attributes:
        keep_columns: Specific columns to load from the dataset.
        use_cached: Whether to use cached processed data if available.
    """

    def __init__(self, keep_columns: list[str] | None = None, use_cached: bool = True):
        """Initialize the loader and load the data.

        Args:
            keep_columns: Optional list of columns to retain per patient.
            use_cached: Whether to load cached processed data when available.
        """
        super().__init__()
        self.keep_columns = keep_columns
        self.use_cached = use_cached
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
            "5 minutes for 8-10 days, with food logs. Wearable signals are not loaded."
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
        demographics = load_demographics(raw_path / DEMOGRAPHICS_FILENAME)

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(
                glucose, carbs, patient_id, demographics[patient_id]
            )
            for patient_id, (glucose, carbs) in raw_by_patient.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d BIG IDEAs patients", len(processed))
        return processed
