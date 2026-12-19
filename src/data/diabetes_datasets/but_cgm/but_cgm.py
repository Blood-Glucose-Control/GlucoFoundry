# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the BUT CGM dataset (PhysioNet)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import (
    SUBJECT_INFO_FILENAME,
    load_demographics,
    load_raw_cgm,
    process_participant,
)

logger = logging.getLogger(__name__)


class ButCgmDataLoader(DatasetBase):
    """Data loader for BUT CGM: CGM and demographics, one series per participant.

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
        return "but_cgm"

    @property
    def description(self) -> str:
        return (
            "Brno University of Technology CGM database (PhysioNet v1.0.0): 58 "
            "healthy adults with CGM in 63 recordings, Dexcom G7 every 5 minutes "
            "for about 10 days. ECG, activity and meal files are not loaded."
        )

    def load_raw(self) -> dict[str, pd.DataFrame]:
        """Return the raw CGM rows per patient ID, downloading them if needed."""
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_cgm(raw_path)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        raw_by_patient = self.load_raw()
        raw_path = self.cache_manager.get_absolute_path_by_type(
            self.dataset_name, "raw"
        )
        demographics = load_demographics(raw_path / SUBJECT_INFO_FILENAME)

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(
                raw_df, patient_id, demographics[patient_id]
            )
            for patient_id, raw_df in raw_by_patient.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d BUT CGM patients", len(processed))
        return processed
