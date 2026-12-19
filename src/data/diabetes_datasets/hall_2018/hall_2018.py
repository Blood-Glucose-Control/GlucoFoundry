# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the Hall 2018 "Glucotypes" dataset (PLOS Biology)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import (
    CGM_FILENAME,
    CLINICAL_FILENAME,
    load_demographics,
    load_raw_cgm,
    process_participant,
)

logger = logging.getLogger(__name__)


class Hall2018DataLoader(DatasetBase):
    """Data loader for Hall 2018: CGM and screening labels, no meals or insulin.

    The dataset is small, so participants are processed sequentially.

    Attributes:
        keep_columns: Specific columns to load from the dataset.
        use_cached: Whether to use cached processed data if available.
    """

    DEMOGRAPHIC_VALUE_MAP = {
        "diabetes_type": {
            "non-diabetic": "normoglycemic",
            "pre-diabetic": "prediabetes",
            "diabetic": "t2d",
        }
    }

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
        return "hall_2018"

    @property
    def description(self) -> str:
        return (
            "Hall et al. 2018, PLOS Biology ('Glucotypes'): 57 adults without a "
            "prior diabetes diagnosis (38 normoglycemic, 14 prediabetes, 5 T2D by "
            "the study's screening), Dexcom G4 every 5 minutes for about a week."
        )

    def load_raw(self) -> dict[str, pd.DataFrame]:
        """Return the raw CGM rows per patient ID, downloading them if needed."""
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_cgm(raw_path / CGM_FILENAME)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        raw_by_patient = self.load_raw()
        raw_path = self.cache_manager.get_absolute_path_by_type(
            self.dataset_name, "raw"
        )
        demographics = load_demographics(raw_path / CLINICAL_FILENAME)

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(
                raw_df, patient_id, demographics[patient_id]
            )
            for patient_id, raw_df in raw_by_patient.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d Hall 2018 patients", len(processed))
        return processed
