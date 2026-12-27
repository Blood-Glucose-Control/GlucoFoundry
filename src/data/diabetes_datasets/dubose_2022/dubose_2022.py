# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the DuBose 2022 dataset (CGMND young children, Jaeb Center)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import load_demographics, load_raw_cgm, process_participant

logger = logging.getLogger(__name__)


class DuBose2022DataLoader(DatasetBase):
    """Data loader for DuBose 2022: blinded CGM in healthy children aged 1 to 6.

    The dataset is small, so participants are processed sequentially.

    Attributes:
        keep_columns: Specific columns to load from the dataset.
        use_cached: Whether to use cached processed data if available.
    """

    # The per-row ``sex`` column keeps the source's labels
    DEMOGRAPHIC_VALUE_MAP = {"sex": {"Female": "F", "Male": "M"}}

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
        return "dubose_2022"

    @property
    def description(self) -> str:
        return (
            "DuBose et al. 2022, J Endocr Soc (CGMND young children): healthy "
            "children aged 1-6 without diabetes, blinded Dexcom G6 Pro every 5 "
            "minutes for up to 10 days, some with a second wear months later."
        )

    def load_raw(self) -> dict[str, pd.DataFrame]:
        """Return the usable sensor readings per patient ID.

        Raises an error with the download instructions if a required file is
        missing: the Jaeb Center releases the files only through its form.
        """
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_cgm(raw_path)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        raw_by_patient = self.load_raw()
        if not raw_by_patient:
            raise ValueError(
                "No participant is left after the paper's exclusions, so nothing "
                "is cached. This is not the release the loader was written for; "
                "see the README."
            )
        raw_path = self.cache_manager.get_absolute_path_by_type(
            self.dataset_name, "raw"
        )
        demographics = load_demographics(raw_path, raw_by_patient)

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(
                raw_df, patient_id, demographics[patient_id]
            )
            for patient_id, raw_df in raw_by_patient.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d DuBose 2022 patients", len(processed))
        return processed
