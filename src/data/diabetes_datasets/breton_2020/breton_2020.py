# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the Breton 2020 dataset (DCLP5, Jaeb Center)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import load_raw_tables, process_participant, split_by_participant

logger = logging.getLogger(__name__)


class Breton2020DataLoader(DatasetBase):
    """Data loader for Breton 2020: closed-loop insulin delivery at ages 6 to 13.

    Participants are processed one after another, which takes a few minutes.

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
        return "breton_2020"

    @property
    def description(self) -> str:
        return (
            "Breton et al. 2020, N Engl J Med (DCLP5): 101 children aged 6 to 13 "
            "with type 1 diabetes, randomised to a Tandem t:slim X2 pump with "
            "Control-IQ or to sensor-augmented pump therapy for 16 weeks, then all "
            "offered the closed-loop pump for 12 weeks. Dexcom G6 every 5 minutes "
            "and pump insulin. No carbohydrates."
        )

    def load_raw(self) -> dict[str, pd.DataFrame]:
        """Return the raw tables the loader reads.

        Raises an error with the download instructions if a required file is
        missing: the Jaeb Center releases the files only through its form.
        """
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_tables(raw_path)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        participants = split_by_participant(self.load_raw())
        if not participants:
            raise ValueError("The roster is empty")

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(tables, patient_id)
            for patient_id, tables in participants.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d Breton 2020 patients", len(processed))
        return processed
