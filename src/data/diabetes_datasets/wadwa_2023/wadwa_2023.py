# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the Wadwa 2023 dataset (PEDAP, Jaeb Center)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import (
    check_release,
    load_raw_tables,
    process_participant,
    split_by_participant,
)

logger = logging.getLogger(__name__)


class Wadwa2023DataLoader(DatasetBase):
    """Data loader for Wadwa 2023: closed-loop insulin delivery at ages 2 to 5.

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
        return "wadwa_2023"

    @property
    def description(self) -> str:
        return (
            "Wadwa et al. 2023, N Engl J Med (PEDAP): 102 children aged 2 to 5 "
            "with type 1 diabetes, randomised to a Tandem t:slim X2 pump with "
            "Control-IQ or to standard care for 13 weeks, then all offered the "
            "closed-loop pump. Dexcom G6 every 5 minutes; insulin and "
            "carbohydrates from the study pump."
        )

    def load_raw(self) -> dict[str, pd.DataFrame]:
        """Return the raw tables the loader reads, for the randomised participants.

        Raises an error with the download instructions if a required file is
        missing: the Jaeb Center releases the files only through its form.
        """
        check_release(
            self.cache_manager.get_absolute_path_by_type(self.dataset_name, "raw")
        )
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_tables(raw_path)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        participants = split_by_participant(self.load_raw())
        if not participants:
            raise ValueError("The roster has no randomised participant")

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(tables, patient_id)
            for patient_id, tables in participants.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d Wadwa 2023 patients", len(processed))
        return processed
