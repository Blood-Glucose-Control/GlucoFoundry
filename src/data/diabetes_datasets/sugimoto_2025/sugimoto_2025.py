# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the Sugimoto 2025 dataset (Communications Medicine)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import (
    CGM_FILENAME,
    load_raw_cgm,
    process_participant,
)

logger = logging.getLogger(__name__)


class Sugimoto2025DataLoader(DatasetBase):
    """Data loader for Sugimoto 2025: 72 h of CGM, without clock times.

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
        return "sugimoto_2025"

    @property
    def description(self) -> str:
        return (
            "Sugimoto et al. 2025, Communications Medicine (Kuroda lab): 64 adults "
            "without a previous diabetes diagnosis, Medtronic iPro every 5 minutes "
            "for 72 hours. The source has no dates, clock times or demographics."
        )

    def load_raw(self) -> dict[str, pd.Series]:
        """Return glucose (mg/dL) by minute offset per patient ID, downloading them if needed."""
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_cgm(raw_path / CGM_FILENAME)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        raw_by_patient = self.load_raw()
        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(glucose, patient_id)
            for patient_id, glucose in raw_by_patient.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d Sugimoto 2025 patients", len(processed))
        return processed
