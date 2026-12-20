# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the Colás 2019 dataset (PLOS ONE)."""

import logging

import pandas as pd

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .data_cleaner import (
    CLINICAL_FILENAME,
    RAW_SUBDIR,
    load_clinical_data,
    load_raw_cgm,
    process_participant,
)

logger = logging.getLogger(__name__)


class Colas2019DataLoader(DatasetBase):
    """Data loader for Colás 2019: short CGM recordings and clinical data.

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
        return "colas_2019"

    @property
    def description(self) -> str:
        return (
            "Colás et al. 2019, PLOS ONE: 208 outpatients with hypertension and no "
            "prior diabetes diagnosis, Medtronic iPro every 5 minutes for 24-48 "
            "hours. 17 were diagnosed with type 2 diabetes during follow-up."
        )

    def load_raw(self) -> dict[str, pd.DataFrame]:
        """Return the raw CGM rows per patient ID, downloading them if needed."""
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_cgm(raw_path / RAW_SUBDIR)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        raw_by_patient = self.load_raw()
        raw_path = self.cache_manager.get_absolute_path_by_type(
            self.dataset_name, "raw"
        )
        clinical = load_clinical_data(raw_path / RAW_SUBDIR / CLINICAL_FILENAME)

        # Clinical rows are matched by position, so a missing file would shift them
        if set(raw_by_patient) != set(clinical):
            raise ValueError(
                f"{len(raw_by_patient)} case files but {len(clinical)} clinical rows"
            )

        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_participant(raw_df, patient_id, clinical[patient_id])
            for patient_id, raw_df in raw_by_patient.items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info("Processed and cached %d Colás 2019 patients", len(processed))
        return processed
