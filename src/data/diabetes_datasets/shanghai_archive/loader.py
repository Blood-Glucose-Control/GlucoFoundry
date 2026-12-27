# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Loader steps shared by the ShanghaiT1DM and ShanghaiT2DM loaders."""

import logging
from typing import ClassVar

from ...cache_manager import get_cache_manager
from ...dataset_configs import DatasetConfig, get_dataset_config
from ..dataset_base import DatasetBase, ProcessedPatientDataFrames
from .tables import Cohort, RawPeriod, load_raw_periods, process_patient

logger = logging.getLogger(__name__)


class ShanghaiArchiveLoader(DatasetBase):
    """Loads one cohort of the archive. A subclass names the cohort.

    The cohorts are small, so patients are processed sequentially.

    Attributes:
        COHORT: The cohort this loader returns.
        keep_columns: Specific columns to load from the dataset.
        use_cached: Whether to use cached processed data if available.
    """

    COHORT: ClassVar[Cohort]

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
        return self.COHORT.dataset_name

    def load_raw(self) -> dict[str, list[RawPeriod]]:
        """Return each patient's period tables, with their summary rows.

        Raises an error with the download instructions if ``raw/`` is empty, and
        one that names the missing folder if the archive is not unzipped there.
        """
        raw_path = self.cache_manager.ensure_raw_data(
            self.dataset_name, self.dataset_config
        )
        return load_raw_periods(raw_path, self.COHORT)

    def _process_and_cache_data(self) -> ProcessedPatientDataFrames:
        # The source files are fixed, so a failure is a bug: stop, don't drop anyone
        processed: ProcessedPatientDataFrames = {
            patient_id: process_patient(patient_id, periods, self.COHORT)
            for patient_id, periods in self.load_raw().items()
        }
        self.processed_data = processed
        self.cache_manager.save_full_processed_data(self.dataset_name, processed)
        logger.info(
            "Processed and cached %d %s patients", len(processed), self.COHORT.folder
        )
        return processed
