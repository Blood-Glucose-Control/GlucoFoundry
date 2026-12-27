# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the ShanghaiT1DM dataset (Zhao et al. 2023, figshare)."""

from ..shanghai_archive.loader import ShanghaiArchiveLoader
from .data_cleaner import COHORT


class ShanghaiT1DMDataLoader(ShanghaiArchiveLoader):
    """Data loader for ShanghaiT1DM: adults with type 1 diabetes in Shanghai.

    It returns the type 1 cohort only. The same archive holds ShanghaiT2DM,
    which has its own loader.
    """

    COHORT = COHORT

    @property
    def description(self) -> str:
        return (
            "ShanghaiT1DM (Zhao et al. 2023, Sci Data): 12 adults with type 1 "
            "diabetes in two Shanghai hospitals, FreeStyle Libre H every 15 "
            "minutes for up to 14 days per recording period, with meal times "
            "and insulin doses."
        )
