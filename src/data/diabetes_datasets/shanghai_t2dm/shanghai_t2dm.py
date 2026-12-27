# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""DataLoader for the ShanghaiT2DM dataset (Zhao et al. 2023, figshare)."""

from ..shanghai_archive.loader import ShanghaiArchiveLoader
from .data_cleaner import COHORT


class ShanghaiT2DMDataLoader(ShanghaiArchiveLoader):
    """Data loader for ShanghaiT2DM: adults with type 2 diabetes in Shanghai.

    It returns the type 2 cohort only. The same archive holds ShanghaiT1DM,
    which has its own loader.
    """

    COHORT = COHORT

    @property
    def description(self) -> str:
        return (
            "ShanghaiT2DM (Zhao et al. 2023, Sci Data): 100 adults with type 2 "
            "diabetes in two Shanghai hospitals, FreeStyle Libre H every 15 "
            "minutes for up to 14 days per recording period, with meal times "
            "and insulin doses."
        )
