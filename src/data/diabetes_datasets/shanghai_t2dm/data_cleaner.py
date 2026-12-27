# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning for the ShanghaiT2DM dataset (Zhao et al. 2023).

ShanghaiT2DM and ShanghaiT1DM come in one archive with one table layout, so the
cleaning itself is in ``shanghai_archive/tables.py`` and both loaders use it.
This module says which part of the archive is ShanghaiT2DM.
"""

from ..shanghai_archive.tables import Cohort

#: The type 2 cohort: 109 period tables of 100 patients
COHORT = Cohort(
    dataset_name="shanghai_t2dm",
    folder="Shanghai_T2DM",
    summary_file="Shanghai_T2DM_Summary.xlsx",
    source_label="T2DM",
    diabetes_type="t2d",
)
