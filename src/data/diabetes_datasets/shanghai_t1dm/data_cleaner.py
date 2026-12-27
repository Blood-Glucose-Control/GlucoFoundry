# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning for the ShanghaiT1DM dataset (Zhao et al. 2023).

ShanghaiT1DM and ShanghaiT2DM come in one archive with one table layout, so the
cleaning itself is in ``shanghai_archive/tables.py`` and both loaders use it.
This module says which part of the archive is ShanghaiT1DM.
"""

from ..shanghai_archive.tables import Cohort

#: The type 1 cohort: 16 period tables of 12 patients
COHORT = Cohort(
    dataset_name="shanghai_t1dm",
    folder="Shanghai_T1DM",
    summary_file="Shanghai_T1DM_Summary.xlsx",
    source_label="T1DM",
    diabetes_type="t1d",
)
