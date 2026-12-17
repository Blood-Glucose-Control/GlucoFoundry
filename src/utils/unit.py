# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Physical glucose conversions, independent of clinical label conventions."""

from typing import Any

# NIST glucose molar mass (180.1559 g/mol), adjusted for dL vs L.
MGDL_PER_MMOL = 18.01559
# Bump on any change to the conversion or stored precision.
GLUCOSE_CONVERSION_POLICY = "glucose-v1"


def mg_dl_to_mmol_l(values: Any) -> Any:
    """Convert glucose from mg/dL to mmol/L without rounding.

    Accepts scalars, numpy arrays, and pandas objects; the return type matches
    the input.
    """
    return values / MGDL_PER_MMOL


def mmol_l_to_mg_dl(values: Any) -> Any:
    """Convert glucose from mmol/L to mg/dL without rounding.

    Accepts scalars, numpy arrays, and pandas objects; the return type matches
    the input.
    """
    return values * MGDL_PER_MMOL
