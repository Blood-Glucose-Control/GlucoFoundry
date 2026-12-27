# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Patient ID formatting utilities for standardized patient identification across datasets.

All patient IDs follow the format: {3-letter-prefix}_{numeric_id}
Examples: ale_140, bro_164, tam_50, lyn_270, bri_12345

This ensures consistent string-type patient identifiers across all datasets,
avoiding issues with int64 or mixed-type patient numbers.

Each dataset declares its prefix as ``patient_id_prefix`` on the ``DatasetSpec``
in its own ``register.py``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional, Union

from ..loader_registry import get_dataset_spec, list_available_datasets

if TYPE_CHECKING:
    import pandas as pd


def format_patient_id(dataset_name: str, raw_id: Union[int, str, float]) -> str:
    """Create standardized patient ID with prefix_### format.

    Args:
        dataset_name: Name of a registered dataset that declares a patient_id_prefix.
        raw_id: Raw patient identifier (int, float, or string).
            Floats are converted to int. Strings are cleaned of non-numeric chars
            except for existing prefixes which are stripped.

    Returns:
        Formatted patient ID string like "ale_140" or "bro_92".

    Raises:
        ValueError: If the dataset is not registered or declares no prefix, or if
            raw_id cannot be parsed.

    Examples:
        >>> format_patient_id("aleppo_2017", 140)
        'ale_140'
        >>> format_patient_id("aleppo_2017", "p140")  # Strip existing 'p' prefix
        'ale_140'
        >>> format_patient_id("brown_2019", 92.0)
        'bro_92'
        >>> format_patient_id("lynch_2022", "lynch_270")  # Strip existing prefix
        'lyn_270'
    """
    prefix = get_prefix_for_dataset(dataset_name)

    # Handle float inputs by converting to int first
    if isinstance(raw_id, float):
        raw_id = int(raw_id)

    # Convert to string for processing
    raw_str = str(raw_id)

    # Handle string representations of floats like "2.0" -> "2"
    # Try to convert to float then int if it looks like a number
    if "." in raw_str:
        try:
            raw_str = str(int(float(raw_str)))
        except ValueError:
            pass  # Not a valid float, continue with string processing

    # Strip existing prefixes (p###, lynch_###, etc.)
    # Match common prefix patterns and extract the numeric part
    numeric_match = re.search(r"(\d+)$", raw_str)
    if numeric_match:
        numeric_id = numeric_match.group(1)
    else:
        # If no numeric suffix found, try to use the whole thing as-is
        # This handles edge cases like purely numeric strings
        cleaned = re.sub(r"[^\d]", "", raw_str)
        if cleaned:
            numeric_id = cleaned
        else:
            raise ValueError(
                f"Cannot extract numeric ID from raw_id '{raw_id}' for dataset '{dataset_name}'"
            )

    # Remove leading zeros but keep at least one digit
    numeric_id = str(int(numeric_id))

    return f"{prefix}_{numeric_id}"


def get_prefix_for_dataset(dataset_name: str) -> str:
    """Get the 3-letter prefix for a dataset.

    Args:
        dataset_name: Name of the dataset.

    Returns:
        The 3-letter prefix string.

    Raises:
        ValueError: If the dataset is not registered or declares no prefix.
    """
    try:
        prefix = get_dataset_spec(dataset_name).patient_id_prefix
    except ValueError:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Valid datasets: {list_available_datasets()}"
        ) from None
    if prefix is None:
        raise ValueError(
            f"Dataset '{dataset_name}' does not declare a patient_id_prefix "
            "in its register.py"
        )
    return prefix


def get_patient_column(df) -> str:
    """Determine the patient identifier column name in a DataFrame.

    Different datasets may use different column names for patient identifiers.
    This function detects the appropriate column name.

    Args:
        df: DataFrame containing patient data (pandas DataFrame)

    Returns:
        Name of the patient column ('patient_id')

    Raises:
        ValueError: If the expected column is not found
    """
    if "patient_id" in df.columns:
        return "patient_id"
    else:
        raise ValueError(
            f"Expected patient column 'patient_id' not found. "
            f"Available columns: {list(df.columns)}"
        )


def limit_patients(df: "pd.DataFrame", limit: Optional[int]) -> "pd.DataFrame":
    """Keep every row of the first *limit* patients, in order of appearance.

    For smoke runs. ``None`` keeps all patients.
    """
    if limit is None:
        return df
    ids = df[get_patient_column(df)]
    return df[ids.isin(ids.dropna().unique()[:limit])]
