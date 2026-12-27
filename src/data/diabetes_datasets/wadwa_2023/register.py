# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Wadwa 2023 (PEDAP) dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import WADWA_2023_CONFIG
from src.data.diabetes_datasets.wadwa_2023.wadwa_2023 import Wadwa2023DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Wadwa2023DataLoader:
    return Wadwa2023DataLoader(keep_columns=keep_columns, use_cached=use_cached)


register_dataset(
    DatasetSpec(
        name="wadwa_2023",
        config=WADWA_2023_CONFIG,
        loader_factory=_build,
        patient_id_prefix="wad",
    )
)
