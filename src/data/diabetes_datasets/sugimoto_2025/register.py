# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Sugimoto 2025 dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import SUGIMOTO_2025_CONFIG
from src.data.diabetes_datasets.sugimoto_2025.sugimoto_2025 import (
    Sugimoto2025DataLoader,
)
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Sugimoto2025DataLoader:
    return Sugimoto2025DataLoader(keep_columns=keep_columns, use_cached=use_cached)


register_dataset(
    DatasetSpec(
        name="sugimoto_2025",
        config=SUGIMOTO_2025_CONFIG,
        loader_factory=_build,
        patient_id_prefix="sug",
    )
)
