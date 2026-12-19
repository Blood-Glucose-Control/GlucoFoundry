# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Aleppo 2017 dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import ALEPPO_2017_CONFIG
from src.data.diabetes_datasets.aleppo_2017.aleppo_2017 import Aleppo2017DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Aleppo2017DataLoader:
    return Aleppo2017DataLoader(
        keep_columns=keep_columns,
        use_cached=use_cached,
        parallel=parallel,
        max_workers=max_workers,
    )


register_dataset(
    DatasetSpec(
        name="aleppo_2017",
        config=ALEPPO_2017_CONFIG,
        loader_factory=_build,
        patient_id_prefix="ale",
    )
)
