# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Hall 2018 dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import HALL_2018_CONFIG
from src.data.diabetes_datasets.hall_2018.hall_2018 import Hall2018DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Hall2018DataLoader:
    return Hall2018DataLoader(keep_columns=keep_columns, use_cached=use_cached)


register_dataset(
    DatasetSpec(
        name="hall_2018",
        config=HALL_2018_CONFIG,
        loader_factory=_build,
        patient_id_prefix="hal",
    )
)
