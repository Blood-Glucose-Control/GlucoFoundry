# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the DuBose 2022 dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import DUBOSE_2022_CONFIG
from src.data.diabetes_datasets.dubose_2022.dubose_2022 import DuBose2022DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> DuBose2022DataLoader:
    return DuBose2022DataLoader(keep_columns=keep_columns, use_cached=use_cached)


register_dataset(
    DatasetSpec(
        name="dubose_2022",
        config=DUBOSE_2022_CONFIG,
        loader_factory=_build,
        patient_id_prefix="dub",
    )
)
