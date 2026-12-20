# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Colás 2019 dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import COLAS_2019_CONFIG
from src.data.diabetes_datasets.colas_2019.colas_2019 import Colas2019DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Colas2019DataLoader:
    return Colas2019DataLoader(keep_columns=keep_columns, use_cached=use_cached)


register_dataset(
    DatasetSpec(
        name="colas_2019",
        config=COLAS_2019_CONFIG,
        loader_factory=_build,
        patient_id_prefix="col",
    )
)
