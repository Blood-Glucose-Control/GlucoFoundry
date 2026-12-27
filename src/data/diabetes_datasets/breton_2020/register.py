# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Breton 2020 (DCLP5) dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import BRETON_2020_CONFIG
from src.data.diabetes_datasets.breton_2020.breton_2020 import Breton2020DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Breton2020DataLoader:
    return Breton2020DataLoader(keep_columns=keep_columns, use_cached=use_cached)


register_dataset(
    DatasetSpec(
        name="breton_2020",
        config=BRETON_2020_CONFIG,
        loader_factory=_build,
        patient_id_prefix="bre",
    )
)
