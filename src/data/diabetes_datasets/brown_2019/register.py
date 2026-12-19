# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Brown 2019 (DCLP3) dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import BROWN_2019_CONFIG
from src.data.diabetes_datasets.brown_2019.brown_2019 import Brown2019DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Brown2019DataLoader:
    return Brown2019DataLoader(
        keep_columns=keep_columns,
        use_cached=use_cached,
        parallel=parallel,
        max_workers=max_workers,
    )


register_dataset(
    DatasetSpec(
        name="brown_2019",
        config=BROWN_2019_CONFIG,
        loader_factory=_build,
        patient_id_prefix="bro",
    )
)
