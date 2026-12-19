# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Lynch 2022 (IOBP2 RCT) dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import LYNCH_2022_CONFIG
from src.data.diabetes_datasets.lynch_2022.lynch_2022 import Lynch2022DataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Lynch2022DataLoader:
    return Lynch2022DataLoader(
        keep_columns=keep_columns,
        use_cached=use_cached,
        parallel=parallel,
        max_workers=max_workers,
    )


register_dataset(
    DatasetSpec(
        name="lynch_2022",
        config=LYNCH_2022_CONFIG,
        loader_factory=_build,
        patient_id_prefix="lyn",
    )
)
