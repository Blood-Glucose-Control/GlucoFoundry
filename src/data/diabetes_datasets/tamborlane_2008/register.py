# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Tamborlane 2008 (JDRF CGM RCT) dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import TAMBORLANE_2008_CONFIG
from src.data.diabetes_datasets.tamborlane_2008.tamborlane_2008 import (
    Tamborlane2008DataLoader,
)
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> Tamborlane2008DataLoader:
    return Tamborlane2008DataLoader(
        keep_columns=keep_columns,
        use_cached=use_cached,
        parallel=parallel,
        max_workers=max_workers,
        extract_features=True,
    )


register_dataset(
    DatasetSpec(
        name="tamborlane_2008",
        config=TAMBORLANE_2008_CONFIG,
        loader_factory=_build,
        patient_id_prefix="tam",
    )
)
