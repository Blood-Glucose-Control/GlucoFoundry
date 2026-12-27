# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the ShanghaiT1DM dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import SHANGHAI_T1DM_CONFIG
from src.data.diabetes_datasets.shanghai_t1dm.shanghai_t1dm import (
    ShanghaiT1DMDataLoader,
)
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> ShanghaiT1DMDataLoader:
    return ShanghaiT1DMDataLoader(keep_columns=keep_columns, use_cached=use_cached)


register_dataset(
    DatasetSpec(
        name="shanghai_t1dm",
        config=SHANGHAI_T1DM_CONFIG,
        loader_factory=_build,
        patient_id_prefix="sho",
    )
)
