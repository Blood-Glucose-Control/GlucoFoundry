# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the MetaboNet contest dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import METABONET_CONFIG
from src.data.diabetes_datasets.metabonet.metabonet import MetabonetDataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> MetabonetDataLoader:
    return MetabonetDataLoader(
        keep_columns=keep_columns,
        use_cached=use_cached,
        parallel=parallel,
        max_workers=max_workers,
        load_all=load_all,
    )


register_dataset(
    DatasetSpec(
        name="metabonet",
        config=METABONET_CONFIG,
        loader_factory=_build,
    )
)
