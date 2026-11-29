# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the Gluroo dataset.

Auto-discovered by the dataset loader registry
(``src/data/loader_registry.py``). The core resolves this dataset by name and
never imports the package directly.
"""

from src.data.dataset_configs import GLUROO_CONFIG
from src.data.diabetes_datasets.gluroo.gluroo import GlurooDataLoader
from src.data.loader_registry import DatasetSpec, register_dataset


def _build(
    *,
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> GlurooDataLoader:
    return GlurooDataLoader(
        keep_columns=keep_columns,
        use_cached=use_cached,
        max_workers=max_workers,
        load_all=load_all,
    )


register_dataset(
    DatasetSpec(
        name="gluroo",
        config=GLUROO_CONFIG,
        loader_factory=_build,
    )
)
