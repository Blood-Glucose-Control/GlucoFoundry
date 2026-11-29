# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data loading module for accessing and processing various diabetes datasets.

This module provides a unified :func:`get_loader` factory that resolves a
dataset loader by name through the pluggable registry
(:mod:`src.data.loader_registry`). Each dataset registers itself from its
``diabetes_datasets/<name>/register.py`` module, so new datasets (including
private ones in downstream forks) become available without editing this file.
"""

from ..loader_registry import get_dataset_spec
from .dataset_base import DatasetBase


def get_loader(
    data_source_name: str = "aleppo_2017",
    keep_columns: list[str] | None = None,
    use_cached: bool = False,
    parallel: bool = True,
    max_workers: int = 14,
    load_all: bool = False,
) -> DatasetBase:
    """
    Factory function to create and return the appropriate data loader instance.

    The loader is resolved by name through the dataset registry. Each registered
    dataset provides a factory that builds a loader implementing the
    :class:`DatasetBase` interface, giving consistent data access across sources.

    Parameters:
        data_source_name (str): The name of the data source to load (e.g.
                               'aleppo_2017', 'lynch_2022', 'brown_2019',
                               'tamborlane_2008', 'metabonet', 'cgmacros',
                               'gluroo'). Default: 'aleppo_2017'
        keep_columns (list[str] | None): Specific columns to retain in the
                                       dataset. If None, all columns are loaded.
                                       Default: None
        use_cached (bool): Whether to use cached data if available. Default: False
        parallel (bool): Whether to process patients in parallel (when the
                         loader supports it). Default: True
        max_workers (int): Max worker processes for parallel loading. Default: 14
        load_all (bool): Load all available data (loader-specific). Default: False

    Returns:
        DatasetBase: A data loader instance implementing the DatasetBase interface.

    Raises:
        ValueError: If an unsupported data source name is provided.
    """
    spec = get_dataset_spec(data_source_name)
    return spec.loader_factory(
        keep_columns=keep_columns,
        use_cached=use_cached,
        parallel=parallel,
        max_workers=max_workers,
        load_all=load_all,
    )
