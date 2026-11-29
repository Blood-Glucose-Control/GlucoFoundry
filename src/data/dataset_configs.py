# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Dataset configurations for automatic data fetching and processing.

This module defines the built-in :class:`DatasetConfig` constants and exposes
the public lookup helpers. Dataset identity and loader wiring live in the
pluggable registry (:mod:`src.data.loader_registry`); the lookup functions here
delegate to it so downstream forks can register datasets without editing core.
"""

from typing import Dict

from .loader_registry import (
    DatasetSpec,
    get_dataset_config,
    list_available_datasets,
)
from .loader_registry import register_dataset as _register_dataset_spec
from .models import DatasetConfig, DatasetSourceType

__all__ = [
    "DatasetConfig",
    "DatasetSourceType",
    "GLUROO_CONFIG",
    "ALEPPO_2017_CONFIG",
    "BROWN_2019_CONFIG",
    "LYNCH_2022_CONFIG",
    "TAMBORLANE_2008_CONFIG",
    "METABONET_CONFIG",
    "CGMACROS_CONFIG",
    "get_dataset_config",
    "get_dataset_info",
    "list_available_datasets",
    "register_dataset",
]

# Configuration for the Gluroo dataset
GLUROO_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.LOCAL,
    required_files=["gluroo_cached.csv"],
    description="Gluroo diabetes dataset",
    citation="Gluroo Dataset",
    cache_path="gluroo",
    url="https://gluroo.com",  # Placeholder URL for local dataset
)


# Aleppo dataset
ALEPPO_2017_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="Aleppo dataset",
    citation="Aleppo et al. 2017",
    required_files=["Data Tables"],
    url="https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Aleppo-(2017)",
    cache_path="aleppo_2017",
)

# Configuration for the Brown 2019 DCLP3 dataset
# GlucoFoundry/cache/data/brown_2019/raw/DCLP3 Public Dataset - Release 3 - 2022-08-04
BROWN_2019_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="Brown 2019 DCLP3 - Closed-Loop Control vs Sensor-Augmented Pump therapy",
    citation="Brown et al. 2019, NEJM",
    required_files=["DCLP3 Public Dataset - Release 3 - 2022-08-04"],
    url="https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Brown-(2019)",
    cache_path="brown_2019",
)

# Lynch 2022 dataset
LYNCH_2022_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="Lynch 2022 IOBP2 RCT dataset",
    citation="Lynch et al. 2022",
    required_files=["IOBP2 RCT Public Dataset"],
    url="https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Lynch-2022",
    cache_path="lynch_2022",
)

# Configuration for the Tamborlane 2008 dataset
TAMBORLANE_2008_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="Tamborlane 2008 dataset",
    citation="Tamborlane et al. 2008",
    required_files=["JDRF Continuous Glucose Monitoring (JDRF CGM RCT)"],
    url="https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Tamborlane-(2008)",
    cache_path="tamborlane_2008",
)

# MetaboNet contest dataset
METABONET_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="MetaboNet contest dataset with pre-defined train/test splits",
    citation="MetaboNet Contest Dataset",
    required_files=[],
    url="https://metabo-net.org",
    cache_path="metabonet",
)

# Configuration for the CGMacros dataset
# GlucoFoundry/cache/data/cgmacros/raw/CGMacros
CGMACROS_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="CGMacros: CGM + Fitbit + macronutrient-annotated meals, 45 adults (normal/prediabetes/T2D)",
    citation="CGMacros v1.0.0 (PhysioNet), doi:10.13026/3z8q-x658",
    required_files=["CGMacros"],
    url="https://physionet.org/content/cgmacros/1.0.0/",
    cache_path="cgmacros",
)


def get_dataset_info(dataset_name: str) -> Dict[str, str]:
    """
    Get basic information about a dataset.

    Args:
        dataset_name (str): Name of the dataset

    Returns:
        Dict[str, str]: Dataset information (description, citation, url)

    Raises:
        ValueError: If dataset configuration is not found
    """
    config = get_dataset_config(dataset_name)
    return {
        "description": config.description,
        "citation": config.citation,
        "url": config.url,
    }


def _unsupported_loader(dataset_name: str):
    def _factory(**_kwargs: object):
        raise NotImplementedError(
            f"No loader registered for dataset {dataset_name!r}; "
            "register one via a diabetes_datasets/<name>/register.py module."
        )

    return _factory


def register_dataset(dataset_name: str, dataset_config: DatasetConfig) -> None:
    """Register a config-only dataset spec. Intended for tests.

    Production datasets register themselves through their
    ``diabetes_datasets/<name>/register.py`` modules. This helper injects only a
    config (no loader factory), so the injected dataset supports config lookups
    (:func:`get_dataset_config`) but not :func:`get_loader`.
    """
    _register_dataset_spec(
        DatasetSpec(
            name=dataset_name,
            config=dataset_config,
            loader_factory=_unsupported_loader(dataset_name),
        ),
        overwrite=True,
    )
