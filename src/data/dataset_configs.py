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

from .download_checksums import BIG_IDEAS_SHA256, BUT_CGM_SHA256
from .loader_registry import (
    DatasetSpec,
    get_dataset_config,
    list_available_datasets,
)
from .loader_registry import register_dataset as _register_dataset_spec
from .models import DatasetConfig, DatasetSourceType, RemoteFile

__all__ = [
    "DatasetConfig",
    "DatasetSourceType",
    "ALEPPO_2017_CONFIG",
    "BROWN_2019_CONFIG",
    "LYNCH_2022_CONFIG",
    "TAMBORLANE_2008_CONFIG",
    "METABONET_CONFIG",
    "CGMACROS_CONFIG",
    "HALL_2018_CONFIG",
    "BIG_IDEAS_CONFIG",
    "BUT_CGM_CONFIG",
    "COLAS_2019_CONFIG",
    "SUGIMOTO_2025_CONFIG",
    "SHAH_2019_CONFIG",
    "SHANGHAI_T1DM_CONFIG",
    "SHANGHAI_T2DM_CONFIG",
    "get_dataset_config",
    "get_dataset_info",
    "list_available_datasets",
    "register_dataset",
]


def _physionet_files(project: str, checksums: dict[str, str]) -> list[RemoteFile]:
    """Files of an open-access PhysioNet project (``<name>/<version>``)."""
    return [
        RemoteFile(
            url=f"https://physionet.org/files/{project}/{path}",
            sha256=sha256,
            path=path,
        )
        for path, sha256 in checksums.items()
    ]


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
    url="https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Lynch-(2022)",
    cache_path="lynch_2022",
)

# Configuration for the Tamborlane 2008 dataset
TAMBORLANE_2008_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="Tamborlane 2008 dataset",
    citation="Tamborlane et al. 2008",
    required_files=["RT-CGM Randomized Clinical Trial"],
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
    citation="Das et al. 2025, Sci Data, doi:10.1038/s41597-025-05851-7; data: CGMacros v1.0.0 (PhysioNet), doi:10.13026/3z8q-x658",
    required_files=["CGMacros", "CGMacros/bio.csv"],
    url="https://physionet.org/content/cgmacros/1.0.0/",
    cache_path="cgmacros",
)

# Hall 2018 "Glucotypes" dataset
HALL_2018_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.URL,
    description="Hall 2018 (Glucotypes): CGM from 57 adults without a prior diabetes diagnosis, with screening labels",
    citation="Hall et al. 2018, PLoS Biol 16(7): e2005143, doi:10.1371/journal.pbio.2005143",
    downloads=[
        RemoteFile(
            url="https://doi.org/10.1371/journal.pbio.2005143.s010",
            sha256="47e837a8622dd5763106de943a7849e265ce9f9ab3d0ac1970b5d4166a85f484",
            path="pbio.2005143.s010.tsv.gz",
        ),
        RemoteFile(
            url="https://doi.org/10.1371/journal.pbio.2005143.s014",
            sha256="fa1a43cc870bc4bc98f6af47b5e59e1168d77ec9664a3187cad2b9e623911ad6",
            path="pbio.2005143.s014.db",
        ),
    ],
    url="https://doi.org/10.1371/journal.pbio.2005143",
    cache_path="hall_2018",
)

# BIG IDEAs Lab glycemic variability dataset (CGM and food logs only)
BIG_IDEAS_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.URL,
    description="BIG IDEAs: CGM and food logs from 14 of 16 adults with HbA1c 5.2-6.4% (015 and 016 excluded)",
    citation="Cho et al., BIG IDEAs Lab Glycemic Variability and Wearable Device Data v1.1.3 (PhysioNet), doi:10.13026/aw6y-fc44",
    downloads=_physionet_files("big-ideas-glycemic-wearable/1.1.3", BIG_IDEAS_SHA256),
    url="https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/",
    cache_path="big_ideas",
)

# Brno University of Technology CGM database (CGM and participant info only)
BUT_CGM_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.URL,
    description="BUT CGM: CGM from 58 healthy adults (63 recordings)",
    citation="Šaclová et al., BUT CGM v1.0.0 (PhysioNet), doi:10.13026/hv8f-3w60",
    downloads=_physionet_files("but-cgm/1.0.0", BUT_CGM_SHA256),
    url="https://physionet.org/content/but-cgm/1.0.0/",
    cache_path="but_cgm",
)

# Colás 2019 dataset
COLAS_2019_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.URL,
    description="Colás 2019: 24-48 h of CGM from 208 hypertensive outpatients without a diabetes diagnosis",
    citation="Colás et al. 2019, PLoS ONE 14(12): e0225817, doi:10.1371/journal.pone.0225817",
    downloads=[
        RemoteFile(
            url="https://doi.org/10.1371/journal.pone.0225817.s001",
            sha256="4a40842cfc44473e54f05ece12b970f4c85e41e7ec11df0b1b943ac84eb2611b",
            path="S1",
            archive=True,
        ),
    ],
    url="https://doi.org/10.1371/journal.pone.0225817",
    cache_path="colas_2019",
)

# Sugimoto 2025 dataset (Kuroda lab)
SUGIMOTO_2025_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.URL,
    description="Sugimoto 2025: 72 h of CGM from 64 adults without a previous diabetes diagnosis",
    citation="Sugimoto et al. 2025, Commun Med 5, 103, doi:10.1038/s43856-025-00819-5; data: doi:10.5281/zenodo.15067145",
    downloads=[
        RemoteFile(
            url="https://zenodo.org/api/records/15067145/files/CGM_data.csv/content",
            sha256="3d84b3fc9ca7cf9dfc39866d5c9dc9b0fa5cd6703e176ee7c9df8d32b73aef7d",
            path="CGM_data.csv",
        ),
    ],
    url="https://zenodo.org/records/15067145",
    cache_path="sugimoto_2025",
)

# Shah 2019 dataset (CGMND). The Jaeb Center releases it only through a form.
SHAH_2019_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="Shah 2019 (CGMND): up to 10 days of blinded Dexcom G6 CGM from healthy children and adults without diabetes",
    citation="Shah et al. 2019, J Clin Endocrinol Metab 104(10): 4356-4364, doi:10.1210/jc.2018-02763",
    required_files=[
        "NonDiabDeviceCGM.csv",
        "NonDiabPtRoster.csv",
        "NonDiabScreening.csv",
        "NonDiabSampleResults.csv",
    ],
    url="https://public.jaeb.org/dataset/559",
    cache_path="shah_2019",
)

# The figshare record that holds ShanghaiT1DM and ShanghaiT2DM in one data.zip
_SHANGHAI_ARCHIVE_URL = (
    "https://figshare.com/articles/dataset/"
    "Diabetes_Datasets-ShanghaiT1DM_and_ShanghaiT2DM/20444397"
)

# The two datasets of the archive, one loader each. figshare gives no download a
# script can rely on, and the archive's top folder is named differently by each
# unzip tool, so no file is listed: a loader finds its folder wherever it is
# under raw/.
SHANGHAI_T1DM_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="ShanghaiT1DM: up to 14 days of FreeStyle Libre H CGM per recording period from 12 adults with type 1 diabetes, with meal times and insulin doses",
    citation="Zhao et al. 2023, Sci Data 10, 35, doi:10.1038/s41597-023-01940-7; data: doi:10.6084/m9.figshare.20444397.v3",
    url=_SHANGHAI_ARCHIVE_URL,
    cache_path="shanghai_t1dm",
)

SHANGHAI_T2DM_CONFIG: DatasetConfig = DatasetConfig(
    source=DatasetSourceType.MANUAL,
    description="ShanghaiT2DM: up to 14 days of FreeStyle Libre H CGM per recording period from 100 adults with type 2 diabetes, with meal times and insulin doses",
    citation="Zhao et al. 2023, Sci Data 10, 35, doi:10.1038/s41597-023-01940-7; data: doi:10.6084/m9.figshare.20444397.v3",
    url=_SHANGHAI_ARCHIVE_URL,
    cache_path="shanghai_t2dm",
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
