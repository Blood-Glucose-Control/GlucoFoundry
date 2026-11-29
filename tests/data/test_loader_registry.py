# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pluggable dataset loader registry."""

from typing import Any

import pytest

from src.data.loader_registry import (
    DatasetSpec,
    discover_datasets,
    get_dataset_config,
    get_dataset_spec,
    list_available_datasets,
    register_dataset,
    reset_registry,
)
from src.data.models import DatasetConfig, DatasetSourceType

BUILTIN_DATASETS = {
    "aleppo_2017",
    "brown_2019",
    "cgmacros",
    "gluroo",
    "lynch_2022",
    "metabonet",
    "tamborlane_2008",
}


def _make_config() -> DatasetConfig:
    return DatasetConfig(
        source=DatasetSourceType.LOCAL,
        required_files=[],
        description="example dataset",
        citation="example citation",
        url="https://example.com",
        cache_path="example",
    )


def _noop_factory(**_kwargs: Any) -> Any:
    raise NotImplementedError


def test_register_and_resolve_spec():
    config = _make_config()
    spec = DatasetSpec(name="example_ds", config=config, loader_factory=_noop_factory)
    register_dataset(spec, overwrite=True)

    assert get_dataset_spec("example_ds") is spec
    assert get_dataset_config("example_ds") is config
    assert "example_ds" in list_available_datasets()


def test_get_dataset_spec_unknown_raises():
    with pytest.raises(ValueError, match="Configuration not found"):
        get_dataset_spec("definitely_not_registered")


def test_register_conflict_requires_overwrite():
    config = _make_config()
    first = DatasetSpec(name="conflict_ds", config=config, loader_factory=_noop_factory)
    second = DatasetSpec(
        name="conflict_ds", config=config, loader_factory=_noop_factory
    )
    register_dataset(first, overwrite=True)

    with pytest.raises(ValueError, match="already registered"):
        register_dataset(second)

    register_dataset(second, overwrite=True)
    assert get_dataset_spec("conflict_ds") is second


def test_discovery_registers_all_builtins():
    reset_registry()
    discover_datasets(force=True)

    assert BUILTIN_DATASETS <= set(list_available_datasets())


def test_get_loader_returns_concrete_builtin_loader(monkeypatch: pytest.MonkeyPatch):
    reset_registry()
    from src.data.diabetes_datasets.aleppo_2017.aleppo_2017 import (
        Aleppo2017DataLoader,
    )
    from src.data.diabetes_datasets.data_loader import get_loader

    # Avoid eager, heavy data processing in the real loader's __init__.
    monkeypatch.setattr(Aleppo2017DataLoader, "load_data", lambda self: None)

    loader = get_loader("aleppo_2017")

    assert isinstance(loader, Aleppo2017DataLoader)
    assert loader.dataset_name == "aleppo_2017"
