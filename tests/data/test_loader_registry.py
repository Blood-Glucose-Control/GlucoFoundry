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
    "big_ideas",
    "brown_2019",
    "but_cgm",
    "cgmacros",
    "colas_2019",
    "hall_2018",
    "lynch_2022",
    "metabonet",
    "shah_2019",
    "shanghai_t1dm",
    "shanghai_t2dm",
    "sugimoto_2025",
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


def _spec(name: str, prefix: str | None) -> DatasetSpec:
    return DatasetSpec(
        name=name,
        config=_make_config(),
        loader_factory=_noop_factory,
        patient_id_prefix=prefix,
    )


@pytest.fixture
def clean_registry():
    """Start from the built-in registry and drop test datasets afterwards."""
    reset_registry()
    yield
    reset_registry()


def test_patient_id_prefix_is_optional():
    spec = DatasetSpec(
        name="no_prefix_ds", config=_make_config(), loader_factory=_noop_factory
    )
    assert spec.patient_id_prefix is None


@pytest.mark.parametrize(
    "prefix", ["", "ab", "abcd", "ABC", "a1c", "ab\n", "abc\n", 123]
)
def test_malformed_patient_id_prefix_is_rejected(prefix: Any):
    with pytest.raises(ValueError, match="3 lowercase letters"):
        _spec("bad_prefix_ds", prefix)


@pytest.mark.parametrize("overwrite", [False, True])
def test_duplicate_patient_id_prefix_is_rejected(clean_registry, overwrite: bool):
    register_dataset(_spec("first_ds", "zzz"))

    with pytest.raises(ValueError, match="'zzz' is already used by 'first_ds'"):
        register_dataset(_spec("second_ds", "zzz"), overwrite=overwrite)

    assert "second_ds" not in list_available_datasets()


def test_overwriting_a_dataset_may_keep_its_prefix(clean_registry):
    register_dataset(_spec("same_ds", "zzz"))
    replacement = _spec("same_ds", "zzz")

    register_dataset(replacement, overwrite=True)

    assert get_dataset_spec("same_ds") is replacement


def test_datasets_without_a_prefix_do_not_conflict(clean_registry):
    register_dataset(_spec("first_ds", None))
    register_dataset(_spec("second_ds", None))

    assert {"first_ds", "second_ds"} <= set(list_available_datasets())
