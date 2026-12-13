"""Tests for what DatasetRegistry.load_dataset computes and retains."""

from __future__ import annotations

import gc
import weakref

import pandas as pd
import pytest

from src.data.versioning import dataset_registry as registry_module
from src.data.versioning.dataset_registry import DatasetRegistry


class _FakeLoader:
    def __init__(self) -> None:
        self.processed_data = {"p1": pd.DataFrame({"bg_mM": [6.0]})}
        self.patient_demographics = pd.DataFrame({"sex": ["F"]}, index=["p1"])
        self.patient_attributes = pd.DataFrame({"field": []})
        self.dataset_info_calls = 0

    @property
    def dataset_info(self) -> dict[str, object]:
        self.dataset_info_calls += 1
        return {"num_patients": 1}


@pytest.fixture
def loaders(monkeypatch: pytest.MonkeyPatch) -> list[_FakeLoader]:
    created: list[_FakeLoader] = []

    def _get_loader(*args, **kwargs) -> _FakeLoader:
        created.append(_FakeLoader())
        return created[-1]

    monkeypatch.setattr(registry_module, "get_loader", _get_loader)
    return created


def test_load_dataset_skips_runtime_info_and_releases_loader(loaders) -> None:
    registry = DatasetRegistry()
    registry.load_dataset("demo")
    assert loaders[0].dataset_info_calls == 0

    loader_ref = weakref.ref(loaders.pop())
    gc.collect()
    assert loader_ref() is None  # processed data is not pinned by the registry

    demographics, _ = registry.get_patient_demographics("demo")
    assert demographics.loc["p1", "sex"] == "F"
    assert not loaders  # served from the retained tables, no reload


def test_load_dataset_can_capture_runtime_info(loaders) -> None:
    registry = DatasetRegistry()
    registry.load_dataset("demo", include_runtime_info=True)

    assert registry.get_dataset_runtime_info("demo") == {"num_patients": 1}
    assert len(loaders) == 1 and loaders[0].dataset_info_calls == 1


def test_default_reload_drops_stale_runtime_info(loaders) -> None:
    registry = DatasetRegistry()
    registry.load_dataset("demo", include_runtime_info=True)
    registry.load_dataset("demo")  # e.g. after the dataset was reprocessed

    registry.get_dataset_runtime_info("demo")
    assert len(loaders) == 3  # recomputed from a fresh load, not the old summary
    assert loaders[-1].dataset_info_calls == 1
