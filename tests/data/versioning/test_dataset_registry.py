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


def test_load_training_data_only_never_builds_the_holdout(monkeypatch) -> None:
    from src.data.versioning.holdout_config import (
        HoldoutConfig,
        HoldoutType,
        PatientHoldoutConfig,
        TemporalHoldoutConfig,
    )

    data = {
        p: pd.DataFrame(
            {"patient_id": p, "bg_mM": [float(i) for i in range(8)]},
            index=pd.date_range("2024-01-01", periods=8, freq="5min", name="datetime"),
        )
        for p in ["p0", "p1", "p2"]
    }
    config = HoldoutConfig(
        dataset_name="demo",
        holdout_type=HoldoutType.HYBRID,
        temporal_config=TemporalHoldoutConfig(
            holdout_percentage=0.25, min_train_samples=2, min_holdout_samples=1
        ),
        patient_config=PatientHoldoutConfig(
            holdout_patients=["p2"], min_train_patients=1, min_holdout_patients=1
        ),
    )
    registry = DatasetRegistry()
    monkeypatch.setattr(
        registry,
        "load_dataset",
        lambda name, **kw: {k: v.copy() for k, v in data.items()},
    )
    monkeypatch.setattr(registry, "get_holdout_config", lambda name: config)
    expected, _ = registry.load_dataset_with_split("demo")

    def no_holdout(*args, **kwargs):
        raise AssertionError("the holdout frame must not be built or validated")

    monkeypatch.setattr(registry_module.HoldoutManager, "validate_split", no_holdout)
    train = registry.load_training_data_only("demo")

    pd.testing.assert_frame_equal(train, expected)
    assert set(train["patient_id"]) == {"p0", "p1"}
