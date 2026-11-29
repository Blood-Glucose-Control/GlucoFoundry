# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``get_loader`` factory wiring through the dataset registry.

These exercise the per-dataset ``register.py`` factories: ``get_loader``
resolves a :class:`DatasetSpec` from the registry and calls its
``loader_factory`` with the standard keyword set. We patch each loader's
``__init__`` to capture the kwargs the factory forwards without doing any real
data processing.
"""

from typing import Any

import pytest

from src.data.diabetes_datasets.data_loader import get_loader
from src.data.diabetes_datasets.gluroo.gluroo import GlurooDataLoader
from src.data.diabetes_datasets.metabonet.metabonet import MetabonetDataLoader


def test_get_loader_forwards_kwargs_to_gluroo(monkeypatch: pytest.MonkeyPatch):
    captured_kwargs: dict[str, Any] = {}

    def fake_init(self: GlurooDataLoader, **kwargs: Any) -> None:
        captured_kwargs.update(kwargs)

    monkeypatch.setattr(GlurooDataLoader, "__init__", fake_init)

    loader = get_loader(
        data_source_name="gluroo",
        keep_columns=["bg_mM"],
        use_cached=False,
        max_workers=3,
        load_all=True,
    )

    assert isinstance(loader, GlurooDataLoader)
    assert captured_kwargs["keep_columns"] == ["bg_mM"]
    assert captured_kwargs["use_cached"] is False
    assert captured_kwargs["max_workers"] == 3
    assert captured_kwargs["load_all"] is True
    # Gluroo's factory intentionally does not forward ``parallel``.
    assert "parallel" not in captured_kwargs


def test_get_loader_forwards_kwargs_to_metabonet(monkeypatch: pytest.MonkeyPatch):
    captured_kwargs: dict[str, Any] = {}

    def fake_init(self: MetabonetDataLoader, **kwargs: Any) -> None:
        captured_kwargs.update(kwargs)

    monkeypatch.setattr(MetabonetDataLoader, "__init__", fake_init)

    loader = get_loader(
        data_source_name="metabonet",
        keep_columns=["bg_mM"],
        use_cached=True,
        parallel=False,
        max_workers=1,
        load_all=True,
    )

    assert isinstance(loader, MetabonetDataLoader)
    assert captured_kwargs["keep_columns"] == ["bg_mM"]
    assert captured_kwargs["use_cached"] is True
    assert captured_kwargs["parallel"] is False
    assert captured_kwargs["max_workers"] == 1
    assert captured_kwargs["load_all"] is True


def test_get_loader_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Configuration not found"):
        get_loader(data_source_name="not_a_real_dataset")
