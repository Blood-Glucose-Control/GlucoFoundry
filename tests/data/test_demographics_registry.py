# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the canonical demographic vocabulary (src/data/demographics.py)."""

from __future__ import annotations

import pytest

from src.data.demographics import (
    CANONICAL_DEMOGRAPHICS,
    DemographicField,
    FieldKind,
    Temporality,
    categorical_fields,
    continuous_fields,
    get_field,
    is_known,
    static_fields,
    time_varying_fields,
)


def test_registry_is_consistent() -> None:
    # Every entry is keyed by its own canonical name and is internally valid.
    for name, fld in CANONICAL_DEMOGRAPHICS.items():
        assert fld.name == name
        if fld.kind is FieldKind.CATEGORICAL:
            assert fld.bins is None
        else:
            assert fld.categories is None


def test_partitions_cover_the_registry() -> None:
    all_names = set(CANONICAL_DEMOGRAPHICS)
    assert set(categorical_fields()) | set(continuous_fields()) == all_names
    assert not (set(categorical_fields()) & set(continuous_fields()))
    assert set(static_fields()) | set(time_varying_fields()) == all_names
    assert not (set(static_fields()) & set(time_varying_fields()))


def test_time_varying_fields_declared() -> None:
    # The fields the project flagged as changing mid-study must be time-varying.
    tv = set(time_varying_fields())
    for name in ("hba1c_pct", "device", "insulin_modality"):
        assert name in tv, f"{name} should be time-varying"
    # sex is static.
    assert "sex" in set(static_fields())


def test_lookup_helpers() -> None:
    assert is_known("sex")
    assert not is_known("favourite_colour")
    assert get_field("sex").kind is FieldKind.CATEGORICAL
    with pytest.raises(KeyError, match="unknown demographic field"):
        get_field("favourite_colour")


def test_field_validation_rejects_inconsistent_specs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        DemographicField("", FieldKind.CATEGORICAL)
    with pytest.raises(ValueError, match="must not define bins"):
        DemographicField("x", FieldKind.CATEGORICAL, bins=(0.0, 1.0))
    with pytest.raises(ValueError, match="must not define categories"):
        DemographicField("x", FieldKind.CONTINUOUS, categories=("a",))
    with pytest.raises(ValueError, match="ascending"):
        DemographicField("x", FieldKind.CONTINUOUS, bins=(1.0, 0.0))
    with pytest.raises(ValueError, match="ascending"):
        DemographicField("x", FieldKind.CONTINUOUS, bins=(1.0, 1.0))  # non-strict


def test_continuous_bins_are_ascending() -> None:
    for name in continuous_fields():
        fld = get_field(name)
        if fld.bins is not None:
            assert list(fld.bins) == sorted(fld.bins)


def test_temporality_default_is_static() -> None:
    assert (
        DemographicField("x", FieldKind.CATEGORICAL).temporality is Temporality.STATIC
    )
