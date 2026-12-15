# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Canonical demographic / subgroup vocabulary for cross-dataset analysis.

GlucoFoundry ingests many datasets whose demographic metadata is inconsistent —
different field names, different coverage, and some fields that **change during a
study** (HbA1c drifts week to week; a patient can switch CGM sensor or insulin
pump mid-study). This module defines a small **controlled vocabulary** so that a
dataset can contribute whatever subset of fields it has, while comparable fields
still *align* across datasets by canonical name.

Each :class:`DemographicField` declares:

- ``kind`` — categorical vs continuous, so analysis knows whether to group on the
  value or bin it.
- ``temporality`` — ``STATIC`` (one value per patient for the whole study) vs
  ``TIME_VARYING`` (resolve the value *as of* an episode's timestamp).

Analysis code should enumerate the fields **present** in a demographics table and
look each up here to decide how to stratify it — never hardcode ``age``/``sex``.
The registry is intentionally extensible: add a dataset or a field and downstream
analysis adapts without code changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class FieldKind(str, Enum):
    """Whether a field is grouped on directly or binned before grouping."""

    CATEGORICAL = "categorical"
    CONTINUOUS = "continuous"


class Temporality(str, Enum):
    """Whether a field is fixed per patient or can change during the study."""

    #: One value per patient for the whole study (e.g. sex, age at diagnosis).
    STATIC = "static"
    #: Can change within a study; resolve as of an episode's timestamp
    #: (e.g. HbA1c, CGM device/sensor, insulin pump / modality, BMI).
    TIME_VARYING = "time_varying"


@dataclass(frozen=True)
class DemographicField:
    """A canonical demographic field and how to interpret it.

    Attributes:
        name: Canonical field name (the column name used in demographics tables).
        kind: :class:`FieldKind` — categorical or continuous.
        temporality: :class:`Temporality` — static or time-varying.
        description: Human-readable meaning.
        categories: For categorical fields, the canonical allowed values, or
            ``None`` for an open vocabulary. Demographics tables reject values
            outside a declared vocabulary; datasets translate raw codes with
            ``DatasetBase.DEMOGRAPHIC_VALUE_MAP``.
        bins: For continuous fields, default ascending bin edges used when a field
            is binned for grouping. Analysis may override them.
        unit: Unit of a continuous field, for documentation.
    """

    name: str
    kind: FieldKind
    temporality: Temporality = Temporality.STATIC
    description: str = ""
    categories: Optional[Tuple[str, ...]] = None
    bins: Optional[Tuple[float, ...]] = None
    unit: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("DemographicField.name must be non-empty")
        if self.kind is FieldKind.CATEGORICAL and self.bins is not None:
            raise ValueError(f"categorical field {self.name!r} must not define bins")
        if self.kind is FieldKind.CONTINUOUS and self.categories is not None:
            raise ValueError(
                f"continuous field {self.name!r} must not define categories"
            )
        if self.bins is not None:
            if len(self.bins) < 2:
                raise ValueError(f"{self.name!r} bins need at least two edges")
            # NaN compares false with everything, so the ordering and
            # uniqueness checks below would silently accept it.
            if any(math.isnan(edge) for edge in self.bins):
                raise ValueError(f"{self.name!r} bins must not contain NaN")
            if list(self.bins) != sorted(self.bins):
                raise ValueError(f"{self.name!r} bins must be strictly ascending")
            if len(set(self.bins)) != len(self.bins):
                raise ValueError(f"{self.name!r} bins must be strictly ascending")


def _field(
    name: str,
    kind: FieldKind,
    temporality: Temporality = Temporality.STATIC,
    *,
    description: str = "",
    categories: Optional[Tuple[str, ...]] = None,
    bins: Optional[Tuple[float, ...]] = None,
    unit: Optional[str] = None,
) -> DemographicField:
    return DemographicField(
        name=name,
        kind=kind,
        temporality=temporality,
        description=description,
        categories=categories,
        bins=bins,
        unit=unit,
    )


#: The canonical controlled vocabulary. Extend this to add fields; datasets map
#: their raw fields onto these names and contribute whatever subset they have.
CANONICAL_DEMOGRAPHICS: Dict[str, DemographicField] = {
    f.name: f
    for f in (
        _field(
            "sex",
            FieldKind.CATEGORICAL,
            categories=("F", "M", "other", "unknown"),
            description="Reported sex.",
        ),
        _field(
            "age_years",
            FieldKind.CONTINUOUS,
            Temporality.TIME_VARYING,
            bins=(0.0, 13.0, 18.0, 40.0, 65.0, 120.0),
            unit="years",
            description="Age as of the episode (ages across a long study).",
        ),
        _field(
            "age_at_diagnosis",
            FieldKind.CONTINUOUS,
            unit="years",
            description="Age at diabetes diagnosis.",
        ),
        _field(
            "diabetes_duration_years",
            FieldKind.CONTINUOUS,
            Temporality.TIME_VARYING,
            unit="years",
            description="Years since diagnosis as of the episode.",
        ),
        _field(
            "diabetes_type",
            FieldKind.CATEGORICAL,
            categories=(
                "t1d",
                "t2d",
                "prediabetes",
                "normoglycemic",
                "no_diagnosis",
                "other",
                "unknown",
            ),
            description=(
                "Diabetes status as classified by the source study: t1d / t2d "
                "(diagnosed type 1 / type 2), prediabetes and normoglycemic (classified by "
                "the source's testing criteria), no_diagnosis (recruited without a "
                "diabetes diagnosis but never classified), other, unknown."
            ),
        ),
        _field(
            "hba1c_pct",
            FieldKind.CONTINUOUS,
            Temporality.TIME_VARYING,
            bins=(0.0, 7.0, 8.0, 9.0, 20.0),
            unit="%",
            description="Most recent HbA1c as of the episode (slow-moving).",
        ),
        _field(
            "bmi",
            FieldKind.CONTINUOUS,
            Temporality.TIME_VARYING,
            bins=(0.0, 18.5, 25.0, 30.0, 70.0),
            unit="kg/m^2",
            description="Body-mass index as of the episode.",
        ),
        _field(
            "device",
            FieldKind.CATEGORICAL,
            Temporality.TIME_VARYING,
            description="CGM sensor / device in use (can change mid-study).",
        ),
        _field(
            "insulin_modality",
            FieldKind.CATEGORICAL,
            Temporality.TIME_VARYING,
            categories=("MDI", "pump", "closed_loop", "unknown"),
            description="Insulin delivery modality (can change mid-study).",
        ),
        _field(
            "ethnicity",
            FieldKind.CATEGORICAL,
            description="Reported ethnicity / race.",
        ),
    )
}


def is_known(name: str) -> bool:
    """``True`` if ``name`` is a canonical demographic field."""
    return name in CANONICAL_DEMOGRAPHICS


def get_field(name: str) -> DemographicField:
    """Look up a canonical field, raising ``KeyError`` if unknown."""
    try:
        return CANONICAL_DEMOGRAPHICS[name]
    except KeyError:
        raise KeyError(
            f"unknown demographic field {name!r}; known fields: "
            f"{sorted(CANONICAL_DEMOGRAPHICS)}"
        ) from None


def _names(
    *, kind: Optional[FieldKind] = None, temporality: Optional[Temporality] = None
) -> List[str]:
    return [
        name
        for name, fld in CANONICAL_DEMOGRAPHICS.items()
        if (kind is None or fld.kind is kind)
        and (temporality is None or fld.temporality is temporality)
    ]


def categorical_fields() -> List[str]:
    """Canonical categorical field names."""
    return _names(kind=FieldKind.CATEGORICAL)


def continuous_fields() -> List[str]:
    """Canonical continuous field names."""
    return _names(kind=FieldKind.CONTINUOUS)


def static_fields() -> List[str]:
    """Canonical static (per-patient) field names."""
    return _names(temporality=Temporality.STATIC)


def time_varying_fields() -> List[str]:
    """Canonical time-varying field names (resolve as of an episode timestamp)."""
    return _names(temporality=Temporality.TIME_VARYING)
