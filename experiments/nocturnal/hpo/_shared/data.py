# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Fit/validation data for the nocturnal HPO sweeps.

Loads each dataset's train split via the core
:class:`~src.data.versioning.dataset_registry.DatasetRegistry` and carves a
**validation** split out of those training rows. Trials fit on the remaining
rows and are scored on the validation rows. The registry's holdout frame is
never built here (:meth:`~DatasetRegistry.load_training_data_only`), so
selecting hyperparameters cannot leak into the final holdout evaluation (#179).

The validation split mirrors the hybrid holdout: per dataset, a seeded fraction
of training patients is held out entirely, and the last fraction of every other
patient's rows (in time) is held out too. Patient IDs are already standardized
to the ``patient_id`` column by the dataset loaders.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config.schemas.model_configs import ModelConfigSchema
from src.data.versioning.dataset_registry import DatasetRegistry

logger = logging.getLogger(__name__)

PATIENT_COL = "patient_id"
TIME_COL = "datetime"

DEFAULT_DATASETS: Sequence[str] = ("aleppo_2017", "brown_2019", "lynch_2022")
DEFAULT_HOLDOUT_CONFIG_DIR = "configs/data/holdout_10pct"

#: Model settings that decide what a model learns from. They belong to the study,
#: under ``data``, so that every model of it trains on the same series.
STUDY_FIT_SETTINGS = (
    "imputation_threshold_mins",
    "early_stopping_participants",
    "early_stopping_seed",
)


def study_fit_settings(data_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """The study's ``STUDY_FIT_SETTINGS``: from *data_cfg*, or the usual defaults."""
    given = {name: data_cfg[name] for name in STUDY_FIT_SETTINGS if name in data_cfg}
    return ModelConfigSchema(**given).model_dump(include=set(STUDY_FIT_SETTINGS))


def refuse_study_fit_settings(names: Iterable[str], owner: str) -> None:
    """Fail when *owner*, one model's part of a study, sets one of them."""
    own = sorted(set(names) & set(STUDY_FIT_SETTINGS))
    if own:
        raise ValueError(
            f"{owner} must not set {', '.join(own)}. Set it under data, for every "
            "model of the study."
        )


@dataclass(frozen=True)
class ValidationSplitConfig:
    """How the validation split is carved from training rows.

    Attributes:
        patient_percentage: Fraction of each dataset's training patients held
            out entirely. At least one patient is held out (and at least one
            kept) whenever a dataset has two or more patients.
        temporal_percentage: Fraction of each remaining patient's rows (the
            latest ones) held out.
        min_tail_rows: Minimum rows in a patient's validation tail; a short
            tail is grown to this size.
        min_fit_rows: Minimum rows left for fitting after taking the tail. A
            patient who cannot keep this many rows contributes no tail and is
            used for fitting only.
        seed: Seed for choosing validation patients. Differs from the holdout
            seed (42) by default.
    """

    patient_percentage: float = 0.1
    temporal_percentage: float = 0.1
    min_tail_rows: int = 608
    min_fit_rows: int = 608
    seed: int = 1042

    def __post_init__(self) -> None:
        for name in ("patient_percentage", "temporal_percentage"):
            value = getattr(self, name)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"validation.{name} must be in [0, 1), got {value}")
        if self.min_tail_rows < 0 or self.min_fit_rows < 0:
            raise ValueError("validation.min_tail_rows/min_fit_rows must be >= 0")

    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]]) -> "ValidationSplitConfig":
        cfg = dict(cfg or {})
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown data.validation keys: {sorted(unknown)}")
        return cls(**cfg)


@dataclass
class ValidationSplitSummary:
    """What :func:`split_validation` did, for logging and study metadata."""

    validation_patients: List[str] = field(default_factory=list)
    tail_patients: List[str] = field(default_factory=list)
    fit_only_patients: List[str] = field(default_factory=list)
    fit_rows: int = 0
    validation_rows: int = 0

    def merge(self, other: "ValidationSplitSummary") -> None:
        self.validation_patients += other.validation_patients
        self.tail_patients += other.tail_patients
        self.fit_only_patients += other.fit_only_patients
        self.fit_rows += other.fit_rows
        self.validation_rows += other.validation_rows

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_validation_patients": len(self.validation_patients),
            "n_tail_patients": len(self.tail_patients),
            "n_fit_only_patients": len(self.fit_only_patients),
            "fit_rows": self.fit_rows,
            "validation_rows": self.validation_rows,
        }


@dataclass
class NocturnalData:
    """Fit and validation frames for a nocturnal sweep.

    ``validation`` comes from the datasets' training splits only; the final
    holdout is left untouched for the post-selection evaluation.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    datasets: Sequence[str]
    split: ValidationSplitSummary = field(default_factory=ValidationSplitSummary)


def _n_validation_patients(n_patients: int, percentage: float) -> int:
    if n_patients < 2 or percentage <= 0:
        return 0
    return min(max(1, int(round(n_patients * percentage))), n_patients - 1)


def _tail_rows(n_rows: int, cfg: ValidationSplitConfig) -> int:
    """Rows to take from the end of one patient's series (0 = fit only)."""
    if cfg.temporal_percentage <= 0:
        return 0
    n_tail = max(int(n_rows * cfg.temporal_percentage), cfg.min_tail_rows)
    if n_tail <= 0 or n_rows - n_tail < cfg.min_fit_rows:
        return 0
    return n_tail


def _sort_by_time(frame: pd.DataFrame, time_col: str) -> pd.DataFrame:
    if time_col in frame.columns:
        return frame.sort_values(time_col, kind="stable")
    if isinstance(frame.index, pd.DatetimeIndex):
        return frame.sort_index(kind="stable")
    raise ValueError(
        f"Cannot carve a temporal validation tail: no '{time_col}' column or "
        "DatetimeIndex."
    )


def split_validation(
    train_df: pd.DataFrame,
    cfg: ValidationSplitConfig,
    *,
    patient_col: str = PATIENT_COL,
    time_col: str = TIME_COL,
) -> Tuple[pd.DataFrame, pd.DataFrame, ValidationSplitSummary]:
    """Split one dataset's training rows into fit and validation rows.

    Every input row lands in exactly one output frame. Validation patients are
    chosen with ``cfg.seed`` from the sorted patient IDs, so the split does not
    depend on row order.

    Returns:
        ``(fit, validation, summary)``.
    """
    if patient_col not in train_df.columns:
        raise ValueError(f"Training data has no '{patient_col}' column")
    if train_df[patient_col].isna().any():
        raise ValueError(f"Training data has rows with a missing '{patient_col}'")

    patients = sorted(train_df[patient_col].astype(str).unique())
    n_val = _n_validation_patients(len(patients), cfg.patient_percentage)
    rng = np.random.default_rng(cfg.seed)
    chosen = rng.choice(len(patients), size=n_val, replace=False) if n_val else []
    validation_patients = sorted(patients[i] for i in chosen)
    held_out = set(validation_patients)

    summary = ValidationSplitSummary(validation_patients=validation_patients)
    fit_parts: List[pd.DataFrame] = []
    val_parts: List[pd.DataFrame] = []
    patient_ids = train_df[patient_col].astype(str)
    for patient, rows in train_df.groupby(patient_ids, sort=True):
        patient = str(patient)
        if patient in held_out:
            val_parts.append(rows)
            continue
        n_tail = _tail_rows(len(rows), cfg)
        if n_tail == 0:
            summary.fit_only_patients.append(patient)
            fit_parts.append(rows)
            continue
        ordered = _sort_by_time(rows, time_col)
        fit_parts.append(ordered.iloc[:-n_tail])
        val_parts.append(ordered.iloc[-n_tail:])
        summary.tail_patients.append(patient)

    empty = train_df.iloc[0:0]
    fit = pd.concat(fit_parts) if fit_parts else empty.copy()
    validation = pd.concat(val_parts) if val_parts else empty.copy()
    summary.fit_rows = len(fit)
    summary.validation_rows = len(validation)
    return fit, validation, summary


def _concat(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate, keeping a DatetimeIndex (the time axis) when frames use one."""
    combined = pd.concat(frames)
    if isinstance(combined.index, pd.DatetimeIndex):
        return combined
    return combined.reset_index(drop=True)


def _limit_patients(
    frames: Dict[str, pd.DataFrame], patient_limit: int
) -> Dict[str, pd.DataFrame]:
    """Smoke mode: keep the first *patient_limit* patients across datasets."""
    remaining = int(patient_limit)
    limited: Dict[str, pd.DataFrame] = {}
    for dataset, frame in frames.items():
        if remaining <= 0:
            break
        ids = pd.Series(frame[PATIENT_COL])
        keep = list(ids.drop_duplicates())[:remaining]
        remaining -= len(keep)
        limited[dataset] = frame.loc[ids.isin(keep).to_numpy()].copy()
    return limited


def build_data(config: Dict[str, Any]) -> NocturnalData:
    """Load training splits and carve the validation split for the sweep."""
    data_cfg: Dict[str, Any] = config.get("data", {}) or {}
    datasets: Sequence[str] = data_cfg.get("datasets", DEFAULT_DATASETS)
    holdout_config_dir: str = data_cfg.get(
        "holdout_config_dir", DEFAULT_HOLDOUT_CONFIG_DIR
    )
    patient_limit: Optional[int] = data_cfg.get("patient_limit")
    split_cfg = ValidationSplitConfig.from_config(data_cfg.get("validation"))

    registry = DatasetRegistry(holdout_config_dir=holdout_config_dir)
    train_frames: Dict[str, pd.DataFrame] = {}
    for dataset in datasets:
        # Training rows only; the holdout frame is never built.
        train_frames[dataset] = registry.load_training_data_only(dataset)

    if patient_limit:
        train_frames = _limit_patients(train_frames, int(patient_limit))
        logger.info("patient_limit=%s (smoke mode)", patient_limit)

    summary = ValidationSplitSummary()
    fit_frames: List[pd.DataFrame] = []
    val_frames: List[pd.DataFrame] = []
    for dataset, train_df in train_frames.items():
        fit, validation, part = split_validation(train_df, split_cfg)
        logger.info(
            "%s: fit=%d rows, validation=%d rows (%d held-out patients, "
            "%d patient tails, %d fit-only patients)",
            dataset,
            part.fit_rows,
            part.validation_rows,
            len(part.validation_patients),
            len(part.tail_patients),
            len(part.fit_only_patients),
        )
        summary.merge(part)
        fit_frames.append(fit)
        val_frames.append(validation)

    if not fit_frames or not val_frames:
        raise ValueError("No training data loaded for the nocturnal sweep")
    validation = _concat(val_frames)
    if validation.empty:
        raise ValueError(
            "The validation split is empty; lower data.validation.min_tail_rows or "
            "raise data.validation.patient_percentage"
        )
    return NocturnalData(
        train=_concat(fit_frames),
        validation=validation,
        datasets=list(train_frames),
        split=summary,
    )
