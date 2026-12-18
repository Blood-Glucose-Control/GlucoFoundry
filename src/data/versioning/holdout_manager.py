# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Holdout manager for applying data splits according to holdout configurations.

This module provides utilities to split data into training and holdout sets
based on configured strategies, ensuring consistency across all experiments.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .holdout_config import (
    HoldoutConfig,
    HoldoutType,
)

logger = logging.getLogger(__name__)


class HoldoutManager:
    """Manages data splits according to holdout configurations."""

    def __init__(self, config: HoldoutConfig):
        """Initialize holdout manager with configuration.

        Args:
            config: Holdout configuration specifying split strategy
        """
        self.config = config
        self._train_patients: Optional[List[str]] = None
        self._holdout_patients: Optional[List[str]] = None
        self._split_metadata: Dict = {
            "skipped_patients": {},  # patient_id -> reason string
            "adjusted_patients": {},  # patient_id -> adjustment details
            "nan_patient_id_filled": 0,  # count of NaN patient_id values filled
        }

    def get_split_metadata(self) -> Dict:
        """Get metadata about split adjustments and skipped patients.

        Returns:
            Dict with keys:
                - skipped_patients: {patient_id: reason}
                - adjusted_patients: {patient_id: details}
                - nan_patient_id_filled: count of NaN patient_id values filled
        """
        return self._split_metadata

    def split_data(
        self,
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        patient_col: str = "patient_id",
        time_col: str = "time",
        *,
        include_holdout: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into training and holdout sets.

        Args:
            data: Either a multi-patient DataFrame or dict of patient DataFrames
            patient_col: Column name for patient IDs (if DataFrame)
            time_col: Column name for timestamps
            include_holdout: When False, the holdout frame is not built and an
                empty DataFrame is returned in its place; the training frame is
                identical either way.

        Returns:
            Tuple of (train_data, holdout_data)
        """
        # Convert to patient dictionary format if needed
        if isinstance(data, pd.DataFrame):
            patient_data = self._split_by_patient(data, patient_col)
        else:
            patient_data = data

        self._fill_missing_patient_ids(patient_data, patient_col)

        # Apply holdout strategy
        if self.config.holdout_type == HoldoutType.TEMPORAL:
            return self._apply_temporal_split(
                patient_data, time_col, include_holdout=include_holdout
            )
        elif self.config.holdout_type == HoldoutType.PATIENT_BASED:
            return self._apply_patient_split(
                patient_data, include_holdout=include_holdout
            )
        elif self.config.holdout_type == HoldoutType.HYBRID:
            return self._apply_hybrid_split(
                patient_data, time_col, include_holdout=include_holdout
            )
        else:
            raise ValueError(f"Unknown holdout type: {self.config.holdout_type}")

    def _fill_missing_patient_ids(
        self, patient_data: Dict[str, pd.DataFrame], patient_col: str
    ) -> None:
        # Fill NaN patient IDs using the dict key (patient ID).
        # Raw data from resampling/time-alignment can contain gap-fill rows
        # where patient_id and other original columns are NaN. Since each dict entry
        # is keyed by the known patient ID, we can safely fill these.
        if patient_col:
            n_filled_total = 0
            for patient_id, df in patient_data.items():
                if patient_col in df.columns:
                    n_nan = df[patient_col].isna().sum()
                    if n_nan > 0:
                        df[patient_col] = df[patient_col].fillna(patient_id)
                        n_filled_total += n_nan
            if n_filled_total > 0:
                logger.info(
                    f"Filled {n_filled_total:,} NaN {patient_col} values "
                    f"using patient dict keys (gap-fill rows from resampling)"
                )
                self._split_metadata["nan_patient_id_filled"] = int(n_filled_total)

    def _split_by_patient(
        self, data: pd.DataFrame, patient_col: str
    ) -> Dict[str, pd.DataFrame]:
        """Split multi-patient DataFrame into per-patient DataFrames."""
        unique_patients = data[patient_col].unique()
        return {
            str(patient_id): data[data[patient_col] == patient_id].copy()
            for patient_id in unique_patients
        }

    def _apply_temporal_split(
        self,
        patient_data: Dict[str, pd.DataFrame],
        time_col: str,
        *,
        include_holdout: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Apply temporal split to each patient's data.

        Holds out the last X% of each patient's time series.
        """
        logger.info("")
        logger.info(f"Applying temporal-based split for: {self.config.dataset_name}")
        config = self.config.temporal_config
        if config is None:
            raise ValueError("temporal_config is required for temporal split")
        split_bounds: Dict[str, Tuple[int, int]] = {}

        for patient_id, df in patient_data.items():
            n_samples = len(df)
            n_holdout = int(n_samples * config.holdout_percentage)
            n_train = n_samples - n_holdout

            if n_train < config.min_train_samples:
                logger.warning(
                    f"  Patient {patient_id} has only {n_train} training samples "
                    f"(min: {config.min_train_samples}). Skipping this patient."
                )
                self._split_metadata["skipped_patients"][patient_id] = (
                    f"Only {n_train} training samples (min: {config.min_train_samples}), "
                    f"total samples: {n_samples}"
                )
                continue

            if n_holdout < config.min_holdout_samples:
                logger.warning(
                    f"  Patient {patient_id} has only {n_holdout} holdout samples "
                    f"(min: {config.min_holdout_samples}). Adjusting split."
                )
                self._split_metadata["adjusted_patients"][patient_id] = (
                    f"Holdout adjusted from {n_holdout} to {config.min_holdout_samples} samples "
                    f"(training reduced from {n_train} to {n_samples - config.min_holdout_samples}), "
                    f"total samples: {n_samples}"
                )
                n_holdout = config.min_holdout_samples
                n_train = n_samples - n_holdout

                # After expanding holdout, check if training still meets minimum
                if n_train < config.min_train_samples:
                    logger.warning(
                        f"  Patient {patient_id}: after holdout adjustment, only {n_train} "
                        f"training samples remain (min: {config.min_train_samples}). "
                        f"Skipping this patient."
                    )
                    self._split_metadata["skipped_patients"][patient_id] = (
                        f"After holdout adjustment: only {n_train} training samples "
                        f"(min: {config.min_train_samples}), total samples: {n_samples}"
                    )
                    # Remove from adjusted since we're skipping entirely
                    self._split_metadata["adjusted_patients"].pop(patient_id, None)
                    continue

            split_bounds[patient_id] = (n_train, n_holdout)
            logger.debug(
                f"Patient {patient_id}: {n_train} train samples, {n_holdout} holdout samples"
            )

        vectorized_split = self._try_vectorized_temporal_split(
            patient_data, split_bounds, time_col, include_holdout=include_holdout
        )
        if vectorized_split is None:
            train_dfs = []
            holdout_dfs = []
            for patient_id, df in patient_data.items():
                if patient_id not in split_bounds:
                    continue
                if time_col in df.columns:
                    df_sorted = df.sort_values(time_col)
                elif (
                    isinstance(df.index, pd.DatetimeIndex) or df.index.name == time_col
                ):
                    df_sorted = df.sort_index()
                else:
                    if "datetime" in df.columns:
                        df_sorted = df.sort_values("datetime")
                    elif isinstance(df.index, pd.DatetimeIndex):
                        df_sorted = df.sort_index()
                    else:
                        logger.warning(
                            f"  Patient {patient_id}: Cannot find time column "
                            f"'{time_col}'. Using unsorted data."
                        )
                        df_sorted = df.copy()

                n_train, _ = split_bounds[patient_id]
                train_dfs.append(df_sorted.iloc[:n_train].copy())
                if include_holdout:
                    holdout_dfs.append(df_sorted.iloc[n_train:].copy())

            train_data = (
                pd.concat([df.reset_index() for df in train_dfs], ignore_index=True)
                if train_dfs
                else pd.DataFrame()
            )
            holdout_data = (
                pd.concat([df.reset_index() for df in holdout_dfs], ignore_index=True)
                if holdout_dfs
                else pd.DataFrame()
            )
        else:
            train_data, holdout_data = vectorized_split

        logger.info("  Temporal split:")
        logger.info(f"  - {len(train_data):,} train samples")
        if include_holdout:
            logger.info(
                f"  - {len(holdout_data):,} holdout samples from "
                f"{len(split_bounds)} patients"
            )
        else:
            logger.info("  - holdout not built (training data only)")

        n_skipped = len(self._split_metadata["skipped_patients"])
        n_adjusted = len(self._split_metadata["adjusted_patients"])
        if n_skipped > 0:
            skipped_ids = list(self._split_metadata["skipped_patients"].keys())
            logger.info(
                f"  Skipped {n_skipped} patients (insufficient samples): {skipped_ids}"
            )
        if n_adjusted > 0:
            adjusted_ids = list(self._split_metadata["adjusted_patients"].keys())
            logger.info(
                f"  Adjusted split for {n_adjusted} patients "
                f"(holdout expanded to min): {adjusted_ids}"
            )
        logger.info("")
        return train_data, holdout_data

    def _try_vectorized_temporal_split(
        self,
        patient_data: Dict[str, pd.DataFrame],
        split_bounds: Dict[str, Tuple[int, int]],
        time_col: str,
        *,
        include_holdout: bool = True,
    ) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Split homogeneous patient frames in one concat and grouped pass."""
        if not split_bounds:
            return pd.DataFrame(), pd.DataFrame()

        patient_ids = list(split_bounds)
        frames = [patient_data[patient_id] for patient_id in patient_ids]
        if not self._can_stack_patient_frames(frames):
            return None

        first = frames[0]
        index_name = first.index.name if first.index.name is not None else "index"
        if index_name in first.columns:
            return None

        if time_col in first.columns:
            sort_column = time_col
        elif isinstance(first.index, pd.DatetimeIndex) or first.index.name == time_col:
            sort_column = index_name
        elif "datetime" in first.columns:
            sort_column = "datetime"
        else:
            return None

        sort_dtype = (
            first[sort_column].dtype
            if sort_column in first.columns
            else first.index.dtype
        )
        if pd.api.types.is_object_dtype(sort_dtype):
            return None

        has_duplicate_sort_keys = any(
            frame[sort_column].duplicated().any()
            if sort_column in frame.columns
            else frame.index.has_duplicates
            for frame in frames
        )
        if has_duplicate_sort_keys:
            return None

        patient_order_column = "_holdout_patient_order"
        if patient_order_column in first.columns or patient_order_column == index_name:
            return None

        stacked = pd.concat(frames).reset_index()
        stacked[patient_order_column] = np.repeat(
            np.arange(len(frames)), [len(frame) for frame in frames]
        )
        stacked = stacked.sort_values(
            [patient_order_column, sort_column], kind="mergesort"
        )

        positions = stacked.groupby(patient_order_column, sort=False).cumcount()
        limits = np.asarray(
            [split_bounds[patient_id][0] for patient_id in patient_ids],
            dtype=np.int64,
        )
        patient_positions = stacked[patient_order_column].to_numpy(dtype=np.intp)
        train_mask = positions.to_numpy() < limits[patient_positions]
        train_data = (
            stacked.loc[train_mask]
            .drop(columns=patient_order_column)
            .reset_index(drop=True)
        )
        if not include_holdout:
            return train_data, pd.DataFrame()
        holdout_data = (
            stacked.loc[~train_mask]
            .drop(columns=patient_order_column)
            .reset_index(drop=True)
        )
        return train_data, holdout_data

    @staticmethod
    def _can_stack_patient_frames(frames: List[pd.DataFrame]) -> bool:
        """Check that frames can be stacked without changing their schema."""
        if (
            not frames
            or frames[0].index.nlevels != 1
            or frames[0].columns.nlevels != 1
            or not frames[0].columns.is_unique
        ):
            return False

        first = frames[0]
        return all(
            frame.columns.equals(first.columns)
            and frame.dtypes.equals(first.dtypes)
            and type(frame.index) is type(first.index)
            and frame.index.nlevels == 1
            and frame.index.dtype == first.index.dtype
            and frame.index.name == first.index.name
            for frame in frames[1:]
        )

    @classmethod
    def _concat_patient_frames(
        cls, patient_data: Dict[str, pd.DataFrame], patient_ids: List[str]
    ) -> pd.DataFrame:
        """Concatenate selected patients, resetting a shared index only once."""
        frames = [patient_data[patient_id] for patient_id in patient_ids]
        if not frames:
            return pd.DataFrame()
        if not cls._can_stack_patient_frames(frames):
            return pd.concat(
                [frame.reset_index() for frame in frames], ignore_index=True
            )

        return pd.concat(frames).reset_index()

    def _apply_patient_split(
        self,
        patient_data: Dict[str, pd.DataFrame],
        *,
        include_holdout: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Apply patient-based split.

        Holds out specific patients entirely from training.
        """
        logger.info("")
        logger.info(f"Applying patient-based split for: {self.config.dataset_name}")
        train_patients, holdout_patients = self._select_patients(patient_data)

        train_data = self._concat_patient_frames(patient_data, train_patients)
        holdout_data = (
            self._concat_patient_frames(patient_data, holdout_patients)
            if include_holdout
            else pd.DataFrame()
        )
        self._log_patient_split(patient_data, train_patients, holdout_patients)
        return train_data, holdout_data

    def _select_patients(
        self, patient_data: Dict[str, pd.DataFrame]
    ) -> Tuple[List[str], List[str]]:
        """Select and validate train/holdout patients without materializing rows."""
        config = self.config.patient_config
        if config is None:
            raise ValueError("patient_config is required for patient split")
        all_patients = list(patient_data.keys())

        if config.has_predefined_patients():
            holdout_patients = [p for p in config.holdout_patients if p in patient_data]
            if len(holdout_patients) != len(config.holdout_patients):
                missing = set(config.holdout_patients) - set(holdout_patients)
                logger.warning(f"Some predefined holdout patients not found: {missing}")
        else:
            # Select patients randomly based on percentage
            if config.holdout_percentage is None:
                raise ValueError(
                    "Either holdout_patients or holdout_percentage must be specified"
                )

            n_holdout = max(
                config.min_holdout_patients,
                int(len(all_patients) * config.holdout_percentage),
            )
            rng = np.random.RandomState(config.random_seed)
            holdout_patients = rng.choice(
                all_patients, size=min(n_holdout, len(all_patients)), replace=False
            ).tolist()

        # Validate minimum patients
        holdout_patient_set = set(holdout_patients)
        train_patients = [p for p in all_patients if p not in holdout_patient_set]

        if len(train_patients) < config.min_train_patients:
            raise ValueError(
                f"Not enough training patients: {len(train_patients)} "
                f"(min: {config.min_train_patients})"
            )

        if len(holdout_patients) < config.min_holdout_patients:
            raise ValueError(
                f"Not enough holdout patients: {len(holdout_patients)} "
                f"(min: {config.min_holdout_patients})"
            )

        self._train_patients = train_patients
        self._holdout_patients = holdout_patients
        return train_patients, holdout_patients

    @staticmethod
    def _log_patient_split(
        patient_data: Dict[str, pd.DataFrame],
        train_patients: List[str],
        holdout_patients: List[str],
    ) -> None:
        train_patients_display = train_patients[:5] + (
            ["..."] if len(train_patients) > 5 else []
        )
        holdout_patients_display = holdout_patients[:5] + (
            ["..."] if len(holdout_patients) > 5 else []
        )

        logger.info("  Patient split: ")
        logger.info(
            f"  - {len(train_patients)} train patients "
            f"({sum(len(patient_data[p]) for p in train_patients):,} samples)"
        )
        logger.info(
            f"  - {len(holdout_patients)} holdout patients "
            f"({sum(len(patient_data[p]) for p in holdout_patients):,} samples)"
        )
        logger.info(f"  Train patients ids: {train_patients_display}")
        logger.info(f"  Holdout patients ids: {holdout_patients_display}")

    def _apply_hybrid_split(
        self,
        patient_data: Dict[str, pd.DataFrame],
        time_col: str,
        *,
        include_holdout: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Apply hybrid split (both patient-based and temporal).

        First splits patients, then applies temporal split to training patients.
        Holdout patients are kept entirely separate.
        """
        # The former inner patient split filled the default ID column even
        # when the caller supplied a different patient_col.
        temp_manager = HoldoutManager(self.config)
        temp_manager._fill_missing_patient_ids(patient_data, "patient_id")
        self._train_patients, self._holdout_patients = self._select_patients(
            patient_data
        )
        self._log_patient_split(
            patient_data, self._train_patients, self._holdout_patients
        )
        # Apply temporal split to training patients only
        train_patient_data = {p: patient_data[p] for p in self._train_patients}
        train_data, temporal_holdout_data = temp_manager._apply_temporal_split(
            train_patient_data, time_col, include_holdout=include_holdout
        )
        temp_metadata = temp_manager.get_split_metadata()
        self._split_metadata["skipped_patients"].update(
            temp_metadata["skipped_patients"]
        )
        self._split_metadata["adjusted_patients"].update(
            temp_metadata["adjusted_patients"]
        )

        if not include_holdout:
            logger.info(
                f"Hybrid split: {len(train_data):,} train samples from "
                f"{len(self._train_patients)} patients (holdout not built)"
            )
            return train_data, pd.DataFrame()

        holdout_patients_data = self._concat_patient_frames(
            patient_data, self._holdout_patients
        )
        # Combine temporal holdout with patient holdout
        # Both DataFrames should already have datetime as a column from their respective split methods
        holdout_data = pd.concat(
            [temporal_holdout_data, holdout_patients_data], ignore_index=True
        )

        train_patient_count = len(self._train_patients)
        holdout_patient_count = len(self._holdout_patients)
        logger.info("Hybrid Split Summary:")
        logger.info(
            f"  - {len(train_data):,} train samples from {train_patient_count} patients"
        )
        logger.info(f"  - {len(holdout_data):,} total holdout samples ")
        logger.info(
            f"    - {len(temporal_holdout_data):,} temporal-based holdout samples "
            f"from {train_patient_count} patients"
        )
        logger.info(
            f"    - {len(holdout_patients_data):,} patient-based holdout samples "
            f"from {holdout_patient_count} patients"
        )

        n_skipped = len(self._split_metadata["skipped_patients"])
        n_adjusted = len(self._split_metadata["adjusted_patients"])
        if n_skipped > 0:
            skipped_ids = list(self._split_metadata["skipped_patients"].keys())
            logger.info(
                f"  Skipped {n_skipped} patients from temporal split "
                f"(insufficient samples): {skipped_ids}"
            )
        if n_adjusted > 0:
            adjusted_ids = list(self._split_metadata["adjusted_patients"].keys())
            logger.info(
                f"  Adjusted split for {n_adjusted} patients "
                f"(holdout expanded to min): {adjusted_ids}"
            )

        return train_data, holdout_data

    def get_train_patients(self) -> Optional[List[str]]:
        """Get list of training patients (for patient-based or hybrid splits)."""
        return self._train_patients

    def get_holdout_patients(self) -> Optional[List[str]]:
        """Get list of holdout patients (for patient-based or hybrid splits)."""
        return self._holdout_patients

    def validate_train_split(
        self, train_data: pd.DataFrame, patient_col: str = "patient_id"
    ) -> Dict[str, bool]:
        """Validate a training frame built with ``include_holdout=False``.

        Checks the training side of :meth:`validate_split`: the frame is not
        empty, and (for patient-based and hybrid splits) no selected holdout
        patient appears in it.
        """
        results = {"no_overlap": True, "train_not_empty": len(train_data) > 0}
        if self.config.holdout_type == HoldoutType.TEMPORAL:
            return results
        if self._holdout_patients is None or patient_col not in train_data.columns:
            logger.warning(
                "Cannot validate the training split: patient column or holdout "
                "patient list not available"
            )
            results["no_overlap"] = False
            return results
        train_patients = {str(p) for p in train_data[patient_col].unique()}
        overlap = set(self._holdout_patients) & train_patients
        if overlap:
            logger.error(f"Holdout patients found in training set: {overlap}")
            results["no_overlap"] = False
        return results

    def validate_split(
        self,
        train_data: pd.DataFrame,
        holdout_data: pd.DataFrame,
        patient_col: str = "patient_id",
    ) -> Dict[str, bool]:
        """Validate that split was performed correctly.

        Returns:
            Dict with validation results
        """
        results = {
            "no_overlap": True,
            "train_not_empty": len(train_data) > 0,
            "holdout_not_empty": len(holdout_data) > 0,
        }

        # Check for patient overlap based on split type
        if self.config.holdout_type == HoldoutType.TEMPORAL:
            # For temporal splits, patient overlap is EXPECTED (same patients, different time periods)
            # So we skip this check or mark it as passed
            results["no_overlap"] = True
            logger.debug("Temporal split: patient overlap is expected and allowed")

        elif self.config.holdout_type == HoldoutType.PATIENT_BASED:
            # For patient-based splits, NO overlap should exist
            if (
                patient_col in train_data.columns
                and patient_col in holdout_data.columns
            ):
                train_patients = set(train_data[patient_col].unique())
                holdout_patients = set(holdout_data[patient_col].unique())
                overlap = train_patients & holdout_patients

                if overlap:
                    logger.error(
                        f"Patient overlap detected in patient-based split: {overlap}"
                    )
                    results["no_overlap"] = False
            else:
                logger.warning(
                    f"Cannot validate patient overlap: '{patient_col}' column not found"
                )
                results["no_overlap"] = False

        elif self.config.holdout_type == HoldoutType.HYBRID:
            # For hybrid splits, check that HOLDOUT patients don't appear in training
            # (but training patients CAN appear in holdout due to temporal component)
            if self._holdout_patients and patient_col in train_data.columns:
                # Convert patient IDs to strings for comparison
                train_patients_str = set(
                    str(p) for p in train_data[patient_col].unique()
                )
                holdout_patients_str = set(self._holdout_patients)

                # Check if any of the designated holdout patients appear in training
                overlap = holdout_patients_str & train_patients_str

                if overlap:
                    logger.error(
                        f"Holdout patients found in training set (hybrid split): {overlap}"
                    )
                    results["no_overlap"] = False
            else:
                logger.warning(
                    "Cannot validate hybrid split: patient column or list not available"
                )
                results["no_overlap"] = False

        return results


def generate_patient_holdout_list(
    all_patients: List[str],
    holdout_percentage: float = 0.2,
    random_seed: int = 42,
    min_holdout: int = 1,
) -> List[str]:
    """Generate a random list of patients to hold out.

    Use this function once to generate the initial patient list,
    then save it to configuration for reproducibility.

    Args:
        all_patients: List of all patient IDs
        holdout_percentage: Percentage of patients to hold out
        random_seed: Random seed for reproducibility
        min_holdout: Minimum number of patients to hold out

    Returns:
        List of patient IDs to hold out
    """
    n_holdout = max(min_holdout, int(len(all_patients) * holdout_percentage))
    n_holdout = min(n_holdout, len(all_patients))  # Can't hold out more than available

    rng = np.random.RandomState(random_seed)
    holdout_patients = rng.choice(all_patients, size=n_holdout, replace=False).tolist()

    logger.info(
        f"Generated holdout list: {len(holdout_patients)} patients out of "
        f"{len(all_patients)} ({holdout_percentage * 100:.1f}%)"
    )
    logger.info(f"Holdout patients: {holdout_patients}")

    return holdout_patients
