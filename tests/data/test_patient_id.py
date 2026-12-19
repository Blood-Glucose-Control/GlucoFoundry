# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for patient ID formatting utilities."""

import pytest

from src.data.loader_registry import (
    DatasetSpec,
    get_dataset_config,
    register_dataset,
    reset_registry,
)
from src.data.utils.patient_id import format_patient_id, get_prefix_for_dataset


class TestRegisteredPrefix:
    """Prefixes come from the dataset's own registration."""

    @pytest.fixture(autouse=True)
    def _restore_registry(self):
        reset_registry()
        yield
        reset_registry()

    def _register(self, name: str, prefix: str | None) -> None:
        register_dataset(
            DatasetSpec(
                name=name,
                config=get_dataset_config("aleppo_2017"),
                loader_factory=lambda **_: None,  # type: ignore[arg-type,return-value]
                patient_id_prefix=prefix,
            )
        )

    def test_new_dataset_declares_its_prefix(self):
        self._register("fork_ds", "frk")
        assert format_patient_id("fork_ds", "p007") == "frk_7"

    def test_dataset_without_prefix_raises_error(self):
        self._register("fork_ds", None)
        with pytest.raises(ValueError, match="does not declare a patient_id_prefix"):
            format_patient_id("fork_ds", 1)


class TestFormatPatientId:
    """Test format_patient_id function."""

    def test_basic_integer_input(self):
        """Test with integer patient IDs."""
        assert format_patient_id("aleppo_2017", 140) == "ale_140"
        assert format_patient_id("brown_2019", 92) == "bro_92"
        assert format_patient_id("tamborlane_2008", 50) == "tam_50"
        assert format_patient_id("lynch_2022", 270) == "lyn_270"

    def test_string_input(self):
        """Test with string patient IDs."""
        assert format_patient_id("aleppo_2017", "140") == "ale_140"
        assert format_patient_id("brown_2019", "92") == "bro_92"

    def test_float_input(self):
        """Test with float patient IDs (should convert to int)."""
        assert format_patient_id("aleppo_2017", 140.0) == "ale_140"
        assert format_patient_id("brown_2019", 92.5) == "bro_92"

    def test_string_float_input(self):
        """Test with string representations of floats like '2.0'."""
        assert format_patient_id("aleppo_2017", "2.0") == "ale_2"
        assert format_patient_id("aleppo_2017", "140.0") == "ale_140"
        assert format_patient_id("brown_2019", "92.0") == "bro_92"

    def test_strip_existing_p_prefix(self):
        """Test stripping existing 'p' prefix from Aleppo IDs."""
        assert format_patient_id("aleppo_2017", "p140") == "ale_140"
        assert format_patient_id("aleppo_2017", "p33") == "ale_33"

    def test_strip_existing_lynch_prefix(self):
        """Test stripping existing 'lynch_' prefix."""
        assert format_patient_id("lynch_2022", "lynch_270") == "lyn_270"
        assert format_patient_id("lynch_2022", "lynch_400") == "lyn_400"

    def test_strip_leading_zeros(self):
        """Test that leading zeros are stripped from numeric IDs."""
        assert format_patient_id("brown_2019", "007") == "bro_7"
        assert format_patient_id("tamborlane_2008", "001") == "tam_1"

    def test_preserve_zero(self):
        """Test that ID of 0 is preserved as '0'."""
        assert format_patient_id("aleppo_2017", 0) == "ale_0"
        assert format_patient_id("aleppo_2017", "0") == "ale_0"

    def test_unknown_dataset_raises_error(self):
        """Test that unknown dataset names raise ValueError."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            format_patient_id("unknown_dataset", 123)

    def test_non_numeric_id_raises_error(self):
        """Test that non-numeric IDs raise ValueError."""
        with pytest.raises(ValueError, match="Cannot extract numeric ID"):
            format_patient_id("aleppo_2017", "abc")


class TestGetPrefixForDataset:
    """Test get_prefix_for_dataset function."""

    def test_valid_datasets(self):
        """Test retrieval of prefixes for valid datasets."""
        assert get_prefix_for_dataset("aleppo_2017") == "ale"
        assert get_prefix_for_dataset("brown_2019") == "bro"
        assert get_prefix_for_dataset("tamborlane_2008") == "tam"
        assert get_prefix_for_dataset("lynch_2022") == "lyn"
        assert get_prefix_for_dataset("cgmacros") == "cgm"

    def test_unknown_dataset_raises_error(self):
        """Test that unknown dataset names raise ValueError."""
        with pytest.raises(ValueError, match="Unknown dataset"):
            get_prefix_for_dataset("unknown_dataset")
