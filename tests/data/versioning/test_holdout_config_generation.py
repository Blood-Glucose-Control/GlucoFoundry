"""Tests for generating hybrid holdout configs."""

from src.data.versioning.holdout_utils import create_hybrid_holdout_config


def test_hybrid_config_holds_out_at_least_the_minimum_patients() -> None:
    patients = [f"p_{i}" for i in range(45)]

    config = create_hybrid_holdout_config(
        dataset_name="small",
        patient_ids=patients,
        temporal_pct=0.1,
        patient_pct=0.1,
        seed=42,
        min_holdout_patients=10,
    )

    assert config.patient_config is not None
    assert len(config.patient_config.holdout_patients) == 10
    assert set(config.patient_config.holdout_patients) <= set(patients)


def test_hybrid_config_uses_the_percentage_when_it_exceeds_the_minimum() -> None:
    patients = [f"p_{i}" for i in range(200)]

    config = create_hybrid_holdout_config(
        dataset_name="large",
        patient_ids=patients,
        temporal_pct=0.1,
        patient_pct=0.1,
        seed=42,
        min_holdout_patients=10,
    )

    assert config.patient_config is not None
    assert len(config.patient_config.holdout_patients) == 20
