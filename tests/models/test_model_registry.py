"""The model registry names real classes (#266)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from src.config.schemas.model_configs import MODEL_REGISTRY, get_model_entry
from src.models.base import BaseTimeSeriesFoundationModel, ModelConfig

MODEL_TYPES = sorted(MODEL_REGISTRY)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_every_config_class_imports_without_the_models_packages(
    model_type: str,
) -> None:
    assert issubclass(MODEL_REGISTRY[model_type].config_class(), ModelConfig)


def test_a_config_class_imports_first_in_a_fresh_interpreter() -> None:
    """Moirai 2's config builds on Moirai's, whose package may not import."""
    code = (
        "from src.config.schemas.model_configs import MODEL_REGISTRY;"
        "print(MODEL_REGISTRY['moirai2'].config_class().__name__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().endswith("Moirai2Config")


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_the_model_class_uses_the_registered_config_class(model_type: str) -> None:
    """Run in each model venv: a model whose packages are missing is skipped."""
    entry = MODEL_REGISTRY[model_type]
    try:
        forecaster = entry.forecaster_class()
    except ImportError as exc:
        pytest.skip(str(exc))
    assert issubclass(forecaster, BaseTimeSeriesFoundationModel)
    assert forecaster.config_class is entry.config_class()


def test_baselines_imports_in_every_venv() -> None:
    assert get_model_entry("baselines").forecaster_class().__name__ == (
        "BaselinesForecaster"
    )


def test_a_missing_model_package_says_how_to_install_it() -> None:
    entry = MODEL_REGISTRY["baselines"]._replace(forecaster="no.such.module:Model")
    with pytest.raises(ImportError, match="setup_model_env.sh"):
        entry.forecaster_class()


def test_model_types_are_matched_in_any_case() -> None:
    assert get_model_entry("TTM") is MODEL_REGISTRY["ttm"]
