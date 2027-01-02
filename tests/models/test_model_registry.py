"""The model registry names real classes (#266)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.config.schemas.model_configs import MODEL_REGISTRY, get_model_entry
from src.models.base import BaseTimeSeriesFoundationModel, ModelConfig
from tests.stand_in_models import config_class

MODEL_TYPES = sorted(MODEL_REGISTRY)

#: The environment under ``.venvs/`` that ``scripts/setup_model_env.sh`` builds
#: for a model type, where it does not have the model type's name.
SHARED_ENVIRONMENTS = {
    **dict.fromkeys(
        (
            "chronos2",
            "deepar",
            "gbm",
            "naive_baseline",
            "patchtst",
            "statistical",
            "tft",
            "tide",
        ),
        "autogluon",
    ),
    "moirai2": "moirai",
    "tsmixer": "darts",
}


def _in_the_models_own_environment(model_type: str) -> bool:
    environment = Path(sys.prefix)
    return environment.parent.name == ".venvs" and environment.name == (
        SHARED_ENVIRONMENTS.get(model_type, model_type)
    )


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_every_config_class_imports_without_the_models_packages(
    model_type: str,
) -> None:
    assert issubclass(config_class(model_type), ModelConfig)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_the_stand_in_config_class_is_the_model_classs_own(model_type: str) -> None:
    """Run in each model venv: a model whose packages are missing is skipped.

    In the model's own environment missing packages are an error.
    """
    try:
        forecaster = MODEL_REGISTRY[model_type].forecaster_class()
    except ImportError as exc:
        if _in_the_models_own_environment(model_type):
            raise
        pytest.skip(str(exc))
    assert issubclass(forecaster, BaseTimeSeriesFoundationModel)
    assert forecaster.config_class is config_class(model_type)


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
