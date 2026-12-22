"""The workflow factory passes ``learning_rate`` to every model (#244).

A learning rate given to the factory reaches the model's config, and when none
is given the model's own default applies, so a model built through the factory
trains like one built from its YAML. Model packages are replaced by stand-ins,
so these tests run in any venv.
"""

from __future__ import annotations

import sys
import types

import pytest

from src.config.schemas.model_configs import MODEL_CONFIG_ROUTES
from src.workflows.forecasting.modeling import (
    ZERO_SHOT_INFERENCE_MODEL_TYPES,
    ModelFactory,
    create_model_and_config,
)

#: Model type -> (package, config class, forecaster class) the factory imports.
FACTORY_IMPORTS: dict[str, tuple[str, str, str]] = {
    "cgm_jepa": ("cgm_jepa", "CgmJepaConfig", "CgmJepaForecaster"),
    "chronos2": ("chronos2", "Chronos2Config", "Chronos2Forecaster"),
    "deepar": ("deepar", "DeepARConfig", "DeepARForecaster"),
    "moirai": ("moirai", "MoiraiConfig", "MoiraiForecaster"),
    "moirai2": ("moirai2", "Moirai2Config", "Moirai2LoraForecaster"),
    "moment": ("moment", "MomentConfig", "MomentForecaster"),
    "patchtst": ("patchtst", "PatchTSTConfig", "PatchTSTForecaster"),
    "tft": ("tft", "TFTConfig", "TFTForecaster"),
    "tide": ("tide", "TiDEConfig", "TiDEForecaster"),
    "timegrad": ("timegrad", "TimeGradConfig", "TimeGradForecaster"),
    "timesfm": ("timesfm", "TimesFMConfig", "TimesFMForecaster"),
    "timesfm3": ("timesfm3", "TimesFM3Config", "TimesFM3Forecaster"),
    "toto": ("toto", "TotoConfig", "TotoForecaster"),
    "tsmixer": ("tsmixer", "TSMixerConfig", "TSMixerForecaster"),
    "ttm": ("ttm", "TTMConfig", "TTMForecaster"),
}

#: Models whose schema has a learning rate.
LEARNING_RATE_MODELS = sorted(
    name
    for name, route in MODEL_CONFIG_ROUTES.items()
    if "learning_rate" in route.schema_type.model_fields
)


#: Lengths every model accepts (CGM-JEPA needs whole hours of context).
LENGTHS = {"context_length": 288, "forecast_length": 24}


def _install_stand_in(monkeypatch: pytest.MonkeyPatch, model_type: str) -> None:
    package, config_name, forecaster_name = FACTORY_IMPORTS[model_type]

    class StandInConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class StandInForecaster:
        def __init__(self, config):
            self.config = config

    module = types.ModuleType(f"src.models.{package}")
    setattr(module, config_name, StandInConfig)
    setattr(module, forecaster_name, StandInForecaster)
    monkeypatch.setitem(sys.modules, f"src.models.{package}", module)


def _schema_default(model_type: str) -> float:
    field = MODEL_CONFIG_ROUTES[model_type].schema_type.model_fields["learning_rate"]
    return float(field.default)


def test_every_model_with_a_learning_rate_is_covered() -> None:
    assert set(LEARNING_RATE_MODELS) <= set(FACTORY_IMPORTS)


@pytest.mark.parametrize("model_type", LEARNING_RATE_MODELS)
def test_a_requested_learning_rate_reaches_the_model(
    monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    _install_stand_in(monkeypatch, model_type)
    config = ModelFactory.create_finetune_config(
        model_type=model_type, learning_rate=0.0123, **LENGTHS
    )
    model = ModelFactory.create_model(config)
    assert model.config.learning_rate == pytest.approx(0.0123)


@pytest.mark.parametrize("model_type", LEARNING_RATE_MODELS)
def test_a_yaml_learning_rate_reaches_the_model(
    monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    _install_stand_in(monkeypatch, model_type)
    config = ModelFactory.create_finetune_config(
        model_type=model_type, extra_config={"learning_rate": 0.0123}, **LENGTHS
    )
    model = ModelFactory.create_model(config)
    assert model.config.learning_rate == pytest.approx(0.0123)


@pytest.mark.parametrize("model_type", LEARNING_RATE_MODELS)
def test_without_a_learning_rate_the_model_default_applies(
    monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    _install_stand_in(monkeypatch, model_type)
    model = ModelFactory.create_model(
        ModelFactory.create_finetune_config(model_type=model_type, **LENGTHS)
    )
    assert model.config.learning_rate == pytest.approx(_schema_default(model_type))


@pytest.mark.parametrize(
    "model_type",
    [m for m in LEARNING_RATE_MODELS if m not in ZERO_SHOT_INFERENCE_MODEL_TYPES],
)
def test_create_model_and_config_passes_the_learning_rate(
    monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    """The nocturnal HPO builds trial models this way."""
    _install_stand_in(monkeypatch, model_type)
    _, config = create_model_and_config(model_type, learning_rate=0.0123, **LENGTHS)
    assert config.learning_rate == pytest.approx(0.0123)
