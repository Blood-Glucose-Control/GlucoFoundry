"""Settings given to the workflow factory reach the model (#244).

A learning rate, batch size or epoch count given to the factory reaches the
model's config. When none is given the model's own default applies, so a model
built through the factory trains like one built from its YAML. Every setting a
nocturnal search space tunes reaches the model it is tuned for. Model packages
are replaced by stand-ins, so these tests run in any venv.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import optuna
import pytest

import experiments.nocturnal.hpo as nocturnal_hpo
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
    "gbm": ("gbm", "GBMConfig", "GBMForecaster"),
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
        supports_zero_shot = False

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


# --- Every training setting, not only the learning rate ----------------------

#: Settings the factory takes as arguments of their own.
TRAINING_SETTINGS = ("batch_size", "num_epochs", "learning_rate")

#: Models the factory builds for training, each with a schema.
TRAINABLE_MODELS = sorted(set(FACTORY_IMPORTS) & set(MODEL_CONFIG_ROUTES))


def _schema_fields(model_type: str) -> dict:
    return MODEL_CONFIG_ROUTES[model_type].schema_type.model_fields


@pytest.mark.parametrize("model_type", TRAINABLE_MODELS)
def test_without_training_settings_the_model_defaults_apply(
    monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    """The factory adds no batch size, epoch count or learning rate of its own."""
    _install_stand_in(monkeypatch, model_type)
    model = ModelFactory.create_model(
        ModelFactory.create_finetune_config(model_type=model_type, **LENGTHS)
    )
    fields = _schema_fields(model_type)
    for name in TRAINING_SETTINGS:
        if name not in fields:
            assert not hasattr(model.config, name), name
            continue
        default = fields[name].get_default(call_default_factory=True)
        assert getattr(model.config, name, None) == default, name


@pytest.mark.parametrize("model_type", TRAINABLE_MODELS)
def test_given_training_settings_reach_the_model(
    monkeypatch: pytest.MonkeyPatch, model_type: str
) -> None:
    _install_stand_in(monkeypatch, model_type)
    given = {
        name: value
        for name, value in (
            ("batch_size", 7),
            ("num_epochs", 3),
            ("learning_rate", 0.0123),
        )
        if name in _schema_fields(model_type)
    }
    model = ModelFactory.create_model(
        ModelFactory.create_finetune_config(model_type=model_type, **given, **LENGTHS)
    )
    for name, value in given.items():
        assert getattr(model.config, name) == pytest.approx(value), name


def test_a_loaded_or_zero_shot_model_predicts_in_large_batches() -> None:
    """Prediction, unlike training, has one batch size for every model."""
    from src.workflows.forecasting.modeling import INFERENCE_BATCH_SIZE

    config = ModelFactory.create_zero_shot_config(model_type="chronos2")
    assert config.batch_size == INFERENCE_BATCH_SIZE
    assert ModelFactory.create_finetune_config(model_type="ttm").batch_size is None


def test_chronos2_rejects_a_learning_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chronos-2's rate is ``fine_tune_lr``; another name would be ignored."""
    _install_stand_in(monkeypatch, "chronos2")
    config = ModelFactory.create_finetune_config(
        model_type="chronos2", learning_rate=0.0123, **LENGTHS
    )
    with pytest.raises(ValueError, match="learning_rate"):
        ModelFactory.create_model(config)


#: Nocturnal HPO families whose trial models the factory builds.
SEARCH_SPACE_FAMILIES = sorted(
    path.parent.name
    for path in Path(nocturnal_hpo.__file__).parent.glob("*/search_space.py")
)


def test_every_search_space_family_has_a_stand_in() -> None:
    families = {f for f in SEARCH_SPACE_FAMILIES if f in MODEL_CONFIG_ROUTES}
    assert families and families - {"naive_baseline", "statistical"} <= set(
        FACTORY_IMPORTS
    )


@pytest.mark.parametrize(
    "family", [f for f in SEARCH_SPACE_FAMILIES if f in FACTORY_IMPORTS]
)
def test_every_tuned_setting_reaches_the_model(
    monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """A sweep must not tune a value its model then ignores.

    Sampled several times, because fine-tune and zero-shot points take
    different routes through the factory.
    """
    from experiments.nocturnal.hpo._shared.objective import build_trial_model

    _install_stand_in(monkeypatch, family)
    module = importlib.import_module(f"experiments.nocturnal.hpo.{family}.search_space")
    bounds_cls = next(
        getattr(module, name) for name in dir(module) if name.endswith("Bounds")
    )
    fields = _schema_fields(family)
    for seed in range(12):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
        point = bounds_cls().suggest(study.ask())
        model_kwargs = {**point, "forecast_length": 96}
        if "covariate_cols" in fields:
            model_kwargs["covariate_cols"] = []
        if "past_covariate_dim" in fields:
            model_kwargs["past_covariate_dim"] = 0
        model = build_trial_model(
            family, model_kwargs, fine_tune=point.get("training_mode") == "fine_tune"
        )
        ignored = {
            name: (value, getattr(model.config, name, "<not passed>"))
            for name, value in point.items()
            if value is not None and getattr(model.config, name, None) != value
        }
        assert ignored == {}, f"seed {seed}"
