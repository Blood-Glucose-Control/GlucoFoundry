"""Every model names its settings the same way (#242).

Covariates are ``covariate_cols`` and the target is ``target_col`` for every
model, in both the YAML schema and the runtime config class. The older
``input_features`` / ``target_features`` names are gone, without aliases.

Config classes are imported from their model packages. A model whose package
is not installed in the running venv is skipped, so run this file in each
model venv as well as the main one to check every model.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import sys
from typing import Any

import pytest
from pydantic import BaseModel

from experiments.nocturnal.covariates import MODEL_PROPERTIES
from src.config.schemas.model_configs import MODEL_CONFIG_ROUTES
from src.data.models import ColumnNames

RETIRED_FIELDS = ("input_features", "target_features")

#: Runtime config class of each model type: (module, class name).
CONFIG_CLASSES: dict[str, tuple[str, str]] = {
    "baselines": ("src.models.baselines.config", "BaselinesConfig"),
    "cgm_jepa": ("src.models.cgm_jepa.config", "CgmJepaConfig"),
    "chronos2": ("src.models.chronos2.config", "Chronos2Config"),
    "deepar": ("src.models.deepar.config", "DeepARConfig"),
    "gbm": ("src.models.gbm.config", "GBMConfig"),
    "moirai": ("src.models.moirai.config", "MoiraiConfig"),
    "moirai2": ("src.models.moirai2.model", "Moirai2Config"),
    "moment": ("src.models.moment.config", "MomentConfig"),
    "naive_baseline": ("src.models.naive_baseline.config", "NaiveBaselineConfig"),
    "patchtst": ("src.models.patchtst.config", "PatchTSTConfig"),
    "statistical": ("src.models.statistical.config", "StatisticalConfig"),
    "sundial": ("src.models.sundial.config", "SundialConfig"),
    "tft": ("src.models.tft.config", "TFTConfig"),
    "tide": ("src.models.tide.config", "TiDEConfig"),
    "timegrad": ("src.models.timegrad.config", "TimeGradConfig"),
    "timesfm": ("src.models.timesfm.config", "TimesFMConfig"),
    "timesfm3": ("src.models.timesfm3.config", "TimesFM3Config"),
    "toto": ("src.models.toto.config", "TotoConfig"),
    "tsmixer": ("src.models.tsmixer.config", "TSMixerConfig"),
    "ttm": ("src.models.ttm.config", "TTMConfig"),
}

#: Models that consume past covariates.
COVARIATE_MODELS = sorted(
    name
    for name, props in MODEL_PROPERTIES.items()
    if props["supports_past_covariates"]
)


def config_class(model_type: str) -> type:
    """The model's runtime config class, or skip if its package is missing."""
    module_name, class_name = CONFIG_CLASSES[model_type]
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        # A model package's __init__ also imports the model, which may need a
        # package this venv lacks. The config module itself was still
        # imported, and is usable, when only the model import failed.
        module = sys.modules.get(module_name)
        if module is None:
            pytest.skip(f"{model_type} config needs a package this venv lacks: {exc}")
    return getattr(module, class_name)


def _schema_fields(model_type: str) -> dict[str, Any]:
    return MODEL_CONFIG_ROUTES[model_type].schema_type.model_fields


def test_every_schema_route_has_a_config_class() -> None:
    assert set(CONFIG_CLASSES) == set(MODEL_CONFIG_ROUTES)


def test_every_covariate_model_has_a_schema() -> None:
    assert set(COVARIATE_MODELS) <= set(MODEL_CONFIG_ROUTES)


@pytest.mark.parametrize("model_type", sorted(MODEL_CONFIG_ROUTES))
def test_every_schema_rejects_settings_it_does_not_declare(model_type: str) -> None:
    """A retired or misspelt setting fails; it is never ignored or translated."""
    assert MODEL_CONFIG_ROUTES[model_type].schema_type.model_config["extra"] == "forbid"
    with pytest.raises(ValueError, match="not_a_setting"):
        MODEL_CONFIG_ROUTES[model_type].runtime_adapter({"not_a_setting": 1})


@pytest.mark.parametrize("model_type", sorted(MODEL_CONFIG_ROUTES))
def test_no_schema_declares_a_retired_feature_field(model_type: str) -> None:
    assert not set(RETIRED_FIELDS) & set(_schema_fields(model_type))


@pytest.mark.parametrize("model_type", COVARIATE_MODELS)
def test_covariate_models_read_covariate_cols(model_type: str) -> None:
    assert "covariate_cols" in _schema_fields(model_type)
    config = config_class(model_type)()
    assert isinstance(config.covariate_cols, list)


@pytest.mark.parametrize("model_type", sorted(CONFIG_CLASSES))
def test_no_config_class_keeps_a_retired_feature_field(model_type: str) -> None:
    config = config_class(model_type)()
    for holder in (config, getattr(config, "data_config", None)):
        for field in RETIRED_FIELDS:
            assert not hasattr(holder, field), f"{type(holder).__name__}.{field}"


def test_ttm_names_its_target_target_col() -> None:
    fields = _schema_fields("ttm")
    assert fields["target_col"].default == ColumnNames.BG.value
    assert config_class("ttm")().target_col == ColumnNames.BG.value


@pytest.mark.parametrize("model_type", sorted(MODEL_CONFIG_ROUTES))
def test_default_covariates_are_known_columns(model_type: str) -> None:
    """A default covariate the data never has is dropped without a word."""
    field = _schema_fields(model_type).get("covariate_cols")
    if field is None:
        pytest.skip(f"{model_type} has no covariate_cols")
    known = {c.value for c in ColumnNames}
    default = field.get_default(call_default_factory=True)
    assert set(default) <= known, sorted(set(default) - known)


# --- Glucose-only by default (#243) -----------------------------------------


@pytest.mark.parametrize("model_type", sorted(MODEL_CONFIG_ROUTES))
def test_every_schema_defaults_to_no_covariates(model_type: str) -> None:
    field = _schema_fields(model_type).get("covariate_cols")
    if field is None:
        pytest.skip(f"{model_type} has no covariate_cols")
    assert field.get_default(call_default_factory=True) == []


@pytest.mark.parametrize("model_type", sorted(CONFIG_CLASSES))
def test_every_config_class_defaults_to_no_covariates(model_type: str) -> None:
    config = config_class(model_type)()
    if not hasattr(config, "covariate_cols"):
        pytest.skip(f"{model_type} has no covariate_cols")
    assert config.covariate_cols == []


# --- One name and one default per setting (#244) ----------------------------

#: Retired names of settings, each with the one name that replaced it.
RETIRED_SETTINGS = {
    "lr": "learning_rate",
    "horizon_length": "forecast_length",
    "checkpoint_path": "model_path",
}

#: Models whose ``checkpoint_path`` is a separate setting (an external
#: fine-tuned ``.ckpt``), not a second name for ``model_path``.
EXTERNAL_CHECKPOINT_MODELS = {"moirai", "moirai2"}


def _retired_for(model_type: str) -> list[str]:
    return [
        old
        for old in RETIRED_SETTINGS
        if not (old == "checkpoint_path" and model_type in EXTERNAL_CHECKPOINT_MODELS)
    ]


@pytest.mark.parametrize("model_type", sorted(MODEL_CONFIG_ROUTES))
def test_no_schema_field_has_an_alias(model_type: str) -> None:
    aliased = {
        name: field.validation_alias
        for name, field in _schema_fields(model_type).items()
        if field.validation_alias is not None or field.alias is not None
    }
    assert aliased == {}


@pytest.mark.parametrize("model_type", sorted(MODEL_CONFIG_ROUTES))
def test_no_schema_declares_a_retired_setting_name(model_type: str) -> None:
    # A schema rejects every setting it does not declare (tested above), so
    # not declaring the old name is what makes a YAML that uses it fail.
    assert not set(_retired_for(model_type)) & set(_schema_fields(model_type))


@pytest.mark.parametrize("model_type", sorted(CONFIG_CLASSES))
def test_no_config_class_keeps_a_retired_setting_name(model_type: str) -> None:
    config = config_class(model_type)()
    for old in _retired_for(model_type):
        assert not hasattr(config, old), f"{type(config).__name__}.{old}"


@pytest.mark.parametrize("model_type", ["tft", "deepar", "patchtst", "tide", "toto"])
def test_models_that_used_lr_read_learning_rate(model_type: str) -> None:
    assert "learning_rate" in _schema_fields(model_type)
    built = config_class(model_type)(
        **MODEL_CONFIG_ROUTES[model_type].runtime_adapter({"learning_rate": 0.0123})
    )
    assert built.learning_rate == pytest.approx(0.0123)


def _comparable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, tuple):
        return list(value)
    return value


@pytest.mark.parametrize("model_type", sorted(CONFIG_CLASSES))
def test_yaml_and_code_defaults_match(model_type: str) -> None:
    """A model built from an empty YAML equals one built in code.

    The YAML path validates through the schema and builds the config class
    from the result, so every schema default must equal the class default.
    Settings the schema leaves as ``None`` are left to the class, which may
    derive them (e.g. ``min_segment_length``).
    """
    cls = config_class(model_type)
    from_code = cls()
    from_yaml = cls(**MODEL_CONFIG_ROUTES[model_type].runtime_adapter({}))
    differ = {
        name: (
            _comparable(getattr(from_yaml, name, "<missing>")),
            _comparable(getattr(from_code, name, "<missing>")),
        )
        for name in _schema_fields(model_type)
    }
    assert {k: v for k, v in differ.items() if v[0] != v[1]} == {}
