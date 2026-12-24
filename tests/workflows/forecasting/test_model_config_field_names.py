"""Every model names its settings the same way (#242).

Covariates are ``covariate_cols`` and the target is ``target_col`` for every
model, in both the YAML schema and the runtime config class. The older
``input_features`` / ``target_features`` names are gone, without aliases.

Config classes are imported without the models' own packages, so every model
is checked in any venv.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Any

import pytest
from pydantic import BaseModel

from experiments.nocturnal.covariates import MODEL_PROPERTIES
from src.config.schemas.model_configs import (
    MODEL_REGISTRY,
    build_model_runtime_config,
)
from src.data.models import ColumnNames
from tests.stand_in_models import config_class

#: Models that consume past covariates.
COVARIATE_MODELS = sorted(
    name
    for name, props in MODEL_PROPERTIES.items()
    if props["supports_past_covariates"]
)


def _schema_fields(model_type: str) -> dict[str, Any]:
    return MODEL_REGISTRY[model_type].schema_type.model_fields


def test_every_covariate_model_has_a_schema() -> None:
    assert set(COVARIATE_MODELS) <= set(MODEL_REGISTRY)


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_every_schema_rejects_settings_it_does_not_declare(model_type: str) -> None:
    """An unknown setting fails; it is never ignored or translated."""
    assert MODEL_REGISTRY[model_type].schema_type.model_config["extra"] == "forbid"
    with pytest.raises(ValueError, match="not_a_setting"):
        build_model_runtime_config(model_type, {"not_a_setting": 1})


@pytest.mark.parametrize("model_type", COVARIATE_MODELS)
def test_covariate_models_read_covariate_cols(model_type: str) -> None:
    assert "covariate_cols" in _schema_fields(model_type)
    config = config_class(model_type)()
    assert isinstance(config.covariate_cols, list)


def test_ttm_names_its_target_target_col() -> None:
    fields = _schema_fields("ttm")
    assert fields["target_col"].default == ColumnNames.BG.value
    assert config_class("ttm")().target_col == ColumnNames.BG.value


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_default_covariates_are_known_columns(model_type: str) -> None:
    """A default covariate the data never has is dropped without a word."""
    field = _schema_fields(model_type).get("covariate_cols")
    if field is None:
        pytest.skip(f"{model_type} has no covariate_cols")
    known = {c.value for c in ColumnNames}
    default = field.get_default(call_default_factory=True)
    assert set(default) <= known, sorted(set(default) - known)


# --- Glucose-only by default (#243) -----------------------------------------


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_every_schema_defaults_to_no_covariates(model_type: str) -> None:
    field = _schema_fields(model_type).get("covariate_cols")
    if field is None:
        pytest.skip(f"{model_type} has no covariate_cols")
    assert field.get_default(call_default_factory=True) == []


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_every_config_class_defaults_to_no_covariates(model_type: str) -> None:
    config = config_class(model_type)()
    if not hasattr(config, "covariate_cols"):
        pytest.skip(f"{model_type} has no covariate_cols")
    assert config.covariate_cols == []


# --- One name and one default per setting (#244) ----------------------------


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_no_schema_field_has_an_alias(model_type: str) -> None:
    aliased = {
        name: field.validation_alias
        for name, field in _schema_fields(model_type).items()
        if field.validation_alias is not None or field.alias is not None
    }
    assert aliased == {}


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


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_yaml_and_code_defaults_match(model_type: str) -> None:
    """A model built from an empty YAML equals one built in code.

    The YAML path validates through the schema and builds the config class
    from the result, so every schema default must equal the class default.
    """
    cls = config_class(model_type)
    from_code = cls()
    from_yaml = cls(**build_model_runtime_config(model_type, {}))
    differ = {
        name: (
            _comparable(getattr(from_yaml, name, "<missing>")),
            _comparable(getattr(from_code, name, "<missing>")),
        )
        for name in _schema_fields(model_type)
    }
    assert {k: v for k, v in differ.items() if v[0] != v[1]} == {}


#: Settings a config class works out from other settings when they are not
#: given, so the schema has no default for them.
DERIVED_BY_THE_CONFIG_CLASS = {
    ("cgm_jepa", "pretrained_repo_id"),  # model_path
    ("moment", "data_config"),  # a nested config with defaults of its own
    ("moment", "training_config"),  # likewise
    ("toto", "max_steps"),  # 3000 unless num_epochs is given
}


def _derived(model_type: str, field: str) -> bool:
    # min_segment_length is context_length + forecast_length for every model.
    return (
        field == "min_segment_length"
        or (model_type, field) in DERIVED_BY_THE_CONFIG_CLASS
    )


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_no_default_is_written_in_the_config_class_alone(model_type: str) -> None:
    """Where the schema has no default, the class has none either.

    Otherwise the default is invisible to the schema, and the test above
    cannot see it drift.
    """
    from_code = config_class(model_type)()
    from_schema = build_model_runtime_config(model_type, {})
    class_only = {
        name: _comparable(getattr(from_code, name, None))
        for name in _schema_fields(model_type)
        if name not in from_schema and not _derived(model_type, name)
    }
    assert {name: v for name, v in class_only.items() if v is not None} == {}


def test_toto_trains_for_3000_steps_unless_epochs_are_given() -> None:
    toto = config_class("toto")
    assert toto().max_steps == 3000
    assert toto(num_epochs=2).max_steps is None
    assert toto(num_epochs=2, max_steps=50).max_steps == 50
