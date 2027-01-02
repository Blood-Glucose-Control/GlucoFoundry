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
import typing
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


@pytest.mark.parametrize("setting", ["use_tracking_callback", "find_optimal_lr"])
def test_ttm_rejects_settings_it_never_read(setting: str) -> None:
    """TTM accepted these and did nothing with them (#297)."""
    assert setting not in _schema_fields("ttm")
    with pytest.raises(ValueError, match=setting):
        build_model_runtime_config("ttm", {setting: True})
    with pytest.raises(TypeError, match=setting):
        config_class("ttm")(**{setting: True})


@pytest.mark.parametrize(
    "setting",
    [
        "eval_strategy",
        "eval_steps",
        "early_stopping_patience",
        "metric_for_best_model",
        "greater_is_better",
        "save_steps",
    ],
)
def test_ttm_rejects_settings_for_an_evaluation_it_does_not_run(setting: str) -> None:
    """TTM does not evaluate while it trains, and saves once an epoch (#297)."""
    assert setting not in _schema_fields("ttm")
    with pytest.raises(ValueError, match=setting):
        build_model_runtime_config("ttm", {setting: 1})


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_no_config_has_the_evaluation_settings_no_model_reads(model_type: str) -> None:
    """Every checkpoint's config.json listed them, as if they had been used."""
    saved = config_class(model_type)().to_dict()

    unread = {
        "eval_strategy",
        "eval_steps",
        "save_steps",
        "metric_for_best_model",
        "greater_is_better",
    }
    assert not unread & set(saved)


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
    ("toto", "max_steps"),  # 3000 unless num_epochs is given
}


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
        if name not in from_schema
        and (model_type, name) not in DERIVED_BY_THE_CONFIG_CLASS
    }
    assert {name: v for name, v in class_only.items() if v is not None} == {}


def test_toto_trains_for_3000_steps_unless_epochs_are_given() -> None:
    toto = config_class("toto")
    assert toto().max_steps == 3000
    assert toto(num_epochs=2).max_steps is None
    assert toto(num_epochs=2, max_steps=50).max_steps == 50


# --- One name for the sampling interval (#267) ------------------------------


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_no_model_names_the_sampling_interval_resolution_min(model_type: str) -> None:
    """The sampling interval is ``interval_mins``; the older name is rejected."""
    assert "resolution_min" not in _schema_fields(model_type)
    assert not hasattr(config_class(model_type)(), "resolution_min")
    with pytest.raises(ValueError, match="resolution_min"):
        build_model_runtime_config(model_type, {"resolution_min": 5})


def test_ttm_names_its_sampling_interval_interval_mins() -> None:
    assert _schema_fields("ttm")["interval_mins"].default == 5
    assert config_class("ttm")().interval_mins == 5
    settings = build_model_runtime_config("ttm", {"interval_mins": 15})
    assert config_class("ttm")(**settings).interval_mins == 15


def test_ttm_rejects_a_sampling_interval_that_is_not_positive() -> None:
    with pytest.raises(ValueError, match="interval_mins must be positive"):
        config_class("ttm")(interval_mins=0)


# --- Chronos-2's training settings have the shared names (#267) -------------

#: AutoGluon's names. They are used only where the config is handed to AutoGluon.
CHRONOS2_AUTOGLUON_NAMES = ("fine_tune_lr", "fine_tune_steps", "fine_tune_batch_size")

#: ``logging_steps`` had a second name. AutoGluon always trains Chronos-2 with
#: ``min_past=1``, so that setting had no effect.
CHRONOS2_REMOVED_NAMES = ("fine_tune_logging_steps", "min_past")


@pytest.mark.parametrize("name", CHRONOS2_AUTOGLUON_NAMES + CHRONOS2_REMOVED_NAMES)
def test_chronos2_rejects_the_names_it_does_not_use(name: str) -> None:
    """In a YAML, in code, and in a checkpoint's saved config."""
    chronos2 = config_class("chronos2")
    assert name not in _schema_fields("chronos2")
    assert not hasattr(chronos2(), name)
    assert name not in chronos2().to_dict()
    with pytest.raises(ValueError, match=name):
        build_model_runtime_config("chronos2", {name: 1})
    with pytest.raises(TypeError, match=name):
        chronos2(**{name: 1})
    with pytest.raises(TypeError, match=name):
        chronos2.from_dict({name: 1})


def test_chronos2_names_its_training_settings_as_the_other_models_do() -> None:
    """``batch_size`` is the training batch size; prediction has its own."""
    defaults = {
        "learning_rate": 1e-5,
        "max_steps": 15000,
        "batch_size": None,
        "eval_batch_size": None,
        "logging_steps": None,
    }
    fields = _schema_fields("chronos2")
    config = config_class("chronos2")()
    for name, default in defaults.items():
        assert fields[name].default == default, name
        assert getattr(config, name) == default, name

    given = {
        "learning_rate": 3e-5,
        "max_steps": 250,
        "batch_size": 48,
        "eval_batch_size": 96,
        "logging_steps": 20,
    }
    settings = build_model_runtime_config("chronos2", given)
    config = config_class("chronos2")(**settings)
    assert {name: getattr(config, name) for name in given} == given


def test_chronos2_gives_autogluon_its_own_names() -> None:
    """The only place the shared names are translated."""
    config = config_class("chronos2")(
        training_mode="fine_tune",
        learning_rate=3e-5,
        max_steps=250,
        batch_size=48,
        eval_batch_size=96,
        logging_steps=20,
    )

    handed_over = config.get_autogluon_hyperparameters()["Chronos2"]

    assert handed_over["fine_tune_lr"] == 3e-5
    assert handed_over["fine_tune_steps"] == 250
    assert handed_over["fine_tune_batch_size"] == 48
    assert handed_over["batch_size"] == 96
    assert handed_over["fine_tune_trainer_kwargs"] == {
        "logging_strategy": "steps",
        "logging_steps": 20,
    }
    shared = {"learning_rate", "max_steps", "eval_batch_size", "logging_steps"}
    assert not shared & set(handed_over)


def test_chronos2_leaves_unset_batch_sizes_and_logging_to_autogluon() -> None:
    handed_over = config_class("chronos2")().get_autogluon_hyperparameters()
    assert "fine_tune_batch_size" not in handed_over["Chronos2"]
    assert "batch_size" not in handed_over["Chronos2"]
    assert "fine_tune_trainer_kwargs" not in handed_over["Chronos2"]


# --- No setting the model does not read (#297) ------------------------------


def test_tft_has_no_num_outputs() -> None:
    """Nothing read it, and AutoGluon's TFT has no such hyperparameter."""
    tft = config_class("tft")
    assert "num_outputs" not in _schema_fields("tft")
    assert not hasattr(tft(), "num_outputs")
    with pytest.raises(ValueError, match="num_outputs"):
        build_model_runtime_config("tft", {"num_outputs": 1})
    with pytest.raises(TypeError, match="num_outputs"):
        tft(num_outputs=1)


#: Models that always load the same weights, whatever a config says.
FIXED_WEIGHTS = {
    "sundial": "thuml/sundial-base-128m",
    "toto": "Datadog/Toto-Open-Base-1.0",
}


@pytest.mark.parametrize("model_type", sorted(FIXED_WEIGHTS))
def test_a_model_with_fixed_weights_has_no_model_path(model_type: str) -> None:
    """``model_path`` was accepted and never read; now it is rejected.

    Also the name of the weights the model does load, which is what a config
    saved before the change carries.
    """
    cls = config_class(model_type)
    assert "model_path" not in _schema_fields(model_type)
    assert cls().model_path is None
    for value in ("another/model", FIXED_WEIGHTS[model_type]):
        with pytest.raises(ValueError, match="model_path"):
            build_model_runtime_config(model_type, {"model_path": value})
        with pytest.raises(TypeError, match="model_path"):
            cls(model_path=value)
        with pytest.raises(TypeError, match="model_path"):
            cls.from_dict({**cls().to_dict(), "model_path": value})


@pytest.mark.parametrize("model_type", sorted(FIXED_WEIGHTS))
def test_a_saved_config_without_model_path_loads_again(model_type: str) -> None:
    cls = config_class(model_type)
    saved = cls(context_length=144).to_dict()
    assert saved["model_path"] is None
    assert cls.from_dict(saved).to_dict() == saved


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_every_schema_accepts_only_its_own_model_type(model_type: str) -> None:
    """``model_type`` is a ``Literal`` of the registry key, for every model."""
    annotation = _schema_fields(model_type)["model_type"].annotation
    assert typing.get_origin(annotation) is typing.Literal
    assert typing.get_args(annotation) == (model_type,)
    assert build_model_runtime_config(model_type, {"model_type": model_type})
    with pytest.raises(ValueError, match="model_type"):
        build_model_runtime_config(model_type, {"model_type": f"not_{model_type}"})


# --- One way to prepare the training data (#338, #339) ----------------------

#: What ``fit()`` reads, whatever the model, with other values than the default.
SHARED_DATA_SETTINGS = {
    "target_col": ("bg_mM", "glucose"),
    "patient_col": ("patient_id", "who"),
    "time_col": ("datetime", "when"),
    "interval_mins": (5, 15),
    "imputation_threshold_mins": (45, 0),
    "imputation_method": ("linear", "linear"),
    "min_segment_length": (None, 700),
    "early_stopping_participants": (0.1, 0),
    "early_stopping_seed": (42, 7),
}


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_every_model_has_the_shared_data_settings(model_type: str) -> None:
    schema = _schema_fields(model_type)
    config = config_class(model_type)()
    defaults = {name: default for name, (default, _) in SHARED_DATA_SETTINGS.items()}

    assert {name: schema[name].default for name in defaults} == defaults
    assert {name: getattr(config, name) for name in defaults} == defaults


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_every_model_keeps_the_shared_data_settings_it_is_given(
    model_type: str,
) -> None:
    """From the YAML to the config class, and through a saved checkpoint."""
    cls = config_class(model_type)
    given = {name: value for name, (_, value) in SHARED_DATA_SETTINGS.items()}

    config = cls(**build_model_runtime_config(model_type, given))
    reloaded = cls.from_dict(config.to_dict())

    assert {name: getattr(config, name) for name in given} == given
    assert {name: getattr(reloaded, name) for name in given} == given


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("imputation_method", "spline"),
        ("imputation_threshold_mins", -5),
        ("early_stopping_participants", 1.0),
        ("interval_mins", 0),
    ],
)
def test_a_shared_data_setting_out_of_range_is_refused(
    model_type: str, setting: str, value: Any
) -> None:
    with pytest.raises(ValueError, match=setting):
        build_model_runtime_config(model_type, {setting: value})


def test_what_a_model_needs_is_a_context_and_a_forecast() -> None:
    needs = {
        model_type: config_class(model_type)(
            context_length=288, forecast_length=24
        ).required_series_length
        for model_type in MODEL_REGISTRY
    }

    # Naive and Average carry a value forward: one reading and a forecast.
    assert needs.pop("naive_baseline") == 25
    # Toto learns to predict whole patches of 64 steps.
    assert needs.pop("toto") == 352
    assert set(needs.values()) == {312}
