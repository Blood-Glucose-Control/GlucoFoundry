"""Build and load models from the model registry.

A model is built from the settings the caller gives and, for the rest, the
defaults in the model's schema. The factory holds no defaults of its own and
no per-model code: the registry says which schema and model class a model type
uses, and the model class names its config class.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from ...config.schemas import (
    build_model_runtime_config,
    get_model_entry,
    load_yaml_as_schema,
)

logger = logging.getLogger(__name__)

#: Batch size for prediction when none is given. Never a training default, and
#: not used for a model with its own prediction batch size, ``eval_batch_size``.
INFERENCE_BATCH_SIZE = 2048


def load_model_config_from_yaml(
    config_path: str, model_type: str, *, explicit_only: bool = False
) -> Dict[str, Any]:
    """Load a model config override dictionary from YAML.

    The result includes the schema's defaults for settings the YAML omits.
    ``explicit_only=True`` leaves those out, for callers that must tell a
    setting the YAML makes from one it doesn't (e.g. overrides of a checkpoint's
    trained config).
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Model config file not found: {config_path}")

    schema_type = get_model_entry(model_type).schema_type
    validated = load_yaml_as_schema(config_file, schema_type)
    config = validated.model_dump(exclude_none=True, exclude_unset=explicit_only)
    logger.info(
        "Validated model config with schema %s for model_type=%s",
        schema_type.__name__,
        model_type,
    )

    logger.info(f"Loaded model config from: {config_path}")
    logger.info(f"  Parameters specified: {len(config)}")
    for key, value in config.items():
        logger.info(f"    {key}: {value}")
    return config


def declared_settings(model_type: str, settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The *settings* that the model's schema declares.

    For values a workflow sets for every model, such as the device flags,
    which only some models take. Never use it on settings the user gave: one
    the schema does not declare must fail, not be dropped.
    """
    fields = get_model_entry(model_type).schema_type.model_fields
    return {name: value for name, value in settings.items() if name in fields}


def zero_shot_settings(model_type: str) -> Dict[str, Any]:
    """Settings that make a pretrained model predict without fitting.

    Empty for a model that is not pretrained.
    """
    if not get_model_entry(model_type).zero_shot:
        return {}
    return declared_settings(
        model_type,
        {"training_mode": "zero_shot", "freeze_backbone": True, "num_epochs": 0},
    )


def _inference_defaults(model_type: str) -> Dict[str, Any]:
    """The batch size to predict with, for a model that has only one.

    A model that declares ``eval_batch_size`` predicts with that, and its
    ``batch_size`` is for training: both keep the model's own defaults.
    """
    if declared_settings(model_type, {"eval_batch_size": None}):
        return {}
    return declared_settings(model_type, {"batch_size": INFERENCE_BATCH_SIZE})


def _validated(
    model_type: str, settings: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    """*settings* over the schema's defaults.

    A setting given as ``None`` counts as not given. A setting the schema does
    not declare, or a value it does not allow, is an error.
    """
    given = {
        name: value for name, value in (settings or {}).items() if value is not None
    }
    return build_model_runtime_config(model_type, given)


def create_model(model_type: str, settings: Optional[Mapping[str, Any]] = None) -> Any:
    """Build a new model of *model_type* from *settings*."""
    validated = _validated(model_type, settings)
    forecaster = get_model_entry(model_type).forecaster_class()
    return forecaster(forecaster.config_class(**validated))


def load_model(
    model_type: str,
    checkpoint: str,
    settings: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Load a saved model of *model_type* from *checkpoint*.

    The *settings* are validated for every model. Whether they are then used
    depends on the model: see ``ModelEntry.load_with_config``.
    """
    entry = get_model_entry(model_type)
    validated = _validated(model_type, settings)
    forecaster = entry.forecaster_class()
    if entry.load_with_config:
        return forecaster.load(checkpoint, forecaster.config_class(**validated))
    return forecaster.load(checkpoint)


def _set_config_attr_if_present(config: Any, field: str, value: Any) -> None:
    if hasattr(config, field):
        setattr(config, field, value)


def _apply_checkpoint_overrides(config: Any, overrides: Dict[str, Any]) -> None:
    """Apply inference-safe overrides to a loaded checkpoint config."""
    if "batch_size" in overrides:
        _set_config_attr_if_present(config, "batch_size", overrides["batch_size"])

    if "forecast_length" in overrides and hasattr(config, "forecast_length"):
        requested = int(overrides["forecast_length"])
        current = int(getattr(config, "forecast_length"))
        if requested <= current:
            logger.info("Overriding forecast_length: %s -> %s", current, requested)
            setattr(config, "forecast_length", requested)
        else:
            logger.warning(
                "Cannot increase forecast_length beyond trained value (%s). "
                "Using saved value.",
                current,
            )

    if "context_length" in overrides and hasattr(config, "context_length"):
        requested = int(overrides["context_length"])
        current = int(getattr(config, "context_length"))
        if requested != current:
            logger.warning(
                "context_length mismatch: requested %s, model trained with %s. "
                "Using saved value.",
                requested,
                current,
            )

    for attr_name, value in overrides.items():
        if attr_name in {
            "model_type",
            "batch_size",
            "forecast_length",
            "context_length",
        }:
            continue
        _set_config_attr_if_present(config, attr_name, value)


def create_model_and_config(
    model_type: str,
    /,
    checkpoint: Optional[str] = None,
    **settings: Any,
) -> Tuple[Any, Any]:
    """A model ready to predict, and its config.

    With a *checkpoint* the saved model is loaded. Without one, a pretrained
    model is built for zero-shot prediction and any other model is built to be
    trained.

    A setting the model's schema does not declare is an error on every route.

    A zero-shot model only predicts, so it gets ``INFERENCE_BATCH_SIZE`` unless
    a batch size is given. So does a loaded model whose ``load()`` takes a
    config (``ModelEntry.load_with_config``), except the Moirai models, which
    restore their saved config all the same. Any other loaded model keeps the
    config saved with it: the given settings are set on that config, and its
    batch size stays as saved unless one is given.

    A model with an ``eval_batch_size`` predicts with that setting, and never
    gets ``INFERENCE_BATCH_SIZE``.
    """
    given = {name: value for name, value in settings.items() if value is not None}
    for_inference = {**_inference_defaults(model_type), **given}

    if checkpoint:
        model = load_model(model_type, checkpoint, for_inference)
        _apply_checkpoint_overrides(model.config, given)
    elif get_model_entry(model_type).zero_shot:
        model = create_model(
            model_type, {**for_inference, **zero_shot_settings(model_type)}
        )
    else:
        model = create_model(model_type, given)
    return model, model.config
