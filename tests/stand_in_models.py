"""Stand-ins for model classes, so factory tests run in any venv.

A model class needs its model's packages; its config class does not. A
stand-in carries the model's real config class, so everything but the model
itself is the real thing.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import sys
from typing import Any

import pytest

from src.config.schemas.model_configs import MODEL_REGISTRY, ModelEntry
from src.models.base import ModelConfig


def config_class(model_type: str) -> type:
    """The model's config class, imported without the model's packages.

    A model package imports its config module before its model module, so the
    config module is there even when the model's import fails. Two attempts,
    because Moirai 2's config builds on Moirai's.
    """
    return _config_class(MODEL_REGISTRY[model_type].forecaster)


@functools.cache
def _config_class(forecaster: str) -> type:
    module_name = forecaster.partition(":")[0].rpartition(".")[0] + ".config"
    for _ in range(2):
        with contextlib.suppress(ImportError):
            importlib.import_module(module_name)
    module = sys.modules[module_name]
    (found,) = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, ModelConfig)
        and value.__module__ == module_name
    ]
    return found


class StandInForecaster:
    """Takes the place of a model class."""

    config_class: type

    def __init__(self, config: Any) -> None:
        self.config = config
        self.checkpoint: str | None = None

    @classmethod
    def load(cls, checkpoint: str, config: Any = None) -> "StandInForecaster":
        loaded = cls(config)
        loaded.checkpoint = checkpoint
        return loaded


@functools.cache
def _stand_in(forecaster: str) -> type[StandInForecaster]:
    return type(
        "StandInForecaster",
        (StandInForecaster,),
        {"config_class": _config_class(forecaster)},
    )


def use_stand_in_forecasters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the registry hand out stand-ins for the rest of the test."""
    monkeypatch.setattr(
        ModelEntry, "forecaster_class", lambda entry: _stand_in(entry.forecaster)
    )
