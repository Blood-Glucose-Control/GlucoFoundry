"""
Moirai model implementation.

This package provides a unified interface for Moirai models following the
base TSFM framework.
"""

from typing import TYPE_CHECKING, Any

from .config import (
    MoiraiConfig,
    MoiraiDataConfig,
    MoiraiTrainingConfig,
    create_default_moirai_config,
    create_moirai_fine_tuning_config,
    create_moirai_zero_shot_config,
)

if TYPE_CHECKING:
    from .model import MoiraiForecaster

__all__ = [
    "MoiraiForecaster",
    "MoiraiConfig",
    "MoiraiTrainingConfig",
    "MoiraiDataConfig",
    "create_default_moirai_config",
    "create_moirai_fine_tuning_config",
    "create_moirai_zero_shot_config",
]


def __getattr__(name: str) -> Any:
    """Import the model on first use: it needs uni2ts and gluonts, the config does not."""
    if name == "MoiraiForecaster":
        from .model import MoiraiForecaster

        return MoiraiForecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
