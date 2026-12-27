"""Toto model implementation."""

from typing import TYPE_CHECKING, Any

from .config import TotoConfig

if TYPE_CHECKING:
    from .model import TotoForecaster

__all__ = ["TotoConfig", "TotoForecaster"]


def __getattr__(name: str) -> Any:
    """Import the model on first use: it needs toto, the config does not."""
    if name == "TotoForecaster":
        from .model import TotoForecaster

        return TotoForecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
