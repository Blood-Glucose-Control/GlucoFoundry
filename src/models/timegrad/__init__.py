"""TimeGrad model implementation."""

from typing import TYPE_CHECKING, Any

from .config import TimeGradConfig

if TYPE_CHECKING:
    from .model import TimeGradForecaster

__all__ = ["TimeGradConfig", "TimeGradForecaster"]


def __getattr__(name: str) -> Any:
    """Import the model on first use: it needs pytorchts and gluonts, the config does not."""
    if name == "TimeGradForecaster":
        from .model import TimeGradForecaster

        return TimeGradForecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
