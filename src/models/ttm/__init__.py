"""
TTM (TinyTimeMixer) model implementation.

This package provides a unified interface for TTM models following the
base TSFM framework.
"""

from typing import TYPE_CHECKING, Any

from .config import TTMConfig

if TYPE_CHECKING:
    from .model import TTMForecaster

__all__ = [
    "TTMForecaster",
    "TTMConfig",
]


def __getattr__(name: str) -> Any:
    """Import the model on first use: it needs tsfm_public, the config does not."""
    if name == "TTMForecaster":
        from .model import TTMForecaster

        return TTMForecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
