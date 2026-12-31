"""
Moment configuration classes.

This module provides configuration classes specific to Moment models,
extending the base model configuration with Moment-specific parameters.
"""

from dataclasses import fields
from typing import Any, Dict, Optional

import torch

from ..base import ModelConfig, TrainingBackend

#: The losses MOMENT can train on, by their ``loss_function`` name. They are of
#: the forecast in glucose units, so huber turns linear at an error of 1 mmol/L.
LOSS_FUNCTIONS: Dict[str, type[torch.nn.Module]] = {
    "mse": torch.nn.MSELoss,
    "mae": torch.nn.L1Loss,
    "huber": torch.nn.HuberLoss,
}


class MomentConfig(ModelConfig):
    """Extended configuration class for Moment-specific parameters.

    Inherits from ModelConfig and adds Moment-specific attributes.

    Attributes:
        model_type: Always "moment" for this configuration.
        model_path: HuggingFace model identifier or local path.
        context_length: Input sequence length (lookback window).
        forecast_length: Output prediction horizon.
        freeze_backbone: Whether fine-tuning leaves MOMENT's patch embedding
            and encoder as pretrained and trains the output layer only. True
            unless given. False trains every part of the model.
        loss_function: What fine-tuning minimizes, and picks the best epoch by:
            "mse" (the default), "mae" or "huber".
        fp16: Whether fine-tuning on a GPU uses mixed precision. True unless
            given. On the CPU, and to forecast, MOMENT uses full precision.
        covariate_cols: Optional list of covariate columns to stack with
            target as additional input channels.
    """

    def __init__(self, **kwargs):
        """Initialize Moment configuration.

        Args:
            **kwargs: Configuration parameters including:
                - model_path (str): Model identifier or path
                - context_length (int): Input sequence length
                - forecast_length (int): Output prediction horizon
                - freeze_backbone (bool): Train the output layer only
                - learning_rate (float): Learning rate
                - batch_size (int): Training batch size
                - num_epochs (int): Number of training epochs
                - loss_function (str): "mse", "mae" or "huber"
                - fp16 (bool): Fine-tune in mixed precision on a GPU
        """
        # Extract Moment-specific parameters before calling parent
        moment_specific_params = {
            "covariate_cols",
            "window_stride",
            "max_train_windows",
        }

        # Filter out Moment-specific params from kwargs for parent class
        valid_base_fields = {f.name for f in fields(ModelConfig)}
        unknown = sorted(set(kwargs) - valid_base_fields - moment_specific_params)
        if unknown:
            # Also what stops a saved config with a removed setting from
            # loading as if the setting had never been there.
            raise TypeError(
                f"MomentConfig has no setting(s) {unknown}. A config saved with "
                "a setting that no longer exists cannot be loaded."
            )
        base_kwargs = {
            k
            for k in kwargs.keys()
            if k not in moment_specific_params and k in valid_base_fields
        }

        base_kwargs = {k: kwargs[k] for k in base_kwargs}
        base_kwargs.setdefault("model_path", "AutonLab/MOMENT-1-small")
        base_kwargs.setdefault("freeze_backbone", True)

        # Call parent with filtered kwargs
        super().__init__(**base_kwargs)
        if self.loss_function not in LOSS_FUNCTIONS:
            raise ValueError(
                f"loss_function must be one of {sorted(LOSS_FUNCTIONS)}, "
                f"got {self.loss_function!r}"
            )

        # Set Moment-specific parameters
        self.model_type = "moment"

        self.covariate_cols = kwargs.get("covariate_cols", [])
        # Training windows: the step between them (None: one forecast length)
        # and the most to train on, drawn at random from all series, and to pick
        # the best epoch by (None: every window).
        self.window_stride: Optional[int] = kwargs.get("window_stride")
        self.max_train_windows: Optional[int] = kwargs.get("max_train_windows")

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary (JSON-serializable).

        Returns:
            Dictionary representation of the configuration.
        """
        base_dict = super().to_dict()
        base_dict.update(
            {
                "covariate_cols": list(self.covariate_cols or []),
                "window_stride": self.window_stride,
                "max_train_windows": self.max_train_windows,
            }
        )
        return base_dict


def create_default_moment_config(**kwargs) -> MomentConfig:
    """Create a default Moment configuration for zero-shot inference.

    Args:
        **kwargs: Override default parameters.

    Returns:
        MomentConfig instance with default settings.
    """
    defaults = {
        "model_path": "AutonLab/MOMENT-1-large",
        "context_length": 512,
        "forecast_length": 96,
        "batch_size": 32,
        "learning_rate": 1e-4,
        "num_epochs": 10,
    }
    defaults.update(kwargs)
    return MomentConfig(**defaults)


def create_moment_fine_tuning_config(**kwargs) -> MomentConfig:
    """Create a Moment configuration for fine-tuning.

    Like every ``MomentConfig`` it trains the output layer only, unless
    ``freeze_backbone=False`` is given.

    Args:
        **kwargs: Override default parameters.

    Returns:
        MomentConfig instance with fine-tuning settings.
    """
    defaults = {
        "model_path": "AutonLab/MOMENT-1-large",
        "context_length": 512,
        "forecast_length": 96,
        "training_backend": TrainingBackend.PYTORCH,  # Fine-tuning uses custom PyTorch training loop (not HF Trainer)
        "learning_rate": 5e-5,
        "batch_size": 16,
        "num_epochs": 20,
    }
    defaults.update(kwargs)
    return MomentConfig(**defaults)


def create_moment_zero_shot_config(**kwargs) -> MomentConfig:
    """Create a Moment configuration for zero-shot inference.

    Args:
        **kwargs: Override default parameters.

    Returns:
        MomentConfig instance with zero-shot settings.
    """
    defaults = {
        "model_path": "AutonLab/MOMENT-1-large",
        "context_length": 512,
        "forecast_length": 96,
        "training_mode": "zero_shot",  # Use training_mode string like TTM
        "training_backend": TrainingBackend.TRANSFORMERS,
        "batch_size": 64,
    }
    defaults.update(kwargs)
    return MomentConfig(**defaults)
