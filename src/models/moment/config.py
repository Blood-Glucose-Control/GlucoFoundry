"""
Moment configuration classes.

This module provides configuration classes specific to Moment models,
extending the base model configuration with Moment-specific parameters.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional

from ..base import ModelConfig, TrainingBackend


@dataclass
class MomentTrainingConfig:
    """Moment-specific training configuration.

    Contains training parameters specific to Moment models that are not part
    of the base ModelConfig.

    Whether the backbone is frozen is not set here: it is the top-level
    ``freeze_backbone`` of ``MomentConfig``.

    Attributes:
        loss_function: Loss function for training. Options: "mse", "mae",
            "huber", or "custom".
        scaler_type: Data normalization method. Options: "standard", "minmax",
            or "robust".
    """

    # Custom Moment loss functions
    loss_function: str = "mse"  # "mse", "mae", "huber", "custom"

    # Moment preprocessing
    scaler_type: str = "standard"  # "standard", "minmax", "robust"


@dataclass
class MomentDataConfig:
    """Moment-specific data configuration.

    Contains data preprocessing and feature configuration specific to Moment
    models, particularly for blood glucose forecasting applications.

    Attributes:
        split_config: Dictionary defining train/val/test split ratios.
            Must sum to 1.0. Example: {"train": 0.7, "val": 0.2, "test": 0.1}.
        num_input_channels: Number of input feature channels.
        num_output_channels: Number of output prediction channels.
        prediction_filter_length: Optional filter length for predictions.
            If None, uses full forecast_length.
    """

    # Data splitting
    split_config: Dict[str, float] | None = None
    # Data preprocessing
    num_input_channels: int = 5
    num_output_channels: int = 1
    prediction_filter_length: Optional[int] = None

    def __post_init__(self):
        if self.split_config is None:
            self.split_config = {"train": 0.7, "val": 0.2, "test": 0.1}


def _nested_config(config_type: type, name: str, given: Any) -> Any:
    """Build one of MomentConfig's nested configs from what was given for it.

    A key the nested config does not have is an error that names it, as an
    unknown top-level setting is.
    """
    if given is None:
        return config_type()
    if not isinstance(given, dict):
        return given
    unknown = sorted(set(given) - {f.name for f in fields(config_type)})
    if unknown:
        raise TypeError(
            f"MomentConfig has no setting(s) {[f'{name}.{key}' for key in unknown]}. "
            "A config saved with a setting that no longer exists cannot be loaded."
        )
    return config_type(**given)


class MomentConfig(ModelConfig):
    """Extended configuration class for Moment-specific parameters.

    Inherits from ModelConfig and adds Moment-specific attributes for training,
    data preprocessing, and model architecture configuration.

    Attributes:
        model_type: Always "moment" for this configuration.
        model_path: HuggingFace model identifier or local path.
        context_length: Input sequence length (lookback window).
        forecast_length: Output prediction horizon.
        freeze_backbone: Whether fine-tuning leaves MOMENT's patch embedding
            and encoder as pretrained and trains the output layer only. True
            unless given. False trains every part of the model.
        covariate_cols: Optional list of covariate columns to stack with
            target as additional input channels.
        training_config: Moment-specific training parameters.
        data_config: Moment-specific data configuration.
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
        """
        # Extract Moment-specific parameters before calling parent
        moment_specific_params = {
            "covariate_cols",
            "training_config",
            "data_config",
            "target_col",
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

        # Set Moment-specific parameters
        self.model_type = "moment"

        self.covariate_cols = kwargs.get("covariate_cols", [])
        self.target_col: str = kwargs.get("target_col", "bg_mM")
        # Training windows: the step between them (None: one forecast length)
        # and the most that are built.
        self.window_stride: Optional[int] = kwargs.get("window_stride")
        self.max_train_windows: int = kwargs.get("max_train_windows", 2048)

        # Initialize Moment-specific configs (support dicts from checkpoint JSON)
        self.training_config: MomentTrainingConfig = _nested_config(
            MomentTrainingConfig, "training_config", kwargs.get("training_config")
        )
        self.data_config: MomentDataConfig = _nested_config(
            MomentDataConfig, "data_config", kwargs.get("data_config")
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary (JSON-serializable).

        Returns:
            Dictionary representation of the configuration.
        """
        base_dict = super().to_dict()
        base_dict.update(
            {
                "covariate_cols": list(self.covariate_cols or []),
                "target_col": self.target_col,
                "window_stride": self.window_stride,
                "max_train_windows": self.max_train_windows,
                "training_config": asdict(self.training_config),
                "data_config": asdict(self.data_config),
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
