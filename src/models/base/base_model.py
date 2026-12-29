# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Base model framework for Time Series Foundation Models (TSFMs).

This module provides the abstract base classes and utilities for implementing
different time series foundation models in a unified framework.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

# Local imports
from ...data.preprocessing.gap_handling import TrainingData, build_training_data
from ...utils.logging_helper import info_print
from .checkpoint_helpers import (
    _shared_load_checkpoint_bundle,
    _shared_save_checkpoint_bundle,
)


class TrainingBackend(Enum):
    """Training strategy options for different model architectures."""

    TRANSFORMERS = "transformers"  # Uses transformers.Trainer
    PYTORCH = "pytorch"  # Custom PyTorch training loop
    CUSTOM = "custom"  # Model-specific training implementation


@dataclass
class ModelConfig:
    """Configuration class for model architecture and training parameters.

    This dataclass holds all configuration parameters needed to initialize,
    train, and evaluate a time series foundation model.

    Attributes:
        model_type: Identifier for the model type (e.g., "ttm", "chronos2").
        model_path: Path to pre-trained model weights or HuggingFace model ID.
        context_length: Number of historical time steps used as input.
        forecast_length: Number of future time steps to predict.
        d_model: Dimension of the model's hidden representations.
        n_heads: Number of attention heads (for transformer-based models).
        n_layers: Number of transformer/encoder layers.
        dropout: Dropout probability for regularization.
        training_mode: Training approach - "zero_shot", "fine_tune", or "from_scratch".
        freeze_backbone: Whether to freeze pre-trained weights during fine-tuning.
        learning_rate: Learning rate for the optimizer.
        batch_size: Number of samples per training batch.
        num_epochs: Number of training epochs.
        warmup_steps: Number of warmup steps for learning rate scheduler.
        weight_decay: L2 regularization coefficient.
        gradient_clip_val: Maximum gradient norm for clipping.
        logging_steps: Number of steps between logging updates.
        early_stopping_patience: Epochs without improvement before stopping.
        fp16: Whether to use mixed precision (FP16) training.
        dataloader_num_workers: Number of worker processes for data loading.
        use_cpu: Force CPU usage even if GPU is available.
        training_backend: The training framework to use (Transformers, PyTorch, etc.).
        loss_function: Loss function for training - "mse", "mae", "huber", or "pinball".
        target_col: Glucose column of the training table.
        patient_col: Participant column of the training table.
        time_col: Time column of the training table.
        interval_mins: Minutes between two readings.
        imputation_threshold_mins: Longest gap in glucose that ``fit()`` fills.
            It splits the record at longer ones. 0 fills nothing.
        imputation_method: How ``fit()`` fills a gap. Only "linear".
        min_segment_length: Fewest consecutive steps a training series must have.
            None means ``required_series_length``, and it cannot be less.
        early_stopping_participants: Share of the participants ``fit()`` holds
            out for early stopping, in [0, 1). 0 holds out nobody.
        early_stopping_seed: Which participants those are.

    In a study, the gap limit and the two early-stopping settings are the same
    for every model, so set them for the study and not per model.
    """

    # Model architecture
    model_type: str = "base"
    model_path: Optional[str] = None  # Path to pre-trained model
    context_length: int = 512
    forecast_length: int = 96
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.1

    # Model behavior
    training_mode: str = "fine_tune"  # "zero_shot", "fine_tune", "from_scratch"
    freeze_backbone: bool = False

    # Training configuration
    learning_rate: float = 1e-4
    batch_size: int = 64
    num_epochs: int = 10
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    gradient_clip_val: float = 1.0

    logging_steps: int = 100
    early_stopping_patience: int = 10

    # Hardware/Performance
    fp16: bool = True
    dataloader_num_workers: int = 2
    use_cpu: bool = False

    # Training strategy
    training_backend: TrainingBackend = TrainingBackend.TRANSFORMERS

    # Loss function
    loss_function: str = "mse"  # "mse", "mae", "huber", "pinball"

    # Probabilistic forecasting — quantile levels to produce at inference time.
    # None means each model uses its own default (e.g. AutoGluon uses [0.1..0.9]).
    # Set explicitly (e.g. [0.1, 0.2, ..., 0.9]) to control which quantiles are
    # registered at training time and returned by predict_quantiles().
    quantile_levels: Optional[List[float]] = None

    # What fit() does with the participant table before the model sees it.
    target_col: str = "bg_mM"
    patient_col: str = "patient_id"
    time_col: str = "datetime"
    interval_mins: int = 5
    imputation_threshold_mins: int = 45
    imputation_method: str = "linear"
    min_segment_length: Optional[int] = None
    early_stopping_participants: float = 0.1
    early_stopping_seed: int = 42

    @property
    def required_series_length(self) -> int:
        """Fewest consecutive steps the model can train on."""
        return self.context_length + self.forecast_length

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a dictionary.

        Converts all configuration attributes to a dictionary format suitable
        for JSON serialization. Enum values are converted to their string
        representations.

        Returns:
            Dict[str, Any]: Dictionary containing all configuration parameters.
        """
        result = {}
        for k, v in self.__dict__.items():
            # Handle enum values by converting to their string representation
            if hasattr(v, "value"):  # Enum objects have a 'value' attribute
                result[k] = v.value
            else:
                result[k] = v
        return result

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ModelConfig":
        """Create a configuration instance from a dictionary.

        Args:
            config_dict: Dictionary containing configuration parameters.
                Keys should match the attribute names of ModelConfig.

        Returns:
            ModelConfig: New configuration instance with values from the dictionary.

        Raises:
            TypeError: If config_dict contains keys that are not valid attributes.
        """
        d = dict(config_dict)
        if "training_backend" in d and isinstance(d["training_backend"], str):
            d["training_backend"] = TrainingBackend(d["training_backend"])
        return cls(**d)


class BaseTimeSeriesFoundationModel(ABC):
    """
    Abstract base class for all Time Series Foundation Models.

    This class provides the common interface and functionality that all
    time series foundation models should implement, including:
    - Model initialization and configuration
    - Training pipeline management
    - Model saving/loading with metadata
    - Evaluation and metrics computation
    """

    # Subclasses override this to point at their config class so that
    # the base load() can deserialize config.json correctly without
    # each model needing its own load() override.
    config_class: type = ModelConfig
    # Default quantile levels used by predict_quantiles() when neither the caller
    # nor config.quantile_levels specifies a value. Matches the decile grid
    # supported by most pretrained models (e.g. TimesFM's fixed output head).
    DEFAULT_QUANTILE_LEVELS: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def __init__(
        self,
        config: ModelConfig,
    ):
        """
        Initialize the base TSFM.

        Args:
            config: Model configuration
        """
        self.config = config

        # Model and training components
        self.model: Optional[torch.nn.Module] = None
        self.tokenizer = None  # For models that need tokenization

        # Training state
        self.is_fitted = False
        self.training_history = {}
        self.best_metrics = {}

        # Logging
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize model
        self._initialize_model()

    # Properties
    @property
    @abstractmethod
    def training_backend(self) -> TrainingBackend:
        """
        Return the training strategy this model uses.

        Returns:
            TrainingBackend: The training approach for this model
        """
        pass

    @property
    @abstractmethod
    def supports_zero_shot(self) -> bool:
        """
        Check if this model can predict without training (pretrained weights).

        Returns:
            bool: True if the model supports zero-shot prediction, False otherwise
        """
        pass

    @property
    def supports_probabilistic_forecast(self) -> bool:
        """Check if this model can produce calibrated quantile forecasts.

        Returns False by default. Models that handle quantile_levels in
        _predict() should override this to return True.

        Returns:
            bool: True if the model supports quantile_levels parameter, False otherwise
        """
        return False

    # Public API methods
    def predict(
        self,
        data: pd.DataFrame,
        quantile_levels: Optional[List[float]] = None,
        **kwargs,
    ) -> np.ndarray:
        """Make predictions on new data using configured forecast_length.

        Validates that the model is ready for inference, then delegates
        to the model-specific _predict() implementation. Following the
        sktime BaseForecaster pattern (predict -> _predict).

        When quantile_levels is provided, returns probabilistic forecasts
        as quantile trajectories instead of point forecasts. Quantile level
        resolution priority (first non-None wins):
          1. quantile_levels argument passed by the caller
          2. self.config.quantile_levels (set in model config)
          3. self.DEFAULT_QUANTILE_LEVELS ([0.1, 0.2, ..., 0.9])

        Args:
            data: DataFrame with 'bg_mM' column containing the context window.
                  May include additional columns for multivariate models.
            quantile_levels: Quantile levels to return, e.g. [0.1, 0.5, 0.9].
                When None (default), returns point forecasts. When set, returns
                quantile forecasts. For AutoGluon-backed models (Chronos2, TiDE)
                these must be a subset of the levels registered at training time.
            **kwargs: Model-specific options (e.g., batch_size, inverse_scale).

        Returns:
            When quantile_levels is None: np.ndarray of shape (forecast_length,).
            When quantile_levels is set: np.ndarray of shape
                (len(quantile_levels), forecast_length).

        Raises:
            RuntimeError: If the model has not been fitted and does not
                support zero-shot prediction.
            NotImplementedError: If quantile_levels is set but the model does
                not support probabilistic forecasting.
            ValueError: If data contains multiple episode IDs. Use
                predict_batch() for multi-episode panels.
        """
        if not self.is_fitted and not self.supports_zero_shot:
            raise RuntimeError(
                f"{self.__class__.__name__} requires training before prediction. "
                f"Call fit() or load() first."
            )
        if "episode_id" in data.columns and data["episode_id"].nunique() > 1:
            raise ValueError(
                "predict() handles a single episode. "
                "Use predict_batch() for multi-episode panels."
            )
        if quantile_levels is not None:
            if not self.supports_probabilistic_forecast:
                raise NotImplementedError(
                    f"{self.__class__.__name__} does not support probabilistic "
                    f"forecasting. Use predict() without quantile_levels for "
                    f"point forecasts."
                )
            resolved_levels = (
                quantile_levels
                or self.config.quantile_levels
                or self.DEFAULT_QUANTILE_LEVELS
            )
            return self._predict(data, quantile_levels=resolved_levels, **kwargs)
        return self._predict(data, **kwargs)

    # Abstract methods that child classes must implement
    ## Abstract public API methods
    @abstractmethod
    def _predict(
        self,
        data: pd.DataFrame,
        quantile_levels: Optional[List[float]] = None,
        **kwargs,
    ) -> np.ndarray:
        """Model-specific prediction logic.

        Subclasses implement this instead of predict(). Inputs are
        guaranteed to be valid (model is either fitted or supports
        zero-shot inference).

        Args:
            data: DataFrame with 'bg_mM' column containing the context window.
                  May include additional columns for multivariate models.
            quantile_levels: When None, return point forecasts as shape
                (forecast_length,). When set, return quantile forecasts as
                shape (len(quantile_levels), forecast_length). Models that
                don't support probabilistic forecasting can ignore this
                parameter — the base class guards against it being set on
                unsupported models.
            **kwargs: Model-specific options (e.g., batch_size, inverse_scale).

        Returns:
            When quantile_levels is None: np.ndarray of shape (forecast_length,).
            When quantile_levels is set: np.ndarray of shape
                (len(quantile_levels), forecast_length).
        """
        pass

    def predict_batch(
        self,
        data: pd.DataFrame,
        episode_col: str = "episode_id",
        quantile_levels: Optional[List[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """Make predictions for multiple episodes in a panel DataFrame.

        Dispatches to _predict_batch(), which models can override for
        GPU-efficient native batching. The default implementation loops
        sequentially over episodes using predict().

        When quantile_levels is provided, returns probabilistic forecasts.
        Quantile level resolution follows the same priority as predict().

        Args:
            data: Flat DataFrame with an ``episode_col`` column identifying
                episodes. Each episode's rows should match what predict()
                accepts (same columns, same format).
            episode_col: Column name identifying episodes. Defaults to
                "episode_id" (the project's standard episode identifier).
            quantile_levels: Quantile levels to return, e.g. [0.1, 0.5, 0.9].
                When None (default), returns point forecasts. When set,
                returns quantile forecasts per episode.

        Returns:
            Dict mapping episode ID (as str) to numpy forecast array.
            When quantile_levels is None: each value has shape (forecast_length,).
            When quantile_levels is set: each value has shape
                (len(quantile_levels), forecast_length).
        """
        if not self.is_fitted and not self.supports_zero_shot:
            raise RuntimeError(
                f"{self.__class__.__name__} requires training before prediction. "
                f"Call fit() or load() first."
            )

        if episode_col not in data.columns:
            raise ValueError(
                f"Column '{episode_col}' not found in data. "
                f"Available columns: {list(data.columns)}"
            )

        if quantile_levels is not None:
            if not self.supports_probabilistic_forecast:
                raise NotImplementedError(
                    f"{self.__class__.__name__} does not support probabilistic "
                    f"forecasting. Use predict_batch() without quantile_levels "
                    f"for point forecasts."
                )
            quantile_levels = (
                quantile_levels
                or self.config.quantile_levels
                or self.DEFAULT_QUANTILE_LEVELS
            )

        input_ids = {str(eid) for eid in data[episode_col].unique()}
        if not input_ids:
            return {}

        if quantile_levels is None:
            # Backward-compatible dispatch for model overrides that implement
            # _predict_batch(self, data, episode_col) without quantile_levels.
            results = self._predict_batch(data, episode_col)
        else:
            results = self._predict_batch(data, episode_col, quantile_levels)

        missing = input_ids - set(results.keys())
        if missing:
            self.logger.warning(
                "%d episode(s) produced no predictions: %s",
                len(missing),
                sorted(missing)[:10],
            )

        return results

    def _predict_batch(
        self,
        data: pd.DataFrame,
        episode_col: str,
        quantile_levels: Optional[List[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """Default sequential loop for multi-episode prediction.

        Iterates over grouped episodes and calls predict() for each one.
        Models that support native GPU batching (e.g. Chronos2, TTM) should
        override this method for more efficient inference.

        Args:
            data: Panel DataFrame with an episode_col column.
            episode_col: Column name identifying episodes.
            quantile_levels: When set, passed through to predict() for
                quantile forecasts.

        Returns:
            Dict mapping episode ID (as str) to numpy forecast array.
        """
        results: Dict[str, np.ndarray] = {}
        for ep_id, ep_data in data.groupby(episode_col):
            results[str(ep_id)] = self.predict(ep_data, quantile_levels=quantile_levels)
        return results

    ## Abstract Protected Methods
    @abstractmethod
    def _initialize_model(self) -> None:
        """Initialize the specific model architecture."""
        pass

    @abstractmethod
    def _prepare_training_data(
        self,
        data: TrainingData,
    ) -> Tuple[Any, Optional[Any], Optional[Any]]:
        """
        Turn the training series into what the model's backend takes.

        The series have no gaps and are final: which rows a model may learn from
        is the same for every model, so do not split, fill or drop any here.

        Args:
            data: The series to learn from, and those for early stopping.

        Returns:
            Tuple of (train_input, val_input, aux_eval_data). For
            DataLoader-based backends, the first two values are DataLoaders.
            Custom backends may return backend-native structures instead.
        """
        pass

    @abstractmethod
    def _save_checkpoint(self, output_dir: str) -> None:
        """Save model checkpoint files (weights, optimizer state, etc.) to directory.

        This method should ONLY handle writing checkpoint files. The base class
        save() handles config.json and metadata.json.
        """
        pass

    @abstractmethod
    def _load_checkpoint(self, model_dir: str) -> None:
        """Load model checkpoint files (weights, optimizer state, etc.) from directory.

        This method should ONLY handle reading checkpoint files. The base class
        load() handles config.json and metadata.json.
        """
        pass

    @abstractmethod
    def _train_model(
        self,
        data: TrainingData,
        output_dir: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Model-specific training implementation.

        Args:
            data: The series to learn from, and those for early stopping. The
                latter can be empty; the model then trains without them.
            output_dir: Directory to save outputs
            **kwargs: Additional arguments
        """
        pass

    # Public API (fit, predict, evaluate, save_model, load_model, get_model_info...)
    def fit(
        self,
        train_data: pd.DataFrame,
        output_dir: str = "./output",
        **kwargs,
    ) -> Dict[str, Any]:
        """Fit the model to training data.

        This method orchestrates the complete training pipeline including:
        - Turning the table into series without gaps, the same for every model
        - Calling the model-specific training implementation
        - Saving training metadata

        Args:
            train_data: One row per participant and time, with the config's
                ``patient_col``, ``time_col`` and ``target_col``. Gaps, absent rows
                and rows without glucose are fine: gaps of up to
                ``imputation_threshold_mins`` are filled, and the record is
                split at longer ones. Not modified.
            output_dir: Directory path where model checkpoints, logs, and
                metadata will be saved.
            **kwargs: Additional keyword arguments passed to the model-specific
                training implementation (e.g., resume_from_checkpoint).

        Returns:
            Dict[str, Any]: Dictionary containing training metrics, including
                'train_metrics' and optionally 'test_metrics'.

        Raises:
            TypeError: If train_data is not a DataFrame.
            ValueError: If train_data cannot be put on the time grid, no series
                in it is long enough for the model, or ``min_segment_length``
                is less than the model needs.
        """
        info_print(f"Starting training for {self.__class__.__name__}")
        info_print(f"Training Backend: {self.training_backend.value}")

        config = self.config
        min_length = config.required_series_length
        if config.min_segment_length is not None:
            if config.min_segment_length < min_length:
                raise ValueError(
                    f"min_segment_length is {config.min_segment_length}, but "
                    f"{self.__class__.__name__} needs {min_length} steps. Leave it "
                    f"out to keep every series the model can use."
                )
            min_length = config.min_segment_length
        data = build_training_data(
            train_data,
            min_length=min_length,
            imputation_threshold_mins=config.imputation_threshold_mins,
            imputation_method=config.imputation_method,
            early_stopping_participants=config.early_stopping_participants,
            early_stopping_seed=config.early_stopping_seed,
            interval_mins=config.interval_mins,
            target_col=config.target_col,
            patient_col=config.patient_col,
            time_col=config.time_col,
        )
        info_print(
            f"Training data: {len(data.train)} series of "
            f"{len({s.patient_id for s in data.train})} participants to learn from, "
            f"{len(data.early_stopping)} series of "
            f"{len({s.patient_id for s in data.early_stopping})} for early stopping; "
            f"{data.filled_steps} steps filled, {data.dropped_steps} steps dropped "
            f"in stretches shorter than {min_length}"
        )

        # Let each model handle its own training
        metrics = self._train_model(data, output_dir, **kwargs)

        # Post-training state updates
        self.is_fitted = True
        # Use training_history if provided, otherwise fall back to train_metrics
        self.training_history = metrics.get(
            "training_history", metrics.get("train_metrics", metrics)
        )
        self._save_training_metadata(output_dir, metrics, data)

        info_print("🏁 Training complete!")
        return metrics

    def save(
        self, model_path: str, save_config: bool = True, save_metadata: bool = True
    ) -> None:
        """Save the model and associated metadata to disk.

        Saves configuration and training metadata to JSON files. Child classes
        must override this method to implement actual model weight saving.

        Args:
            model_path: Directory path where the model will be saved.
            save_config: Whether to save the model configuration to config.json.
            save_metadata: Whether to save training metadata to metadata.json.

        Note:
            Child classes should call super().save() first to save
            configuration and metadata, then save model-specific weights
            via _save_checkpoint().
        """
        metadata_payload: Optional[Dict[str, Any]] = None
        if save_metadata:
            metadata_payload = {
                "model_type": self.__class__.__name__,
                "is_fitted": self.is_fitted,
                "training_history": self.training_history,
                "best_metrics": self.best_metrics,
                "config": self.config.to_dict(),
                "training_backend": self.training_backend.value,
            }
        _shared_save_checkpoint_bundle(
            model_path,
            config_payload=self.config.to_dict() if save_config else None,
            metadata_payload=metadata_payload,
        )

        # Save model-specific checkpoint files (weights, optimizer state, etc.)
        self._save_checkpoint(model_path)

        info_print(f"Model saved to {model_path}")

    @classmethod
    def load(
        cls, model_path: str, config: Optional[ModelConfig] = None
    ) -> "BaseTimeSeriesFoundationModel":
        """
        Load a saved model.

        Args:
            model_path: Directory containing the saved model
            config: Optional config override

        Returns:
            Loaded model instance
        """
        bundle = _shared_load_checkpoint_bundle(model_path)

        # Load config if not provided
        if config is None:
            if bundle.config is None:
                raise ValueError(f"No config found at {bundle.paths.config_json}")
            config = cls.config_class.from_dict(bundle.config)
        if config is None:
            raise ValueError(f"Unable to load model config from {model_path}")

        # Create instance
        instance = cls(config)

        # Load model-specific checkpoint files (weights, optimizer state, etc.)
        info_print(f"Loading model from {model_path}...")
        instance._load_checkpoint(model_path)

        # Load metadata - check both metadata.json (from save_model) and
        # training_metadata.json (from fit) for backward compatibility
        metadata = dict(bundle.metadata)
        if bundle.metadata_path is not None:
            info_print(f"Loaded metadata from {bundle.metadata_path}")
            # Extract training_history from metrics if present
            if "metrics" in metadata and "training_history" in metadata["metrics"]:
                metadata["training_history"] = metadata["metrics"]["training_history"]

        if metadata:
            instance.training_history = metadata.get("training_history", {})
            instance.best_metrics = metadata.get("best_metrics", {})
            # Preserve is_fitted=True if _load_checkpoint() already set it
            # (e.g., Chronos2 loads an AutoGluon predictor). Only override
            # from metadata if the checkpoint didn't set it.
            if not instance.is_fitted:
                instance.is_fitted = metadata.get("is_fitted", False)

        info_print(f"Model loaded from {model_path}")
        return instance

    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive information about the model.

        Returns:
            Dict[str, Any]: Dictionary containing:
                - model_type: Name of the model class.
                - config: Full model configuration as dictionary.
                - is_fitted: Whether the model has been trained.
                - training_backend: The training framework being used.
                - total_parameters: Total number of model parameters (if model exists).
                - trainable_parameters: Number of trainable parameters (if model exists).
                - trainable_percentage: Percentage of parameters that are trainable.
        """
        info = {
            "model_type": self.__class__.__name__,
            "config": self.config.to_dict(),
            "is_fitted": self.is_fitted,
            "training_backend": self.training_backend.value,
        }

        if self.model is not None:
            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )

            info.update(
                {
                    "total_parameters": total_params,
                    "trainable_parameters": trainable_params,
                    "trainable_percentage": 100 * trainable_params / total_params
                    if total_params > 0
                    else 0,
                }
            )

        return info

    ## Training Metadata
    def _get_early_stopping_config(self) -> Dict[str, Any]:
        """Get early stopping configuration for models that support it.

        Returns:
            Dict[str, Any]: Dictionary containing early stopping parameters:
                - patience: Number of epochs without improvement before stopping.
                - threshold: Minimum change to qualify as an improvement.
        """
        return {
            "patience": self.config.early_stopping_patience,
            "threshold": 0.0,
        }

    def _save_training_metadata(
        self, output_dir: str, metrics: Dict[str, Any], data: TrainingData
    ) -> None:
        """Save comprehensive training metadata to a JSON file.

        Captures detailed information about the training run to support:
        - Experiment tracking and comparison
        - Model registry with rich metadata
        - Reproducibility via configuration and git state capture
        - Debugging with complete environment details

        Args:
            output_dir: Directory where training_metadata.json will be saved.
            metrics: Dictionary of training and evaluation metrics to record.
            data: What the model trained on. Its size, what was filled and
                dropped, and the participants held out are recorded.

        Note:
            Git information (commit, branch, dirty state) is captured if
            GitPython is installed and the code is in a git repository.
        """
        # Add additional metadata
        metadata = {
            "model_type": self.__class__.__name__,
            "timestamp": pd.Timestamp.now().isoformat(),
            "metrics": metrics,
            "config": self.config.to_dict(),
            "training_data": {
                "participants": len({s.patient_id for s in data.train}),
                "series": len(data.train),
                "steps": sum(len(s.frame) for s in data.train),
                "filled_steps": data.filled_steps,
                "dropped_steps": data.dropped_steps,
                "early_stopping_series": len(data.early_stopping),
                "early_stopping_participants": data.early_stopping_participants,
            },
        }

        # Add git provenance if available (subprocess-based, no extra deps).
        from ...utils import get_git_branch, get_git_commit_hash, is_git_dirty

        metadata["git_commit"] = get_git_commit_hash()
        metadata["git_branch"] = get_git_branch()
        metadata["git_dirty"] = is_git_dirty()

        paths = _shared_save_checkpoint_bundle(
            output_dir,
            training_metadata_payload=metadata,
        )
        info_print(f"Training metadata saved to {paths.training_metadata_json}")

    # Dunder methods
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(config={self.config.model_type}, fitted={self.is_fitted})"
