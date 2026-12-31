"""
TTM (TinyTimeMixer) model implementation using the base TSFM framework.

This module provides a concrete implementation of TTM that inherits from
the base TSFM framework, demonstrating how to integrate existing models.
"""

import copy
import logging
import math
import os
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple, TypedDict, cast

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from transformers import (
    Trainer,
    TrainingArguments,
)

# Import your existing TTM-related modules
from tsfm_public import (
    TimeSeriesForecastingPipeline,
    TimeSeriesPreprocessor,
)
from tsfm_public.toolkit.dataset import ForecastDFDataset
from tsfm_public.toolkit.get_model import get_model

from ...data.preprocessing.gap_handling import TrainingData, TrainingSeries
from ...utils.logging_helper import debug_print, error_print, info_print

# Local imports
from ..base import BaseTimeSeriesFoundationModel, ModelConfig, TrainingBackend
from ..base.checkpoint_helpers import (
    CHECKPOINT_FILENAME_POLICY,
    _shared_load_preprocessor_artifact,
    _shared_save_checkpoint_bundle,
    _shared_save_preprocessor_artifact,
)
from .config import TTMConfig

logger = logging.getLogger(__name__)

#: Where a checkpoint keeps TinyTimeMixer's own files (its ``config.json`` and
#: weights), inside the checkpoint directory.
HF_MODEL_DIR = "hf_model"

#: The column that keeps the training series apart. A participant can have several.
SERIES_COL = "series_id"


def _keep_last_windows(
    series: List[TrainingSeries], percent: int, window: int
) -> List[TrainingSeries]:
    """The last *percent* of each participant's windows, and at least one.

    A participant's windows are counted over all of their series.
    """
    by_participant: Dict[str, List[TrainingSeries]] = {}
    for one in series:
        by_participant.setdefault(one.patient_id, []).append(one)
    kept: List[TrainingSeries] = []
    for own in by_participant.values():
        counts = [max(len(one.frame) - window + 1, 0) for one in own]
        left = math.ceil(sum(counts) * percent / 100)
        for one, count in zip(reversed(own), reversed(counts)):
            take = min(left, count)
            if take:
                kept.append(replace(one, frame=one.frame.iloc[-(take + window - 1) :]))
            left -= take
    return kept


def _validate_preprocessor_schema(preprocessor: TimeSeriesPreprocessor) -> None:
    """Validate preprocessor schema required by the current runtime.

    Unsupported checkpoint preprocessors are intentionally not shimmed. If a
    loaded checkpoint does not satisfy the current schema contract, fail fast
    with an actionable message to retrain with the current repository/runtime.
    """
    if not hasattr(preprocessor, "other_columns_to_scale"):
        raise ValueError(
            "TTM checkpoint preprocessor schema is unsupported by the current "
            "runtime (missing required attribute 'other_columns_to_scale'). "
            "Please retrain the Stage-1 checkpoint using the current repository "
            "before running Stage-2 personalization."
        )


class ColumnSpecifiers(TypedDict, total=False):
    """Type definition for TimeSeriesPreprocessor column configuration.

    Attributes:
        id_columns: Columns identifying unique time series (e.g., patient_id).
        timestamp_column: Single column name for timestamps.
        target_columns: Columns to forecast.
        observable_columns: Known in past, unknown in future.
        control_columns: Known in both past and future.
        conditional_columns: Conditional features.
        static_categorical_columns: Static categorical features.
    """

    id_columns: List[str]
    timestamp_column: str
    target_columns: List[str]
    observable_columns: List[str]
    control_columns: List[str]
    conditional_columns: List[str]
    static_categorical_columns: List[str]


class TTMForecaster(BaseTimeSeriesFoundationModel):
    """TTM (TinyTimeMixer) forecaster implementation.

    TinyTimeMixer is an MLP-based time series foundation model that uses mixing
    layers instead of attention mechanisms.

    Attributes:
        config: TTM-specific configuration
        preprocessor: TimeSeriesPreprocessor for data normalization and windowing
        column_specifiers: Dictionary mapping data columns to their roles

    Note:
        TTM does not support LoRA fine-tuning (no transformer attention layers)
    """

    config_class = TTMConfig

    def __init__(self, config: TTMConfig):
        """Initialize the TTM forecaster.

        Args:
            config: TTM configuration object
        """
        if not isinstance(config, TTMConfig):
            if isinstance(config, ModelConfig):
                config = TTMConfig.from_dict(config.to_dict())
            else:
                raise TypeError(
                    "TTMForecaster requires a TTMConfig (or ModelConfig-compatible) "
                    f"instance, got {type(config)}"
                )

        super().__init__(config)

        # Type annotation to help linter understand config type
        self.config: TTMConfig = self.config
        info_print("TTMForecaster initialized with configuration:")
        for key, value in self.config.__dict__.items():
            info_print(f"  {key}: {value}")
        # TTM-specific attributes (lazily initialized in _prepare_data)
        self.preprocessor: Optional[TimeSeriesPreprocessor] = None
        self.column_specifiers: Optional[ColumnSpecifiers] = None

    # Properties
    @property
    def training_backend(self) -> TrainingBackend:
        """Return the training backend for this model family."""
        return TrainingBackend.TRANSFORMERS

    @property
    def supports_zero_shot(self) -> bool:
        """Return whether this model supports zero-shot inference."""
        return True

    @property
    def supports_probabilistic_forecast(self) -> bool:
        """Return whether this model supports probabilistic forecasts."""
        return False

    # Abstract method implementations

    def _inverse_scale_predictions(
        self, predictions: np.ndarray, data: Any
    ) -> np.ndarray:
        """Inverse scale predictions back to original units.

        When the preprocessor uses global scaling (scaling_id_columns=[]),
        we can directly use the global scaler to inverse transform predictions.

        Args:
            predictions: Scaled predictions array of shape (samples, forecast_length, channels)
                        or (forecast_length, channels) or (forecast_length,)
            data: Original data (used for context, not currently needed for global scaling)

        Returns:
            Predictions inverse-scaled to original units
        """
        _ = data
        if self.preprocessor is None:
            logger.warning(
                "No preprocessor available - predictions will be returned in SCALED units (z-scores). "
                "This will cause incorrect metrics if comparing to unscaled ground truth."
            )
            return predictions

        if not self.preprocessor.scaling:
            info_print("Scaling disabled, returning predictions as-is")
            return predictions

        if len(self.preprocessor.target_scaler_dict) == 0:
            logger.warning(
                "No scalers trained in preprocessor - predictions will be returned in SCALED units. "
                "The preprocessor may not have been fitted correctly during training."
            )
            return predictions

        # Get the target scaler
        # When using global scaling (scaling_id_columns=[]), the key is '__id'
        from tsfm_public.toolkit.time_series_preprocessor import INTERNAL_ID_COLUMN

        scaler_key = INTERNAL_ID_COLUMN  # '__id' for global scaling
        if scaler_key not in self.preprocessor.target_scaler_dict:
            # Fall back to first available scaler if global key not found
            scaler_key = next(iter(self.preprocessor.target_scaler_dict.keys()))
            info_print(f"Using scaler key: {scaler_key}")

        scaler = self.preprocessor.target_scaler_dict[scaler_key]

        # Log scaler parameters for debugging
        if hasattr(scaler, "mean_"):
            scaler_mean = (
                scaler.mean_[0] if hasattr(scaler.mean_, "__len__") else scaler.mean_
            )
            scaler_scale = (
                scaler.scale_[0] if hasattr(scaler.scale_, "__len__") else scaler.scale_
            )
            debug_print(
                f"Using scaler with mean={scaler_mean:.4f}, scale={scaler_scale:.4f} "
                f"(key: {scaler_key})"
            )

        # Handle different prediction shapes
        original_shape = predictions.shape
        info_print(f"Inverse scaling predictions with shape: {original_shape}")

        # Reshape to 2D for sklearn scaler (samples, features)
        if len(original_shape) == 1:
            # (forecast_length,) -> (forecast_length, 1)
            predictions_2d = predictions.reshape(-1, 1)
        elif len(original_shape) == 2:
            # (forecast_length, channels) or (samples, forecast_length)
            # Assume (samples, forecast_length) and reshape to (samples * forecast_length, 1)
            predictions_2d = predictions.reshape(-1, 1)
        elif len(original_shape) == 3:
            # (samples, forecast_length, channels)
            # For target channel (channel 0), reshape to (samples * forecast_length, 1)
            # Only inverse scale the target channel(s) - typically just channel 0
            predictions_2d = predictions[:, :, 0].reshape(-1, 1)
        else:
            raise ValueError(
                "Unsupported prediction shape for inverse scaling: "
                f"{original_shape}. Expected 1D, 2D, or 3D array."
            )

        # Inverse transform using the scaler
        predictions_unscaled = scaler.inverse_transform(predictions_2d)

        # Reshape back to original shape
        if len(original_shape) == 1:
            return predictions_unscaled.flatten()
        if len(original_shape) == 2:
            return predictions_unscaled.reshape(original_shape[0], original_shape[1])
        if len(original_shape) == 3:
            # Put unscaled values back into channel 0, keep other channels as-is
            result = predictions.copy()
            result[:, :, 0] = predictions_unscaled.reshape(
                original_shape[0], original_shape[1]
            )
            return result

        raise RuntimeError(
            f"Unhandled prediction shape after inverse scaling: {original_shape}"
        )

    ## Abstract implemented private methods
    def _initialize_model(self) -> None:
        """Initialize the TTM model architecture.

        Loads the pre-trained model, with the parameters the config freezes
        frozen. For ``from_scratch``, its weights are replaced by random ones.

        Raises:
            Exception: If model initialization fails
        """
        try:
            info_print(f"Initializing TTM model from {self.config.model_path}")
            ttm_model = self._load_ttm_model(cast(str, self.config.model_path))
            if self.config.training_mode == "from_scratch":
                info_print("Replacing the pretrained weights with random ones")
                ttm_model = self._with_random_weights(ttm_model)

            self.model = ttm_model
            info_print("TTM model initialized successfully")

        except Exception as e:
            error_print(f"Failed to initialize TTM model: {str(e)}")
            raise

    def _prepare_training_data(
        self, data: TrainingData
    ) -> Tuple[DataLoader, Optional[DataLoader], None]:
        """Cut the series into windows, scaled by the statistics of ``data.train``.

        Args:
            data: The series to learn from and those held out.

        Returns:
            Tuple of (train_loader, held_out_loader, None). The second is None
            when nobody is held out.

        Raises:
            ValueError: If the data lacks a covariate the config lists
        """
        train_table = self._as_table(data.train)
        self._require_training_covariates(train_table)
        # Built from the training data, not kept from an earlier predict call.
        column_specifiers = self._create_column_specifiers(train_table)
        self.column_specifiers = column_specifiers
        self._log_column_specifiers(column_specifiers)
        preprocessor = self._ensure_training_preprocessor(column_specifiers)
        preprocessor.train(train_table)

        train = data.train
        if self.config.fewshot_percent < 100:
            train = _keep_last_windows(
                train,
                self.config.fewshot_percent,
                self.config.context_length + self.config.forecast_length,
            )
        train_loader = self._build_data_loader(
            self._build_dataset(train, preprocessor), shuffle=True
        )
        held_out_loader = None
        if data.early_stopping:
            held_out_loader = self._build_data_loader(
                self._build_dataset(data.early_stopping, preprocessor), shuffle=False
            )
        info_print(
            f"Training windows: {len(cast(Any, train_loader.dataset)):,}, held out: "
            f"{len(cast(Any, held_out_loader.dataset)) if held_out_loader else 0:,}"
        )
        return train_loader, held_out_loader, None

    def _train_model(
        self,
        data: TrainingData,
        output_dir: str = "./output",
        **kwargs,
    ) -> Dict[str, Any]:
        """Execute model training.

        TTM trains for all its epochs. The held-out participants are used once,
        to score the trained model.

        Args:
            data: The series to learn from and those held out.
            output_dir: Directory for saving checkpoints and logs
            **kwargs: Additional arguments (e.g., resume_from_checkpoint)

        Returns:
            Dictionary containing train_metrics, test_metrics (of the held-out
            participants, empty when nobody is held out) and training_history
        """
        self._configure_training_environment()

        info_print("Starting TTM training using HuggingFace Trainer...")
        train_loader, held_out_loader, _ = self._prepare_training_data(data)

        # Create training arguments
        training_args = self._create_training_arguments(output_dir)

        # Create trainer
        trainer = self._build_trainer(
            training_args=training_args,
            train_loader=train_loader,
            held_out_loader=held_out_loader,
        )

        # Train the model
        resume_from_checkpoint = kwargs.get("resume_from_checkpoint", None)
        if resume_from_checkpoint:
            info_print(f"Resuming training from {resume_from_checkpoint}")
            train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            train_result = trainer.train()

        # The output directory is a checkpoint load() can read: this wrapper's
        # config.json, then the weights and the preprocessor (needed for
        # inference on holdout patients).
        _shared_save_checkpoint_bundle(output_dir, config_payload=self.config.to_dict())
        self._save_checkpoint(output_dir)

        training_history = self._capture_training_history(trainer)

        return {
            "train_metrics": train_result.metrics,
            "test_metrics": self._evaluate_held_out(trainer),
            "training_history": training_history,
        }

    def _predict(
        self,
        data: Any,
        quantile_levels: Optional[List[float]] = None,
        *,
        batch_size: Optional[int] = None,
        inverse_scale: bool = True,
        **kwargs,
    ) -> np.ndarray:
        """Make predictions on new data using TTM pipeline.

        Branches on is_fitted to select the inference path:
        - Fitted: uses TimeSeriesForecastingPipeline with the preprocessor
          (external scaling fitted during training).
        - Not fitted (zero-shot): uses pipeline without preprocessor;
          TTM's internal RevIN handles per-window standardization.

        Args:
            data: Input data for prediction
            batch_size: Batch size for prediction
            inverse_scale: If True, inverse transform predictions to original scale.
                          Requires preprocessor to have been fitted during training.

        Returns:
            Predictions as numpy array (in original scale if inverse_scale=True).

        Raises:
            RuntimeError: If the model is ``from_scratch`` and not fitted.
        """
        if self.config.training_mode == "from_scratch" and not self.is_fitted:
            raise RuntimeError(
                "TTM with training_mode=from_scratch has random weights until it "
                "is trained. Call fit() or load() before predicting."
            )
        self._warn_quantiles_not_supported(quantile_levels)

        if kwargs:
            logger.debug("Ignoring unsupported TTM predict kwargs: %s", list(kwargs))

        model = self._require_initialized_model()
        if isinstance(data, pd.DataFrame):
            self._require_prediction_covariates(data)

        if self.is_fitted:
            # Fine-tuned path: preprocessor handles scaling + inverse scaling
            if self.preprocessor is None:
                raise RuntimeError(
                    "Model is marked as fitted but preprocessor is None. "
                    "The checkpoint was likely saved without a preprocessor. "
                    "Re-train the model or use zero-shot inference instead."
                )
            pipeline = TimeSeriesForecastingPipeline(
                model=model,
                feature_extractor=self.preprocessor,
                explode_forecasts=True,
                inverse_scale_outputs=inverse_scale,
                batch_size=batch_size or self.config.batch_size,
                device=self._pipeline_device(),
            )
            forecast_df = pipeline(data)
            target_col = self.preprocessor.target_columns[0]
            predictions = forecast_df[target_col].values
        else:
            # Zero-shot path: no preprocessor, TTM's internal RevIN
            # handles per-window standardization automatically
            if not isinstance(data, pd.DataFrame):
                raise TypeError(
                    "TTM zero-shot predict expects a pandas DataFrame, got "
                    f"{type(data)}"
                )
            pipeline, target_col = self._build_zero_shot_pipeline_for_data(
                data=data,
                model=model,
            )
            forecast_df = pipeline(data)
            predictions = forecast_df[target_col].values

        return predictions

    # TTM-specific public methods
    # NOTE: evaluate() is inherited from BaseTimeSeriesFoundationModel
    # It calls predict() and computes metrics using _compute_metrics()

    def _predict_batch(
        self,
        data: pd.DataFrame,
        episode_col: str,
        quantile_levels=None,
    ) -> Dict[str, np.ndarray]:
        """Batch prediction using TimeSeriesForecastingPipeline.

        For zero-shot mode, passes all episodes to the pipeline in a single
        call with ``episode_col`` included as an id column so that TTM's
        internal DataLoader can process them together.

        For fitted mode the preprocessor was fitted without ``episode_col``
        as an id column, so falls back to the default sequential loop.

        Args:
            data: Panel DataFrame containing episode_col and the columns
                required by the model (timestamp, target, covariates).
            episode_col: Column name that identifies individual episodes.

        Returns:
            Dict mapping episode ID (as str) to 1-D numpy forecast array.
        """
        episode_ids = data[episode_col].unique()
        self._warn_quantiles_not_supported(quantile_levels, source="batch predict")

        # Zero-shot path: include episode_col in id_columns so the pipeline
        # groups episodes correctly in a single batched forward pass.
        if self.preprocessor is None and self.config.training_mode == "zero_shot":
            model = self._require_initialized_model()
            self._require_prediction_covariates(data)
            pipeline, target_col = self._build_zero_shot_pipeline_for_data(
                data=data,
                model=model,
                episode_col=episode_col,
            )
            forecast_df = pipeline(data)

            results: Dict[str, np.ndarray] = {}
            for ep_id in episode_ids:
                mask = forecast_df[episode_col] == ep_id
                if mask.any():
                    results[str(ep_id)] = forecast_df.loc[mask, target_col].values
            return results

        # Fitted path: delegate to base class sequential loop.
        return super()._predict_batch(data, episode_col)

    def _save_checkpoint(self, output_dir: str) -> None:
        """Save TinyTimeMixer's own files under ``hf_model/``, and the preprocessor.

        ``save_pretrained`` writes a ``config.json`` of its own, so it gets a
        directory to itself: ``output_dir``'s ``config.json`` is this wrapper's.

        Args:
            output_dir: Directory path for saving checkpoint
        """
        import pickle

        if self.model is not None and hasattr(self.model, "save_pretrained"):
            hf_model_dir = os.path.join(output_dir, HF_MODEL_DIR)
            self.model.save_pretrained(hf_model_dir)  # type: ignore[union-attr]
            info_print(f"TTM model saved to {hf_model_dir}")

        if self.preprocessor is None:
            logger.warning(
                "Preprocessor is None - not saved. "
                "This will cause inference to return scaled predictions instead of original units."
            )
            return

        written_paths = _shared_save_preprocessor_artifact(
            self.preprocessor,
            output_dir=output_dir,
            relative_paths=CHECKPOINT_FILENAME_POLICY.ttm_preprocessor_artifacts,
            pickle_module=pickle,
        )
        if written_paths:
            info_print(f"Preprocessor saved to {written_paths[0]}")
        if len(written_paths) > 1:
            info_print(f"Preprocessor also saved to {written_paths[1]}")

    def _load_checkpoint(self, model_dir: str) -> None:
        """Load model checkpoint.

        Args:
            model_dir: Directory containing saved checkpoint

        Raises:
            FileNotFoundError: If ``model_dir`` has no ``hf_model/`` directory.
            Exception: If loading fails
        """
        import pickle

        hf_model_dir = os.path.join(model_dir, HF_MODEL_DIR)
        if not os.path.isdir(hf_model_dir):
            # get_model would take a missing path for a model card on the hub.
            raise FileNotFoundError(
                f"No TTM checkpoint in {model_dir}: expected {hf_model_dir}. "
                "A checkpoint saved before that layout has TinyTimeMixer's files "
                "at the top level and has to be trained and saved again."
            )
        info_print(f"Loading TTM checkpoint from {hf_model_dir}")
        ttm_model = self._load_ttm_model(hf_model_dir)

        self.model = ttm_model
        info_print(f"TTM model checkpoint loaded from {model_dir}")

        loaded_preprocessor, loaded_path = _shared_load_preprocessor_artifact(
            model_dir=model_dir,
            relative_paths=CHECKPOINT_FILENAME_POLICY.ttm_preprocessor_artifacts,
            pickle_module=pickle,
        )
        if loaded_path is not None:
            info_print(f"Preprocessor loaded from {loaded_path}")
            self.preprocessor = cast(TimeSeriesPreprocessor, loaded_preprocessor)
            _validate_preprocessor_schema(self.preprocessor)
            self.is_fitted = True
            info_print("Model marked as fitted (preprocessor loaded successfully).")
            return

        self.preprocessor = None
        self.is_fitted = False
        logger.warning(
            f"No preprocessor found at {model_dir}. "
            "Predictions will return SCALED values (z-scores) instead of original units. "
            "This will cause incorrect metrics if comparing to unscaled ground truth. "
            "Ensure preprocessor.pkl was saved during training."
        )
        logger.warning(
            "Model checkpoint loaded but is_fitted=False: preprocessor is missing. "
            "Falling back to zero-shot inference path (TTM internal RevIN only)."
        )

    # TTM-specific private methods
    def _frequency(self) -> str:
        """The sampling interval as the frequency string TSFM reads."""
        return f"{self.config.interval_mins}min"

    def _load_ttm_model(self, model_path: str) -> Any:
        """Load the TTM weights at ``model_path`` for the configured shape.

        For a model card, ``get_model`` picks the revision with the longest
        context length not above ``context_length``. The data windows are
        built with ``context_length``, so a model with another context length
        cannot use them.

        Raises:
            ValueError: If the loaded model's context length is not
                ``context_length``.
        """
        model_params = {
            "model_path": model_path,
            "context_length": self.config.context_length,
            "prediction_length": self.config.forecast_length,
            "freq": self._frequency(),
            "return_model_key": False,  # Ensure we get the model object, not a string
            # Over the loss in the weights' own config, which differs by revision.
            "loss": self.config.loss_function,
        }
        if self.config.prediction_filter_length is not None:
            model_params["prediction_filter_length"] = (
                self.config.prediction_filter_length
            )

        info_print(
            f"Loading TTM model with the following parameters: \n {model_params}"
        )
        ttm_model = get_model(**model_params)
        if isinstance(ttm_model, str):
            raise TypeError(
                f"Expected model object from get_model(), but received string: {ttm_model}"
            )

        loaded_context_length = ttm_model.config.context_length
        if loaded_context_length != self.config.context_length:
            raise ValueError(
                f"TTM: context_length={self.config.context_length} does not match "
                f"the model loaded from {model_path}, whose context length is "
                f"{loaded_context_length}. Set context_length to "
                f"{loaded_context_length}, or to another context length that "
                "model has."
            )
        self._freeze_parameters(ttm_model)
        return ttm_model

    @staticmethod
    def _with_random_weights(ttm_model: Any) -> Any:
        """Return a new model of the same architecture with random weights.

        They are the same each time, like the rest of a fit: the seed is the
        Trainer's default. The caller's random state is left as it was.
        """
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            return type(ttm_model)(copy.deepcopy(ttm_model.config))

    def _freeze_parameters(self, ttm_model: Any) -> None:
        """Freeze what the config says training must not change.

        ``zero_shot`` freezes every parameter. ``freeze_backbone`` freezes the
        backbone, so that a fine-tune trains the decoder and the head only.
        """
        if self.config.training_mode == "zero_shot":
            info_print("Freezing all TTM parameters (training_mode=zero_shot)")
            frozen = ttm_model
        elif self.config.freeze_backbone:
            info_print("Freezing TTM's backbone (freeze_backbone=True)")
            frozen = ttm_model.backbone
        else:
            return
        for param in frozen.parameters():
            param.requires_grad = False

    @staticmethod
    def _needs_frequency_token(model: Any) -> bool:
        """Whether the loaded weights expect a frequency token with each window.

        TTM's frequency-tuned revisions do. ``get_model`` loads one of them
        for some shapes, for example a forecast length of 48 or less at
        context length 512.
        """
        return bool(
            getattr(getattr(model, "config", None), "resolution_prefix_tuning", False)
        )

    def _require_initialized_model(self) -> Any:
        """Return model object or raise if weights are not initialized."""
        if self.model is None:
            raise RuntimeError("TTM model weights are not initialized.")
        return cast(Any, self.model)

    def _resolve_target_columns(
        self,
        *,
        column_specifiers: ColumnSpecifiers,
        data: pd.DataFrame,
    ) -> List[str]:
        """Resolve target columns and fail fast when no valid target remains."""
        target_columns = list(column_specifiers.get("target_columns", []))
        if target_columns:
            return target_columns

        raise ValueError(
            f"target_columns is empty after filtering: the configured target_col "
            f"{self.config.target_col!r} was not found (or had no non-NaN values) "
            f"in the input data. Available columns: {list(data.columns)}"
        )

    def _require_training_covariates(self, data: pd.DataFrame) -> None:
        """Fail when the training data lacks a covariate the config lists.

        Covariates are an explicit choice, so a listed one that is missing or
        all-NaN is a config mistake, not something to train without.
        """
        missing = [
            col
            for col in self.config.covariate_cols
            if col not in data.columns or data[col].isna().all()
        ]
        if missing:
            raise ValueError(
                f"TTM: covariate column(s) {missing} are missing or all-NaN in "
                "the training data. Remove them from covariate_cols, or train "
                "on data that has them."
            )

    def _require_prediction_covariates(self, data: pd.DataFrame) -> None:
        """Fail when the data has no column for a covariate the model takes.

        An all-NaN column is passed on: the weights get it marked as not
        observed. Only the caller can tell a covariate nobody recorded from
        one that was left out, so it has to give the column.
        """
        covariates = (
            self.preprocessor.observable_columns
            if self.is_fitted and self.preprocessor is not None
            else self.config.covariate_cols
        )
        missing = [col for col in covariates if col not in data.columns]
        if missing:
            raise ValueError(
                f"TTM: covariate column(s) {missing} not in the data to predict "
                "from. Add the column(s), all-NaN if nothing was recorded, or use "
                "a model whose covariate_cols does not list them."
            )

    @staticmethod
    def _log_column_specifiers(column_specifiers: ColumnSpecifiers) -> None:
        info_print("Using column specifiers:")
        for key, value in column_specifiers.items():
            info_print(f"  {key}: {value}")

    def _ensure_training_preprocessor(
        self, column_specifiers: ColumnSpecifiers
    ) -> TimeSeriesPreprocessor:
        """Create or validate the training preprocessor."""
        if self.preprocessor is None:
            self.preprocessor = TimeSeriesPreprocessor(
                **column_specifiers,
                context_length=self.config.context_length,
                prediction_length=self.config.forecast_length,
                scaling=True,
                # Use a global scaler across patients to support holdout/new patients.
                scaling_id_columns=[],
                encode_categorical=False,
                scaler_type=self.config.scaler_type,  # type: ignore[arg-type]
                # The frequency token comes from this; set it, don't infer it.
                freq=self._frequency(),
            )
        else:
            _validate_preprocessor_schema(self.preprocessor)
            fitted = list(self.preprocessor.observable_columns)
            requested = list(column_specifiers.get("observable_columns", []))
            if fitted != requested:
                raise ValueError(
                    f"TTM: this model was fitted with covariates {fitted}, but "
                    f"covariate_cols is {requested}. Continue training with the "
                    "covariates it was fitted with."
                )

        return self.preprocessor

    def _as_table(self, series: List[TrainingSeries]) -> pd.DataFrame:
        """One table of the columns TTM reads, with ``SERIES_COL`` to group by."""
        columns = [self.config.target_col, *self.config.covariate_cols]
        return pd.concat(
            [
                one.frame[[col for col in columns if col in one.frame.columns]]
                .rename_axis(index=self.config.time_col)
                .reset_index()
                .assign(
                    **{
                        self.config.patient_col: one.patient_id,
                        SERIES_COL: one.series_id,
                    }
                )
                for one in series
            ],
            ignore_index=True,
        )

    def _build_dataset(
        self, series: List[TrainingSeries], preprocessor: TimeSeriesPreprocessor
    ) -> ForecastDFDataset:
        """Every window of each series, scaled."""
        frequency_token = None
        if self._needs_frequency_token(self.model):
            frequency_token = preprocessor.get_frequency_token(self._frequency())
        return ForecastDFDataset(
            cast(pd.DataFrame, preprocessor.preprocess(self._as_table(series))),
            id_columns=[SERIES_COL],
            timestamp_column=self.config.time_col,
            target_columns=list(preprocessor.target_columns),
            observable_columns=list(preprocessor.observable_columns),
            context_length=self.config.context_length,
            prediction_length=self.config.forecast_length,
            frequency_token=frequency_token,
            # Otherwise a series shorter than a window is filled up with zeros.
            enable_padding=False,
        )

    def _build_data_loader(self, dataset: Any, *, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            num_workers=self.config.dataloader_num_workers,
        )

    def _configure_training_environment(self) -> None:
        """Set runtime environment knobs for stable Trainer execution."""
        # Reduce tqdm log noise.
        os.environ["TQDM_MININTERVAL"] = "30"

        if "PYTORCH_ALLOC_CONF" in os.environ:
            return

        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        import torch

        if torch.cuda.is_initialized():
            logger.warning(
                "PYTORCH_ALLOC_CONF was set after CUDA initialization. "
                "The 'expandable_segments:True' setting may not take effect. "
                "For reliable memory fragmentation prevention, set "
                "PYTORCH_ALLOC_CONF in your shell before running Python."
            )

    def _build_trainer(
        self,
        *,
        training_args: TrainingArguments,
        train_loader: DataLoader,
        held_out_loader: Optional[DataLoader],
    ) -> Trainer:
        return Trainer(
            model=self._require_initialized_model(),
            args=training_args,
            train_dataset=train_loader.dataset,
            eval_dataset=held_out_loader.dataset if held_out_loader else None,
            compute_metrics=self._compute_trainer_metrics,
        )

    def _capture_training_history(self, trainer: Trainer) -> Dict[str, Any]:
        """Capture in-memory trainer history for metadata/reporting."""
        if not hasattr(trainer, "state") or trainer.state is None:
            info_print("Warning: Could not access trainer.state")
            return {}

        history = {
            "log_history": trainer.state.log_history,
            "best_metric": trainer.state.best_metric,
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "global_step": trainer.state.global_step,
            "epoch": trainer.state.epoch,
        }
        info_print("Captured training history from trainer state")
        info_print(f"  Total log entries: {len(trainer.state.log_history)}")
        return history

    def _evaluate_held_out(self, trainer: Trainer) -> Dict[str, Any]:
        """Score the trained model on the held-out participants, if there are any."""
        if trainer.eval_dataset is None:
            return {}

        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            # Kept for every window until the end, and only the forecasts are read.
            test_metrics = trainer.evaluate(
                ignore_keys=[
                    "backbone_hidden_state",
                    "decoder_hidden_state",
                    "loc",
                    "scale",
                ]
            )
            info_print(f"Metrics of the held-out participants: {test_metrics}")
            return cast(Dict[str, Any], test_metrics)
        except torch.cuda.OutOfMemoryError:
            info_print(
                "Warning: Evaluation skipped due to GPU OOM. "
                "This is non-fatal — full holdout evaluation runs separately in step 8."
            )
            torch.cuda.empty_cache()
            return {}

    def _warn_quantiles_not_supported(
        self,
        quantile_levels: Optional[List[float]],
        *,
        source: str = "predict",
    ) -> None:
        if quantile_levels is None:
            return
        logger.warning(
            "TTM %s does not provide quantile outputs; returning point forecasts only.",
            source,
        )

    def _pipeline_device(self) -> Optional[str]:
        """The device to give a pipeline: the CPU with ``use_cpu``, else None.

        Given None, the pipeline moves the model to the first GPU it sees.
        """
        return "cpu" if self.config.use_cpu else None

    def _build_zero_shot_pipeline_for_data(
        self,
        *,
        data: pd.DataFrame,
        model: Any,
        episode_col: Optional[str] = None,
    ) -> Tuple[TimeSeriesForecastingPipeline, str]:
        """Build a zero-shot pipeline and return the resolved target column."""
        # From this data, never kept from an earlier call: a column the first
        # batch lacked would stay dropped for the rest of the run.
        column_specifiers = self._create_column_specifiers(data)
        id_columns: List[str] = list(column_specifiers.get("id_columns", []))
        if episode_col and episode_col not in id_columns:
            id_columns = [episode_col] + id_columns

        target_columns = self._resolve_target_columns(
            column_specifiers=column_specifiers,
            data=data,
        )
        pipeline = self._build_zero_shot_pipeline(
            model=model,
            column_specifiers=column_specifiers,
            id_columns=id_columns,
            target_columns=target_columns,
        )
        return pipeline, target_columns[0]

    def _build_zero_shot_pipeline(
        self,
        *,
        model: Any,
        column_specifiers: ColumnSpecifiers,
        id_columns: List[str],
        target_columns: List[str],
    ) -> TimeSeriesForecastingPipeline:
        """Create the zero-shot inference pipeline with shared settings."""
        timestamp_column = column_specifiers.get(
            "timestamp_column", self.config.time_col
        )
        observable_columns = column_specifiers.get("observable_columns", [])
        if self._needs_frequency_token(model):
            # The pipeline takes the frequency token from a preprocessor only.
            # This one does not scale, so the model's own scaling still applies.
            return TimeSeriesForecastingPipeline(
                model=model,
                feature_extractor=TimeSeriesPreprocessor(
                    id_columns=id_columns,
                    timestamp_column=timestamp_column,
                    target_columns=target_columns,
                    observable_columns=observable_columns,
                    context_length=self.config.context_length,
                    prediction_length=self.config.forecast_length,
                    scaling=False,
                    encode_categorical=False,
                    freq=self._frequency(),
                ),
                explode_forecasts=True,
                inverse_scale_outputs=False,
                device=self._pipeline_device(),
            )
        return TimeSeriesForecastingPipeline(
            model=model,
            timestamp_column=timestamp_column,
            id_columns=id_columns,
            target_columns=target_columns,
            observable_columns=observable_columns,
            explode_forecasts=True,
            freq=self._frequency(),
            device=self._pipeline_device(),
        )

    def _create_column_specifiers(self, data: pd.DataFrame) -> ColumnSpecifiers:
        """Create column specifiers for TimeSeriesPreprocessor.

        Args:
            data: DataFrame with a column for every covariate the config lists

        Returns:
            ColumnSpecifiers with properly typed column configuration
        """
        # Default mappings - adapt these to your data structure
        # NOTE: target_columns are the ONLY columns that will be forecasted by the model
        # control_columns, observable_columns, and conditional_columns are used as INPUT features only

        column_specifiers: ColumnSpecifiers = {
            "id_columns": [self.config.patient_col],
            "timestamp_column": self.config.time_col,
            "target_columns": [self.config.target_col],
            "observable_columns": list(self.config.covariate_cols),
            "control_columns": [],  # Control columns: known in past AND future (we don't have any)
            "conditional_columns": [],
            "static_categorical_columns": [],
        }

        # The covariates stay as listed: fitting and predicting check them first
        # (_require_training_covariates, _require_prediction_covariates). The id
        # and target columns are kept only where this data has values for them.
        for key in ("id_columns", "target_columns"):
            column_specifiers[key] = [
                col
                for col in column_specifiers[key]
                if col in data.columns and not data[col].isna().all()
            ]

        return column_specifiers

    def _compute_trainer_metrics(self, eval_pred) -> Dict[str, Any]:
        """Compute evaluation metrics for Trainer.

        The HuggingFace Trainer passes an EvalPrediction object containing:
        - predictions: Model outputs (for TTM, this is a tuple of (forecasts, embeddings))
        - label_ids: Ground truth labels (requires label_names=["future_values"] in TrainingArguments)

        Args:
            eval_pred: EvalPrediction object from Trainer

        Returns:
            Dictionary containing computed metrics (mse, rmse, mae, mape)
        """
        try:
            # Extract predictions and labels from EvalPrediction
            predictions = eval_pred.predictions
            labels = eval_pred.label_ids
            # Log initial shapes for debugging
            debug_print(f"Raw predictions type: {type(predictions)}")
            debug_print(f"Raw labels type: {type(labels)}")

            # Handle TTM's output format: predictions is (forecasts, embeddings) tuple
            if isinstance(predictions, (tuple, list)):
                info_print(
                    f"Predictions is tuple/list with {len(predictions)} elements - extracting forecasts only"
                )
                if len(predictions) > 0 and hasattr(predictions[0], "shape"):
                    # First element is the forecasts, second is embeddings (discarded)
                    predictions = predictions[0]
                    info_print(f"Extracted forecasts shape: {predictions.shape}")
                else:
                    info_print(
                        "WARNING: Could not extract forecasts from tuple - using raw predictions"
                    )

            # Handle labels - may be tuple/list or direct array
            if isinstance(labels, (tuple, list)):
                debug_print(f"Labels is tuple/list with {len(labels)} elements")
                if len(labels) > 0 and hasattr(labels[0], "shape"):
                    labels = labels[0]
                    debug_print(f"Extracted labels shape: {labels.shape}")

            predictions_array = np.asarray(predictions)
            labels_array = np.asarray(labels)

            info_print(f"Final predictions shape: {predictions_array.shape}")
            info_print(f"Final labels shape: {labels_array.shape}")
            # Print first few values AFTER extraction to see actual scaled values
            info_print(
                "  Predictions (first 5 of first sample): "
                f"{predictions_array[0, :5, 0] if predictions_array.ndim == 3 else predictions_array[:5]}"
            )
            info_print(
                "  Labels (first 5 of first sample): "
                f"{labels_array[0, :5, 0] if labels_array.ndim == 3 else labels_array[:5]}"
            )

            # Check for empty labels (indicates label_names not configured properly)
            if labels_array.size == 0:
                error_print(
                    "Labels array is empty. Ensure TrainingArguments has "
                    "label_names=['future_values'] configured."
                )
                return {"custom_error": "Empty labels - check label_names config"}

            # Handle shape mismatch - predictions and labels should align
            # Predictions shape: (batch, forecast_length, num_output_channels)
            # Labels shape: (batch, forecast_length, num_channels) where num_channels >= num_output_channels
            if predictions_array.shape != labels_array.shape:
                # If predictions has fewer channels than labels (target_columns subset),
                # slice labels to match the number of output channels
                if (
                    predictions_array.ndim == 3
                    and labels_array.ndim == 3
                    and predictions_array.shape[:2] == labels_array.shape[:2]
                ):
                    num_output_channels = predictions_array.shape[2]
                    labels_array = labels_array[:, :, :num_output_channels]
                    debug_print(
                        f"Sliced labels to match predictions: {labels_array.shape}"
                    )
                else:
                    error_print(
                        f"Shape mismatch: predictions {predictions_array.shape} vs "
                        f"labels {labels_array.shape}"
                    )
                    return {
                        "custom_error": "Shape mismatch: "
                        f"{predictions_array.shape} vs {labels_array.shape}"
                    }

            # Compute metrics
            mse = np.mean((predictions_array - labels_array) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(predictions_array - labels_array))

            # MAPE with handling for zero values
            mask = labels_array != 0
            mape = (
                np.mean(
                    np.abs(
                        (predictions_array[mask] - labels_array[mask])
                        / labels_array[mask]
                    )
                    * 100
                )
                if np.any(mask)
                else 0.0
            )

            metrics = {
                "mse": float(mse),
                "rmse": float(rmse),
                "mae": float(mae),
                "mape": float(mape),
            }

            info_print(f"Computed evaluation metrics: {metrics}")
            return metrics

        except Exception as e:
            error_print(f"\nError computing metrics: {str(e)}")
            import traceback

            debug_print(traceback.format_exc())
            return {"custom_error": str(e)}

    def _create_training_arguments(self, output_dir: str) -> TrainingArguments:
        """Create TrainingArguments for model training.

        Args:
            output_dir: Directory for checkpoints and logs

        Returns:
            Configured TrainingArguments instance
        """
        # Store checkpoints in a dedicated subdirectory to keep the output dir clean
        checkpoint_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Base training arguments
        base_args = {
            "output_dir": checkpoint_dir,
            "learning_rate": self.config.learning_rate,
            "num_train_epochs": self.config.num_epochs,
            "per_device_train_batch_size": self.config.batch_size,
            "per_device_eval_batch_size": self.config.batch_size,
            "warmup_steps": self.config.warmup_steps,
            "weight_decay": self.config.weight_decay,
            "max_grad_norm": self.config.gradient_clip_val,  # 0 turns clipping off
            "logging_dir": self.config.logging_dir
            if self.config.logging_dir
            else os.path.join(output_dir, "logs"),
            "logging_steps": self.config.logging_steps,
            # No evaluation while training, so no early stopping and no best epoch.
            "eval_strategy": "no",
            "save_strategy": "epoch",  # Only save at end of epoch
            "fp16": self.config.fp16,
            "dataloader_num_workers": self.config.dataloader_num_workers,
            # Tell Trainer that 'future_values' in the batch is the labels field
            # This ensures EvalPrediction.label_ids is populated correctly
            "label_names": ["future_values"],
            "use_cpu": self.config.use_cpu,
            "report_to": "none",  # Disable wandb/tensorboard by default
            "disable_tqdm": False,  # Keep progress bar enabled
            "logging_first_step": True,
            "logging_nan_inf_filter": False,
        }

        return TrainingArguments(**base_args)
