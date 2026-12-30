"""
Toto model implementation using the base TSFM framework.
"""

import logging
import os
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from toto.data.datasets.gluonts_dataset import (  # pyright: ignore[reportMissingImports]
    instance_to_causal,
)
from toto.data.util.dataset import (  # pyright: ignore[reportMissingImports]
    CausalMaskedTimeseries,
    MaskedTimeseries,
)
from toto.data.util.helpers import (  # pyright: ignore[reportMissingImports]
    collate_causal,
)
from toto.inference.forecaster import (  # pyright: ignore[reportMissingImports]
    TotoForecaster as _TotoForecaster,
)
from toto.model.toto import Toto  # pyright: ignore[reportMissingImports]

from ...data.preprocessing.gap_handling import (
    TrainingData,
    TrainingSeries,
    list_windows,
)
from ...utils.logging_helper import info_print
from ..base import BaseTimeSeriesFoundationModel, TrainingBackend
from ..base.checkpoint_helpers import (
    CHECKPOINT_FILENAME_POLICY,
    CHECKPOINT_WEIGHTS_FILE_KEY,
    _shared_checkpoint_paths,
    read_checkpoint_config_payload,
    write_checkpoint_config_payload,
)
from .config import TotoConfig

logger = logging.getLogger(__name__)

INTERVAL_MINS = 5

# Validation while training: on this many windows at most, the library's own
# limit, and this many times when the training length is given in steps.
MAX_VALIDATION_WINDOWS = 100
NUM_VALIDATIONS = 20


class _TotoWindows(Dataset):
    """Windows of a context and the patch after it, each cut from one series.

    Args:
        series: ``(variates, steps)`` of each series, glucose first.
        context_length: Steps of context, a multiple of ``patch_size``.
        patch_size: Steps to predict.
        stride: Steps between the starts of two windows of one series.
        max_windows: Use only this many, drawn at random from all series.
    """

    def __init__(
        self,
        series: List[torch.Tensor],
        context_length: int,
        patch_size: int,
        stride: int,
        max_windows: Optional[int] = None,
    ):
        self._series = series
        self._context_length = context_length
        self._patch_size = patch_size
        self._windows = list_windows(
            [one.shape[1] for one in series],
            context_length + patch_size,
            stride,
            max_windows=max_windows,
        )

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> CausalMaskedTimeseries:
        number, start = self._windows[idx]
        end = start + self._context_length
        # The library takes (steps, variates).
        past = self._series[number][:, start:end].T
        future = self._series[number][:, end : end + self._patch_size].T
        return instance_to_causal(
            {
                "past_target": past[:, :1],
                "future_target": future[:, :1],
                "past_feat_dynamic_real": past[:, 1:],
                "future_feat_dynamic_real": future[:, 1:],
            },
            context_length=self._context_length,
            patch_size=self._patch_size,
            add_exogenous_features=past.shape[1] > 1,
        )


class TotoForecaster(BaseTimeSeriesFoundationModel):
    """Toto forecaster implementation."""

    config_class = TotoConfig
    config: TotoConfig

    DEFAULT_NUM_SAMPLES: int = 40

    def _initialize_model(self) -> None:
        """Load the Toto model from HuggingFace."""
        info_print("Initializing Toto model from Datadog/Toto-Open-Base-1.0...")

        toto = Toto.from_pretrained("Datadog/Toto-Open-Base-1.0")

        use_cuda = torch.cuda.is_available() and not getattr(
            self.config, "use_cpu", False
        )
        self.device = "cuda" if use_cuda else "cpu"
        toto.to(self.device)

        self.model = toto.model
        if self.model is None:
            raise RuntimeError("Toto backbone initialization returned None model")
        self.forecaster = _TotoForecaster(self.model)
        self._patch_size = getattr(self.model.patch_embed, "patch_size", 16)

        info_print(f"Toto model initialized on {self.device}")

    @property
    def training_backend(self) -> TrainingBackend:
        """Return the training backend for this model family."""
        return TrainingBackend.CUSTOM

    @property
    def supports_zero_shot(self) -> bool:
        """Return whether this model supports zero-shot inference."""
        return True

    @property
    def supports_probabilistic_forecast(self) -> bool:
        """Return whether this model supports probabilistic forecasts."""
        return True

    # ------------------------------------------------------------------
    # Shared inference helpers
    # ------------------------------------------------------------------

    def _extract_timestamps(self, data: pd.DataFrame) -> pd.DatetimeIndex:
        """Get timestamps from the DatetimeIndex or the config's time column."""
        time_col = self.config.time_col
        if isinstance(data.index, pd.DatetimeIndex):
            return data.index
        if time_col in data.columns:
            return pd.DatetimeIndex(pd.to_datetime(data[time_col]))
        raise ValueError(f"Data must have a DatetimeIndex or '{time_col}' column")

    @staticmethod
    def _timestamps_to_seconds(timestamps: pd.DatetimeIndex) -> torch.Tensor:
        """Convert pandas timestamps to seconds-since-epoch float tensor."""
        return torch.tensor(
            np.asarray(timestamps.astype(np.int64)) // 1_000_000_000,
            dtype=torch.float32,
        )

    def _build_variates(self, data: pd.DataFrame) -> List[torch.Tensor]:
        """BG target + covariate tensors of an episode or a training series.

        A missing covariate is 0.
        """
        bg_col = self.config.target_col
        if bg_col not in data.columns:
            raise ValueError(f"DataFrame must contain '{bg_col}' column")
        variates = [torch.tensor(data[bg_col].values, dtype=torch.float32)]
        for col in self.config.covariate_cols or []:
            if col not in data.columns:
                raise ValueError(f"Covariate column '{col}' not found in data")
            values = np.nan_to_num(data[col].to_numpy(dtype=np.float32))
            variates.append(torch.tensor(values))
        return variates

    def _extract_bg_forecast(self, forecast) -> np.ndarray:
        """Extract BG (variate 0) from a Toto Forecast object.

        Returns shape (batch, forecast_length). Uses median when sampling,
        mean otherwise.
        """
        if self.config.num_samples is None:
            return forecast.mean[:, 0, :].cpu().numpy()
        return forecast.median[:, 0, :].cpu().numpy()

    def _run_forecast(self, inputs: MaskedTimeseries) -> np.ndarray:
        """Run forecaster and return BG predictions as numpy array."""
        with torch.no_grad():
            forecast = self.forecaster.forecast(
                inputs,
                prediction_length=self.config.forecast_length,
                num_samples=self.config.num_samples,
                samples_per_batch=self.config.samples_per_batch,
            )
        return self._extract_bg_forecast(forecast)

    def _resolve_eval_chunk_size(self, batch_size: int) -> int:
        """Resolve evaluation chunk size from config."""
        eval_batch_size = self.config.eval_batch_size
        if eval_batch_size is None:
            return batch_size
        chunk = int(eval_batch_size)
        if chunk <= 0:
            raise ValueError(
                f"eval_batch_size must be a positive integer, got {eval_batch_size!r}"
            )
        return chunk

    @staticmethod
    def _slice_masked_timeseries(
        inputs: MaskedTimeseries, start: int, end: int
    ) -> MaskedTimeseries:
        return MaskedTimeseries(
            series=inputs.series[start:end],
            padding_mask=inputs.padding_mask[start:end],
            id_mask=inputs.id_mask[start:end],
            timestamp_seconds=inputs.timestamp_seconds[start:end],
            time_interval_seconds=inputs.time_interval_seconds[start:end],
            num_exogenous_variables=inputs.num_exogenous_variables,
        )

    def _build_batch_inputs(
        self, data: pd.DataFrame, episode_col: str
    ) -> Tuple[List[str], Optional[MaskedTimeseries]]:
        """Build a padded MaskedTimeseries batch for episode-level inference."""
        covariate_cols = self.config.covariate_cols or []
        num_covariates = len(covariate_cols)
        num_variates = 1 + num_covariates

        episode_ids: List[str] = []
        all_series: List[torch.Tensor] = []
        all_ts: List[torch.Tensor] = []

        for ep_id, ep_data in data.groupby(episode_col):
            episode_ids.append(str(ep_id))
            all_ts.append(
                self._timestamps_to_seconds(self._extract_timestamps(ep_data))
            )
            all_series.append(torch.stack(self._build_variates(ep_data), dim=0))

        if not episode_ids:
            return [], None

        max_len = max(series.shape[1] for series in all_series)
        batch_size = len(all_series)

        series = torch.zeros(batch_size, num_variates, max_len)
        padding_mask = torch.zeros(batch_size, num_variates, max_len, dtype=torch.bool)
        ts_batch = torch.zeros(batch_size, num_variates, max_len)

        for i, (episode_series, ts_values) in enumerate(zip(all_series, all_ts)):
            series_len = episode_series.shape[1]
            pad_start = max_len - series_len
            series[i, :, pad_start:] = episode_series
            padding_mask[i, :, pad_start:] = True
            ts_batch[i, :, pad_start:] = ts_values.unsqueeze(0).expand(num_variates, -1)

        series = series.to(self.device)
        padding_mask = padding_mask.to(self.device)
        ts_batch = ts_batch.to(self.device)

        return episode_ids, MaskedTimeseries(
            series=series,
            padding_mask=padding_mask,
            id_mask=torch.zeros_like(series),
            timestamp_seconds=ts_batch,
            time_interval_seconds=torch.full(
                (batch_size, num_variates),
                INTERVAL_MINS * 60,
                dtype=torch.float32,
                device=self.device,
            ),
            num_exogenous_variables=num_covariates,
        )

    def _predict_batch_quantiles(
        self,
        inputs: MaskedTimeseries,
        episode_ids: List[str],
        chunk_size: int,
        quantile_levels: List[float],
    ) -> Dict[str, np.ndarray]:
        """Generate quantile batch forecasts, chunked across episodes."""
        num_samples = self.config.num_samples or self.DEFAULT_NUM_SAMPLES
        results: Dict[str, np.ndarray] = {}
        for start in range(0, len(episode_ids), chunk_size):
            end = min(start + chunk_size, len(episode_ids))
            chunk_inputs = self._slice_masked_timeseries(inputs, start, end)
            with torch.no_grad():
                forecast = self.forecaster.forecast(
                    chunk_inputs,
                    prediction_length=self.config.forecast_length,
                    num_samples=num_samples,
                    samples_per_batch=self.config.samples_per_batch,
                )
            for local_i, eid in enumerate(episode_ids[start:end]):
                results[eid] = np.quantile(
                    forecast.samples[local_i, 0, :, :].cpu().numpy(),
                    quantile_levels,
                    axis=1,
                )
        return results

    def _predict_batch_point(
        self,
        inputs: MaskedTimeseries,
        episode_ids: List[str],
        chunk_size: int,
    ) -> Dict[str, np.ndarray]:
        """Generate point batch forecasts, chunked across episodes."""
        results: Dict[str, np.ndarray] = {}
        for start in range(0, len(episode_ids), chunk_size):
            end = min(start + chunk_size, len(episode_ids))
            chunk_inputs = self._slice_masked_timeseries(inputs, start, end)
            chunk_preds = self._run_forecast(chunk_inputs)
            for local_i, eid in enumerate(episode_ids[start:end]):
                results[eid] = chunk_preds[local_i]
        return results

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _predict(
        self,
        data: pd.DataFrame,
        quantile_levels: Optional[List[float]] = None,
        **_kwargs,
    ) -> np.ndarray:
        """Predict a single episode.

        Returns:
            np.ndarray: A 1D array of shape (forecast_length,) when
            ``quantile_levels`` is ``None``; otherwise a 2D array of shape
            (n_quantiles, forecast_length) containing the requested quantiles.
        """
        del _kwargs
        timestamps = self._extract_timestamps(data)
        variates = self._build_variates(data)
        num_covariates = len(self.config.covariate_cols or [])

        # (1, num_variates, series_len)
        series = torch.stack(variates, dim=0).unsqueeze(0).to(self.device)
        num_variates = series.shape[1]

        # Broadcast timestamps to (1, num_variates, series_len)
        ts_seconds = (
            self._timestamps_to_seconds(timestamps)
            .unsqueeze(0)
            .expand(num_variates, -1)
            .unsqueeze(0)
            .to(self.device)
        )

        inputs = MaskedTimeseries(
            series=series,
            padding_mask=torch.ones_like(series, dtype=torch.bool),
            id_mask=torch.zeros_like(series),
            timestamp_seconds=ts_seconds,
            time_interval_seconds=torch.full(
                (num_variates,),
                INTERVAL_MINS * 60,
                dtype=torch.float32,
                device=self.device,
            ),
            num_exogenous_variables=num_covariates,
        )

        if quantile_levels is not None:
            num_samples = self.config.num_samples or self.DEFAULT_NUM_SAMPLES
            with torch.no_grad():
                forecast = self.forecaster.forecast(
                    inputs,
                    prediction_length=self.config.forecast_length,
                    num_samples=num_samples,
                    samples_per_batch=self.config.samples_per_batch,
                )
            # samples: (1, num_variates, fh, num_samples) → BG variate → (fh, num_samples)
            samples = forecast.samples[0, 0, :, :].cpu().numpy()
            return np.quantile(samples, quantile_levels, axis=1)  # (n_q, fh)

        return self._run_forecast(inputs).flatten()

    def _predict_batch(
        self,
        data: pd.DataFrame,
        episode_col: str,
        quantile_levels: Optional[List[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """Batched prediction: stack episodes into one forward pass.

        Episodes are left-padded to the longest context length so the most
        recent timesteps are right-aligned. The padding_mask tells the model
        which timesteps are real data.
        """
        episode_ids, inputs = self._build_batch_inputs(data, episode_col)
        if not episode_ids or inputs is None:
            return {}
        chunk_size = self._resolve_eval_chunk_size(len(episode_ids))

        if quantile_levels is not None:
            return self._predict_batch_quantiles(
                inputs=inputs,
                episode_ids=episode_ids,
                chunk_size=chunk_size,
                quantile_levels=quantile_levels,
            )
        return self._predict_batch_point(
            inputs=inputs,
            episode_ids=episode_ids,
            chunk_size=chunk_size,
        )

    def _prepare_training_data(
        self, data: TrainingData
    ) -> Tuple[DataLoader, Optional[DataLoader], None]:
        """Cut the series into windows for Toto fine-tuning.

        The library's own data module is not used: it validates on the end of
        every series, drops short ones, and draws about one window from each
        series for the whole training. The windows are built by its
        ``instance_to_causal``, so the model sees the same inputs.

        Returns:
            (train_loader, val_loader, None). The second has windows of the
            held-out participants, or is None when nobody is held out.
        """
        patch = self._patch_size
        context_length = self.config.context_length // patch * patch
        if context_length == 0:
            raise ValueError(
                f"Toto needs a context_length of at least one patch ({patch} steps), "
                f"got {self.config.context_length}"
            )

        def loader(
            series: Sequence[TrainingSeries],
            batch_size: int,
            shuffle: bool,
            max_windows: Optional[int] = None,
        ) -> DataLoader:
            windows = _TotoWindows(
                [torch.stack(self._build_variates(one.frame)) for one in series],
                context_length=context_length,
                patch_size=patch,
                stride=self.config.forecast_length,
                max_windows=max_windows,
            )
            return DataLoader(
                windows,
                batch_size=batch_size,
                shuffle=shuffle,
                collate_fn=collate_causal,
                pin_memory=torch.cuda.is_available(),
            )

        train_loader = loader(data.train, self.config.train_batch_size, shuffle=True)
        val_loader = None
        if data.early_stopping:
            val_loader = loader(
                data.early_stopping,
                self.config.val_batch_size,
                shuffle=False,
                max_windows=MAX_VALIDATION_WINDOWS,
            )
        return train_loader, val_loader, None

    def _build_finetuning_module(self):
        """Construct the Toto Lightning finetuning module from current backbone."""
        from toto.model.lightning_module import (  # pyright: ignore[reportMissingImports]
            TotoForFinetuning,
        )

        has_covariates = bool(self.config.covariate_cols)
        lightning_module = TotoForFinetuning(
            pretrained_backbone=self.model,
            val_prediction_len=self.config.val_prediction_len,
            stable_steps=self.config.stable_steps,
            decay_steps=self.config.decay_steps,
            warmup_steps=self.config.warmup_steps,
            lr=self.config.learning_rate,
            min_lr=self.config.min_lr,
            add_exogenous_features=has_covariates,
        )
        return lightning_module.to(self.device)

    def _create_training_artifacts(self, output_dir: str):
        """Create checkpoint and logger artifacts for fine-tuning."""
        from lightning.pytorch.callbacks import (  # pyright: ignore[reportMissingImports]
            ModelCheckpoint,
        )
        from lightning.pytorch.loggers import (  # pyright: ignore[reportMissingImports]
            TensorBoardLogger,
        )

        os.makedirs(output_dir, exist_ok=True)
        ckpt_dir = os.path.join(output_dir, "checkpoints")
        checkpoint_callback = ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="{epoch}-{step}-{val_loss:.4f}",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
        )
        tb_logger = TensorBoardLogger(save_dir=output_dir, name="toto_finetuning")
        return checkpoint_callback, tb_logger

    def _build_trainer_kwargs(
        self, checkpoint_callback: Any, tb_logger: Any
    ) -> Dict[str, Any]:
        """Build trainer kwargs using either epoch- or step-based limits."""
        from lightning.pytorch.callbacks import (  # pyright: ignore[reportMissingImports]
            TQDMProgressBar,
        )

        trainer_kwargs: Dict[str, Any] = {
            "log_every_n_steps": 1,
            "num_sanity_val_steps": 0,
            "enable_progress_bar": True,
            "callbacks": [TQDMProgressBar(refresh_rate=10), checkpoint_callback],
            "logger": tb_logger,
        }
        if self.config.num_epochs > 0:
            trainer_kwargs["max_epochs"] = self.config.num_epochs
            info_print(
                f"Starting Toto fine-tuning for {self.config.num_epochs} epoch(s)..."
            )
        else:
            max_steps = self.config.max_steps
            assert max_steps is not None  # the config sets it without num_epochs
            trainer_kwargs["max_steps"] = max_steps
            # In steps: an epoch can be longer than the whole training.
            trainer_kwargs["val_check_interval"] = max(1, max_steps // NUM_VALIDATIONS)
            trainer_kwargs["check_val_every_n_epoch"] = None
            info_print(
                f"Starting Toto fine-tuning for {self.config.max_steps} steps..."
            )
        return trainer_kwargs

    def _restore_trained_backbone(
        self, lightning_module: Any, checkpoint_callback: Any
    ) -> Tuple[str, Optional[float]]:
        """Restore best-validated backbone, falling back to final weights."""
        from toto.model.lightning_module import (  # pyright: ignore[reportMissingImports]
            TotoForFinetuning,
        )

        best_ckpt = checkpoint_callback.best_model_path
        best_score = (
            float(checkpoint_callback.best_model_score)
            if checkpoint_callback.best_model_score is not None
            else None
        )

        if best_ckpt and os.path.exists(best_ckpt):
            info_print(f"Loading best checkpoint: {best_ckpt}")
            best_lightning = TotoForFinetuning.load_from_checkpoint(
                checkpoint_path=best_ckpt,
                pretrained_backbone=lightning_module.model,
                map_location=self.device,
            )
            self.model = best_lightning.model.to(self.device)
        else:
            info_print("No best checkpoint found, using final model weights")
            self.model = lightning_module.model.to(self.device)

        self.forecaster = _TotoForecaster(self.model)
        return best_ckpt, best_score

    def _train_model(
        self, data: TrainingData, output_dir: str, **_kwargs
    ) -> Dict[str, Any]:
        """Fine-tune Toto using PyTorch Lightning."""
        del _kwargs
        from lightning.pytorch import (  # pyright: ignore[reportMissingImports]
            Trainer,
            seed_everything,
        )

        seed_everything(42, workers=True)
        train_loader, val_loader, _ = self._prepare_training_data(data)
        lightning_module = self._build_finetuning_module()
        checkpoint_callback, tb_logger = self._create_training_artifacts(output_dir)
        trainer_kwargs = self._build_trainer_kwargs(checkpoint_callback, tb_logger)

        trainer = Trainer(**trainer_kwargs)
        trainer.fit(
            lightning_module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )
        best_ckpt, best_score = self._restore_trained_backbone(
            lightning_module=lightning_module,
            checkpoint_callback=checkpoint_callback,
        )

        info_print(f"Fine-tuning complete. Best checkpoint: {best_ckpt}")
        if best_score is not None:
            info_print(f"Best val_loss: {best_score:.4f}")

        return {
            "best_checkpoint": best_ckpt,
            "best_val_loss": best_score,
            "max_steps": self.config.max_steps,
        }

    def _save_checkpoint(self, output_dir: str) -> None:
        """Save the fine-tuned model checkpoint.

        Saves the backbone state dict and a reference JSON for loading.
        """
        if self.model is None:
            return

        os.makedirs(output_dir, exist_ok=True)
        weights_path, _ = _shared_checkpoint_paths(
            output_dir,
            *CHECKPOINT_FILENAME_POLICY.toto_artifacts,
        )
        torch.save(self.model.state_dict(), weights_path)

        write_checkpoint_config_payload(
            output_dir,
            CHECKPOINT_FILENAME_POLICY.toto_artifacts[1],
            {CHECKPOINT_WEIGHTS_FILE_KEY: CHECKPOINT_FILENAME_POLICY.toto_artifacts[0]},
        )

        logger.info("Toto checkpoint saved to %s", output_dir)

    def _load_checkpoint(self, model_dir: str) -> None:
        """Load a fine-tuned Toto checkpoint.

        Loads the backbone state dict saved by _save_checkpoint.
        """
        _, fallback_weights_path = _shared_checkpoint_paths(
            model_dir,
            CHECKPOINT_FILENAME_POLICY.toto_artifacts[1],
            CHECKPOINT_FILENAME_POLICY.toto_artifacts[0],
        )
        ref = read_checkpoint_config_payload(
            model_dir, CHECKPOINT_FILENAME_POLICY.toto_artifacts[1]
        )
        if ref is not None:
            weights_path = _shared_checkpoint_paths(
                model_dir, ref[CHECKPOINT_WEIGHTS_FILE_KEY]
            )[0]
        else:
            # Fall back to looking for the weights file directly
            weights_path = fallback_weights_path

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Toto checkpoint not found at {weights_path}")

        state_dict = torch.load(weights_path, map_location=self.device)
        if self.model is None:
            raise RuntimeError("Toto model is not initialized before checkpoint load")
        # Enable variate labels if the checkpoint has them (covariate-trained model)
        if "target_variate_label" in state_dict:
            enable_variate_labels = getattr(self.model, "enable_variate_labels", None)
            if not callable(enable_variate_labels):
                raise AttributeError(
                    "Loaded Toto checkpoint expects variate labels, "
                    "but current model does not support enable_variate_labels()"
                )
            enable_variate_labels()
        self.model.load_state_dict(state_dict)
        self.forecaster = _TotoForecaster(self.model)
        self.is_fitted = True

        logger.info("Toto checkpoint loaded from %s", weights_path)
