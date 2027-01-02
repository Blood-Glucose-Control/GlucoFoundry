"""TimeGrad model implementation using the base TSFM framework."""

# pyright: reportMissingImports=false

import contextlib
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, cast

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gluonts.dataset.common import ListDataset
from gluonts.torch.model.predictor import PyTorchPredictor

from ...data.preprocessing.gap_handling import TrainingData
from ...utils.logging_helper import info_print
from ..base import BaseTimeSeriesFoundationModel, TrainingBackend
from . import _gluonts_compat  # noqa: F401
from .config import TimeGradConfig

logger = logging.getLogger(__name__)

# Some GluonTS versions emit Timestamp.freq deprecation warnings from pandas.
# Suppress those upstream warnings here to keep training logs actionable.
warnings.filterwarnings(
    "ignore",
    message="Timestamp.freq is deprecated",
    category=FutureWarning,
    module=r"gluonts\.",
)

# Target dimension is always 1 (univariate blood glucose)
_TARGET_DIM = 1


def _apply_univariate_patch():
    """Monkey-patch pytorchts for univariate (target_dim=1) compatibility.

    TimeGrad's denoising network uses circular-padded Conv1d layers that fail
    when the sequence length (= target_dim) is 1 on PyTorch 2.x, and a
    CondUpsampler whose intermediate dim floors to 0. Patch both at import
    time so no installed files are modified.
    """
    import pts.model.time_grad.epsilon_theta as _et

    _CondUp_init = _et.CondUpsampler.__init__

    def _patched_cond_init(self, cond_length, target_dim):
        nn.Module.__init__(self)
        intermediate = max(target_dim // 2, 1)
        self.linear1 = nn.Linear(cond_length, intermediate)
        self.linear2 = nn.Linear(intermediate, target_dim)

    _et.CondUpsampler.__init__ = _patched_cond_init

    _EpsTheta_init = _et.EpsilonTheta.__init__

    def _patched_eps_init(self, *args, **kwargs):
        _EpsTheta_init(self, *args, **kwargs)
        for m in self.modules():
            if isinstance(m, nn.Conv1d) and m.padding_mode == "circular":
                m.padding_mode = "zeros"

    _et.EpsilonTheta.__init__ = _patched_eps_init


def _compute_input_size(freq: str, target_dim: int = 1) -> int:
    """Compute TimeGrad's GRU input_size from the frequency string.

    Formula: target_dim * n_lags + target_dim * embed_dim + 2 * n_fourier_features
    where embed_dim=1 (hardcoded in TimeGradTrainingNetwork) and each
    FourierDateFeature produces 2 dims (sin + cos).
    """
    from pts.feature import (
        fourier_time_features_from_frequency,
        lags_for_fourier_time_features_from_frequency,
    )

    lags_seq = lags_for_fourier_time_features_from_frequency(freq)
    time_feats = fourier_time_features_from_frequency(freq)
    embed_dim = 1  # Hardcoded in TimeGrad's network
    return target_dim * len(lags_seq) + target_dim * embed_dim + 2 * len(time_feats)


# Apply patch once at module load time
_apply_univariate_patch()


@contextlib.contextmanager
def _one_torch_thread() -> Iterator[None]:
    """Run the block on one torch CPU thread, then restore the thread count.

    TimeGrad draws a forecast one series at a time through many very small
    operations, and on CPU the threads cost more than they save: one forecast
    took 0.3 s on 1 thread, 1.5 s on 4 and 15.5 s on 32 (#298).
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


class TimeGradForecaster(BaseTimeSeriesFoundationModel):
    """TimeGrad forecaster: GRU encoder + denoising diffusion head.

    Trains from scratch on blood glucose time series data. Produces
    probabilistic forecasts via diffusion sampling.
    """

    config_class = TimeGradConfig
    config: TimeGradConfig

    def __init__(self, config: TimeGradConfig):
        super().__init__(config)

    @property
    def training_backend(self) -> TrainingBackend:
        """Return the training backend for this model family."""
        return TrainingBackend.CUSTOM

    @property
    def supports_zero_shot(self) -> bool:
        """Return whether this model supports zero-shot inference."""
        return False

    @property
    def supports_probabilistic_forecast(self) -> bool:
        """Return whether this model supports probabilistic forecasts."""
        return True

    def _initialize_model(self) -> None:
        """Build the TimeGradEstimator (predictor is set after training or loading)."""
        from gluonts.transform import ExpectedNumInstanceSampler
        from pts import Trainer
        from pts.model.time_grad import TimeGradEstimator

        info_print("Initializing TimeGrad estimator...")

        use_cuda = torch.cuda.is_available() and not getattr(
            self.config, "use_cpu", False
        )
        self.device = "cuda" if use_cuda else "cpu"

        self.input_size = _compute_input_size(self.config.freq, _TARGET_DIM)
        self.estimator = TimeGradEstimator(
            target_dim=_TARGET_DIM,
            prediction_length=self.config.forecast_length,
            context_length=self.config.context_length,
            cell_type=self.config.cell_type,
            input_size=self.input_size,
            freq=self.config.freq,
            loss_type=self.config.loss_type,
            scaling=self.config.scaling,
            diff_steps=self.config.diff_steps,
            beta_end=self.config.beta_end,
            beta_schedule=self.config.beta_schedule,
            num_layers=self.config.num_layers,
            num_cells=self.config.num_cells,
            residual_layers=self.config.residual_layers,
            residual_channels=self.config.residual_channels,
            pick_incomplete=True,
            num_parallel_samples=self.config.num_samples,
            trainer=Trainer(
                device=self.device,
                epochs=self.config.num_epochs,
                learning_rate=self.config.learning_rate,
                num_batches_per_epoch=self.config.num_batches_per_epoch,
                batch_size=self.config.batch_size,
            ),
        )
        min_past = (
            0 if self.estimator.pick_incomplete else self.estimator.history_length
        )
        self.estimator.train_sampler = ExpectedNumInstanceSampler(
            num_instances=1.0,
            min_instances=1,
            min_past=min_past,
            min_future=self.config.forecast_length,
        )
        self.predictor: Optional[PyTorchPredictor] = None

        info_print(
            f"TimeGrad estimator ready (input_size={self.input_size}, "
            f"device={self.device})"
        )

    def _predict(
        self, data: pd.DataFrame, quantile_levels=None, **kwargs
    ) -> np.ndarray:
        """Make predictions given context data.

        Args:
            data: DataFrame with the config's target and time columns, containing
                the context window.
            quantile_levels: When set, return quantile forecasts as shape
                (len(quantile_levels), forecast_length) derived from samples.
            **kwargs: Optional overrides (num_samples).

        Returns:
            Forecast as 1D numpy array of shape (forecast_length,), or
            shape (len(quantile_levels), forecast_length) when quantile_levels
            is set.
        """
        if self.predictor is None:
            raise ValueError(
                "Model has no trained predictor. Call fit() or load() first."
            )

        bg_col = self.config.target_col
        if bg_col not in data.columns:
            raise ValueError(f"DataFrame must contain '{bg_col}' column")

        context = np.asarray(data[bg_col].to_numpy(dtype=np.float64), dtype=np.float64)

        # TimeGrad expects 2D targets: (target_dim, timesteps)
        context_2d = context.reshape(1, -1)

        # Build a single-entry ListDataset for inference
        start = pd.Timestamp(data[self.config.time_col].iloc[0])

        test_ds = ListDataset(
            [{"target": context_2d, "start": start}],
            freq=self.config.freq,
            one_dim_target=False,
        )

        num_samples = kwargs.get("num_samples", self.config.num_samples)
        # On CPU, one thread: see _one_torch_thread. On a GPU it does not matter.
        with _one_torch_thread() if self.device == "cpu" else contextlib.nullcontext():
            # Read the iterator to its end: GluonTS turns the gradients off while it
            # is open, and with next() it stayed open, so the next training failed.
            (forecast,) = self.predictor.predict(test_ds, num_samples=num_samples)

        # samples shape: (num_samples, prediction_length, target_dim)
        forecast_samples = getattr(forecast, "samples", None)
        if forecast_samples is None:
            raise TypeError("TimeGrad predictor returned forecast without samples")
        samples = np.asarray(forecast_samples).squeeze(-1)

        if quantile_levels is not None:
            # shape: (len(quantile_levels), forecast_length)
            return np.quantile(samples, quantile_levels, axis=0)

        return np.median(samples, axis=0)

    def _train_model(
        self, data: TrainingData, output_dir: str, **kwargs
    ) -> Dict[str, Any]:
        """Train TimeGrad on blood glucose data.

        Args:
            data: The series to train on.
            output_dir: Directory for saving outputs.

        Returns:
            Dict with training metrics.
        """
        info_print("Preparing training data for TimeGrad...")

        dataset, _, _ = self._prepare_training_data(data)

        info_print(
            f"Training TimeGrad for {self.config.num_epochs} epochs "
            f"({self.config.num_batches_per_epoch} batches/epoch)..."
        )

        self.predictor = self.estimator.train(
            dataset,
            num_workers=0,
            prefetch_factor=None,  # type: ignore[arg-type]
        )

        info_print("TimeGrad training complete.")
        return {
            "train_metrics": {
                "status": "complete",
                "epochs": self.config.num_epochs,
                "batches_per_epoch": self.config.num_batches_per_epoch,
            }
        }

    def _prepare_training_data(
        self, data: TrainingData
    ) -> Tuple[ListDataset, None, None]:
        """The series, for GluonTS to draw windows from.

        TimeGrad trains for a fixed number of epochs, so the held-out
        participants of ``data`` are not used.
        """
        target_col = self.config.target_col
        entries = [
            {
                # TimeGrad multivariate API: (target_dim, timesteps)
                "target": one.frame[target_col].to_numpy(dtype=float).reshape(1, -1),
                "start": one.frame.index[0],
            }
            for one in data.train
        ]
        dataset = ListDataset(entries, freq=self.config.freq, one_dim_target=False)
        return dataset, None, None

    def _save_checkpoint(self, output_dir: str) -> None:
        """Save the trained predictor weights to disk."""
        if self.predictor is None:
            return

        checkpoint_dir = Path(output_dir) / "timegrad_checkpoint"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        torch.save(
            self.predictor.prediction_net.state_dict(),
            checkpoint_dir / "state_dict.pt",
        )
        info_print(f"TimeGrad weights saved to {checkpoint_dir}")

    def _load_checkpoint(self, model_dir: str) -> None:
        """Load trained predictor weights from disk.

        Rebuilds the full predictor from self.estimator (which has all the
        architecture params from config), then loads the saved weights.
        """
        checkpoint_dir = Path(model_dir) / "timegrad_checkpoint"
        weights_path = checkpoint_dir / "state_dict.pt"

        if not weights_path.exists():
            logger.warning(f"No TimeGrad weights found at {weights_path}")
            return

        device = torch.device(self.device)

        # Reconstruct predictor structure from estimator
        transformation = self.estimator.create_transformation()
        dummy_net = self.estimator.create_training_network(device)
        predictor = cast(
            PyTorchPredictor,
            self.estimator.create_predictor(transformation, dummy_net, device),
        )
        self.predictor = predictor

        # Load actual trained weights
        predictor.prediction_net.load_state_dict(
            torch.load(weights_path, map_location=device)
        )
        info_print(f"TimeGrad predictor loaded from {checkpoint_dir}")
