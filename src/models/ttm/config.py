"""
TTM (TinyTimeMixer) configuration.

Single source of truth for TTM defaults. Construct TTMConfig directly and
override with YAML/CLI dicts via standard merge:

    config = TTMConfig(**{**yaml_overrides, **cli_overrides})
"""

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

from ..base import ModelConfig, TrainingBackend

VALID_TTM_TRAINING_MODES = {"zero_shot", "fine_tune", "from_scratch"}
#: Values of TSFM's ``ScalerType`` that TTM supports. Kept as strings so the
#: config can be imported without the TTM packages.
VALID_SCALER_TYPES = ("standard", "minmax")


@dataclass
class TTMConfig(ModelConfig):
    """TTM model configuration.

    All defaults are declared here. To override, pass keyword arguments:

        config = TTMConfig(num_epochs=5, learning_rate=1e-3)

    For YAML + CLI override pattern:

        overrides = {**yaml_dict, **cli_dict}
        config = TTMConfig(**overrides)

    Zero-shot is just a config with specific values, not a separate class:

        zs = TTMConfig(**{**overrides,
            "training_mode": "zero_shot",
            "freeze_backbone": True,
            "num_epochs": 0,
        })
    """

    # --- TTM identity (override ModelConfig defaults) ---
    model_type: str = "ttm"
    model_path: Optional[str] = "ibm-granite/granite-timeseries-ttm-r2"
    training_backend: TrainingBackend = TrainingBackend.TRANSFORMERS

    # --- Architecture ---
    context_length: int = 512
    forecast_length: int = 96
    prediction_filter_length: Optional[int] = None

    # --- Training ---
    # "from_scratch" trains the same architecture from random weights. Set
    # fewshot_percent to 100 with it: the default trains on 5% of the rows.
    training_mode: str = "fine_tune"
    freeze_backbone: bool = False
    learning_rate: float = 1e-4
    batch_size: int = 64
    num_epochs: int = 10
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    gradient_clip_val: float = 1.0  # maximum gradient norm; 0 turns clipping off
    loss_function: str = "mse"  # "mse", "mae", "huber" or "pinball" (quantile 0.5)

    # --- TTM-specific training ---
    scaler_type: str = "standard"
    fewshot_percent: int = 5
    logging_dir: Optional[str] = None

    # --- Data features ---
    # Past covariates (TSFM's observable columns), empty (glucose only) unless
    # set. Fitting fails if the training data lacks one of them.
    covariate_cols: List[str] = field(default_factory=list)
    target_col: str = "bg_mM"
    interval_mins: int = 5

    # --- Data splitting ---
    split_config: Dict[str, float] = field(
        default_factory=lambda: {"train": 0.9, "val": 0.05, "test": 0.05}
    )

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TTMConfig":
        """Build a config from a dict, as read from a checkpoint's ``config.json``.

        Raises:
            ValueError: If the dict has a setting TTMConfig does not have. A
                ``config.json`` like that was not written by the current
                ``TTMForecaster.save()``.
        """
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(config_dict) - known)
        if unknown:
            shown = ", ".join(unknown[:5])
            more = f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""
            raise ValueError(
                f"TTMConfig has no setting(s) {shown}{more}. If this is a "
                "checkpoint's config.json, the checkpoint was written by another "
                "version of the code: train and save it again."
            )
        return super().from_dict(config_dict)  # type: ignore[return-value]

    def validate(self) -> None:
        """Validate configuration. Raises ValueError if invalid."""
        errors = []

        if not self.model_path:
            errors.append("model_path is required")
        if self.context_length <= 0:
            errors.append("context_length must be positive")
        if self.forecast_length <= 0:
            errors.append("forecast_length must be positive")
        if self.training_mode not in VALID_TTM_TRAINING_MODES:
            allowed_modes = ", ".join(sorted(VALID_TTM_TRAINING_MODES))
            errors.append(
                f"training_mode must be one of [{allowed_modes}], got {self.training_mode}"
            )
        if self.learning_rate <= 0:
            errors.append("learning_rate must be positive")
        if self.batch_size <= 0:
            errors.append("batch_size must be positive")
        if self.num_epochs < 0:
            errors.append("num_epochs must be >= 0")
        if self.interval_mins <= 0:
            errors.append("interval_mins must be positive")
        if not (0 <= self.fewshot_percent <= 100):
            errors.append("fewshot_percent must be between 0 and 100")
        if self.covariate_cols is None:
            errors.append("covariate_cols must be a list (can be empty for univariate)")
        if not self.target_col:
            errors.append("target_col cannot be empty")
        if self.split_config:
            required_keys = {"train", "val", "test"}
            missing = required_keys - set(self.split_config)
            extra = set(self.split_config) - required_keys
            if missing:
                errors.append(f"split_config missing required keys: {sorted(missing)}")
            if extra:
                errors.append(f"split_config has unsupported keys: {sorted(extra)}")
            for split_name, split_value in self.split_config.items():
                if split_value < 0 or split_value > 1:
                    errors.append(
                        f"split_config[{split_name}] must be in [0, 1], got {split_value}"
                    )
            split_sum = sum(self.split_config.values())
            if abs(split_sum - 1.0) > 1e-6:
                errors.append(f"split_config must sum to 1.0, got {split_sum}")
        if self.scaler_type not in VALID_SCALER_TYPES:
            allowed_scalers = ", ".join(sorted(VALID_SCALER_TYPES))
            errors.append(
                f"scaler_type must be one of [{allowed_scalers}], got {self.scaler_type}"
            )
        if self.training_mode == "zero_shot" and self.num_epochs != 0:
            errors.append("training_mode=zero_shot requires num_epochs=0")
        if self.training_mode == "from_scratch" and self.freeze_backbone:
            errors.append(
                "freeze_backbone would keep a random backbone with "
                "training_mode=from_scratch"
            )

        if errors:
            raise ValueError(
                "TTMConfig validation failed:\n" + "\n".join(f"- {e}" for e in errors)
            )
