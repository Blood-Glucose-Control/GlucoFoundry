"""Model config schemas and the model registry."""

from __future__ import annotations

import importlib
import sys
from typing import Any, Literal, NamedTuple, Optional

from pydantic import (
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .base import BaseConfigSchema


def _coerce_numeric_string(value: Any, field_name: str) -> Any:
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a numeric value") from exc
    return value


class TSMixerModelConfigSchema(BaseConfigSchema):
    """Schema contract for TSMixer model YAML configs."""

    model_type: str = Field(default="tsmixer")
    model_path: Optional[str] = Field(default=None)
    training_mode: str = Field(default="from_scratch")
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)
    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)

    hidden_size: int = Field(default=64, gt=0)
    ff_size: int = Field(default=64, gt=0)
    num_blocks: int = Field(default=2, gt=0)
    activation: str = Field(default="ReLU")
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    norm_type: str = Field(default="LayerNorm")
    normalize_before: bool = Field(default=False)
    use_static_covariates: bool = Field(default=False)
    random_state: int = Field(default=42)

    learning_rate: float = Field(default=1e-3, gt=0.0)
    batch_size: int = Field(default=32, gt=0)
    num_epochs: int = Field(default=10, gt=0)
    quantile_levels: Optional[list[float]] = Field(default=None)

    covariate_cols: list[str] = Field(default_factory=list)
    target_col: str = Field(default="bg_mM")
    patient_col: str = Field(default="patient_id")
    time_col: str = Field(default="datetime")
    interval_mins: int = Field(default=5, gt=0)
    imputation_threshold_mins: int = Field(default=45, gt=0)
    min_segment_length: Optional[int] = Field(default=None, gt=0)


class SundialModelConfigSchema(BaseConfigSchema):
    """Schema contract for Sundial model YAML configs."""

    model_type: Literal["sundial"] = Field(default="sundial")
    model_path: Optional[str] = Field(default="thuml/sundial-base-128m")
    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)
    num_samples: int = Field(default=50, gt=0)
    training_mode: Literal["zero_shot"] = Field(default="zero_shot")
    freeze_backbone: bool = Field(default=True)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)


class MoiraiModelConfigSchema(BaseConfigSchema):
    """Schema contract for Moirai model YAML configs."""

    model_type: Literal["moirai"] = Field(default="moirai")
    model_path: str = Field(default="Salesforce/moirai-1.0-R-small", min_length=1)
    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)

    training_mode: Literal["zero_shot", "fine_tune"] = Field(default="fine_tune")
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)

    learning_rate: float = Field(default=1e-4, gt=0.0)
    batch_size: int = Field(default=64, gt=0)
    num_epochs: int = Field(default=10, ge=0)

    patch_size: int | Literal["auto"] = Field(default="auto")
    num_samples: int = Field(default=100, gt=0)
    past_covariate_dim: int = Field(default=0, ge=0)
    known_covariate_dim: int = Field(default=0, ge=0)
    checkpoint_path: Optional[str] = Field(default=None)
    finetune_pattern: Literal["full", "freeze_ffn", "head_only"] = Field(default="full")
    beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    beta2: float = Field(default=0.98, gt=0.0, lt=1.0)
    min_mask_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    max_mask_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    interval_mins: int = Field(default=5, gt=0)
    target_col: str = Field(default="bg_mM", min_length=1)
    covariate_cols: list[str] = Field(default_factory=list)
    known_covariate_cols: list[str] = Field(default_factory=list)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")

    @model_validator(mode="after")
    def _validate_covariate_dim(self) -> "MoiraiModelConfigSchema":
        if len(self.covariate_cols) != self.past_covariate_dim:
            raise ValueError(
                f"len(covariate_cols)={len(self.covariate_cols)} does not match "
                f"past_covariate_dim={self.past_covariate_dim}"
            )
        if len(self.known_covariate_cols) != self.known_covariate_dim:
            raise ValueError(
                f"len(known_covariate_cols)={len(self.known_covariate_cols)} does "
                f"not match known_covariate_dim={self.known_covariate_dim}"
            )
        if self.min_mask_ratio >= self.max_mask_ratio:
            raise ValueError(
                f"min_mask_ratio={self.min_mask_ratio} must be < "
                f"max_mask_ratio={self.max_mask_ratio}"
            )
        return self


class Moirai2ModelConfigSchema(MoiraiModelConfigSchema):
    """Schema contract for Moirai-2 / Moirai-MoE LoRA fine-tune YAML configs.

    Inherits the Moirai fields and adds the LoRA / variant knobs consumed by
    ``Moirai2Config`` / ``Moirai2LoraForecaster``.
    """

    model_type: Literal["moirai2"] = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        default="moirai2"
    )
    model_path: str = Field(default="Salesforce/moirai-2.0-R-small", min_length=1)
    variant: Literal["moirai2", "moirai_moe"] = Field(default="moirai2")
    lora_r: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    lora_target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj"]
    )


class TimeGradModelConfigSchema(BaseConfigSchema):
    """Schema contract for TimeGrad model YAML configs."""

    model_type: Literal["timegrad"] = Field(default="timegrad")
    model_path: Optional[str] = Field(default=None)
    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)
    training_mode: str = Field(default="from_scratch")
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    batch_size: int = Field(default=64, gt=0)
    num_epochs: int = Field(default=10, ge=0)

    diff_steps: int = Field(default=100, gt=0)
    beta_end: float = Field(default=0.1, gt=0.0)
    beta_schedule: str = Field(default="linear", min_length=1)
    loss_type: str = Field(default="l2", min_length=1)
    cell_type: str = Field(default="GRU", min_length=1)
    num_cells: int = Field(default=40, gt=0)
    num_layers: int = Field(default=2, gt=0)
    residual_layers: int = Field(default=8, gt=0)
    residual_channels: int = Field(default=8, gt=0)
    num_samples: int = Field(default=50, gt=0)
    scaling: bool = Field(default=True)
    num_batches_per_epoch: int = Field(default=100, gt=0)
    freq: str = Field(default="5T", min_length=1)

    @field_validator("learning_rate", "beta_end", mode="before")
    @classmethod
    def _normalize_numeric_fields(cls, value: Any, info: ValidationInfo) -> Any:
        field_name = info.field_name or "numeric_field"
        return _coerce_numeric_string(value, field_name)


class MomentModelConfigSchema(BaseConfigSchema):
    """Schema contract for MOMENT model YAML configs."""

    model_type: Literal["moment"] = Field(default="moment")
    model_path: str = Field(default="AutonLab/MOMENT-1-small", min_length=1)
    training_mode: str = Field(default="fine_tune")
    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)

    learning_rate: float = Field(default=1e-4, gt=0.0)
    batch_size: int = Field(default=64, gt=0)
    num_epochs: int = Field(default=10, ge=0)

    d_model: int = Field(default=512, gt=0)
    n_heads: int = Field(default=8, gt=0)
    n_layers: int = Field(default=6, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    mask_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    covariate_cols: list[str] = Field(default_factory=list)
    use_wrapper_normalization: bool = Field(default=False)
    target_col: Optional[str] = Field(default="bg_mM")
    interval_mins: Optional[int] = Field(default=5, gt=0)
    window_stride: Optional[int] = Field(default=None, gt=0)
    max_train_windows: Optional[int] = Field(default=None, gt=0)
    training_config: Optional[dict[str, Any]] = Field(default=None)
    data_config: Optional[dict[str, Any]] = Field(default=None)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")


class TotoModelConfigSchema(BaseConfigSchema):
    """Schema contract for Toto model YAML configs."""

    model_type: Literal["toto"] = Field(default="toto")
    model_path: str = Field(default="Datadog/Toto-Open-Base-1.0", min_length=1)
    training_mode: str = Field(default="fine_tune")
    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)

    learning_rate: float = Field(default=1e-4, gt=0.0)
    batch_size: int = Field(default=64, gt=0)
    num_epochs: Optional[int] = Field(default=None, ge=0)
    max_steps: Optional[int] = Field(default=None, gt=0)
    min_lr: float = Field(default=1e-5, ge=0.0)
    warmup_steps: int = Field(default=200, ge=0)
    stable_steps: int = Field(default=1000, ge=0)
    decay_steps: int = Field(default=1000, ge=0)
    train_batch_size: int = Field(default=4, gt=0)
    val_batch_size: int = Field(default=1, gt=0)
    val_prediction_len: int = Field(default=96, gt=0)
    num_samples: Optional[int] = Field(default=None, gt=0)
    samples_per_batch: int = Field(default=10, gt=0)
    eval_batch_size: Optional[int] = Field(default=64, gt=0)
    covariate_cols: list[str] = Field(default_factory=list)

    @field_validator("learning_rate", "min_lr", mode="before")
    @classmethod
    def _normalize_learning_rate_fields(cls, value: Any, info: ValidationInfo) -> Any:
        field_name = info.field_name or "learning_rate"
        return _coerce_numeric_string(value, field_name)


class TimesFMModelConfigSchema(BaseConfigSchema):
    """Schema contract for TimesFM model YAML configs."""

    model_type: Literal["timesfm"] = Field(default="timesfm")
    model_path: str = Field(default="google/timesfm-2.0-500m-pytorch", min_length=1)

    training_mode: str = Field(default="fine_tune")
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)

    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)

    batch_size: int = Field(default=32, gt=0)
    num_epochs: int = Field(default=10, ge=0)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    gradient_accumulation_steps: int = Field(default=4, gt=0)
    torch_dtype: Literal["bfloat16", "float16", "float32"] = Field(default="bfloat16")

    loss_fn: Literal[
        "pinball",
        "mse",
        "joint",
        "dilate",
        "dilate_pinball",
        "dilate_pinball_median",
    ] = Field(default="pinball")
    dilate_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    dilate_gamma: float = Field(default=0.01, gt=0.0)
    dilate_weight: float = Field(default=0.5, ge=0.0)

    target_col: str = Field(default="bg_mM", min_length=1)
    interval_mins: int = Field(default=5, gt=0)
    imputation_threshold_mins: int = Field(default=45, gt=0)
    freq_type: int = Field(default=0, ge=0)

    eval_during_training: bool = Field(default=True)
    eval_temporal_frac: float = Field(default=0.10, gt=0.0, lt=1.0)
    eval_subsample: Optional[int] = Field(default=None, gt=0)

    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    val_patient_ratio: float = Field(default=0.2, ge=0.0, lt=1.0)
    window_stride: Optional[int] = Field(default=None, gt=0)

    @field_validator(
        "learning_rate",
        "weight_decay",
        "dilate_alpha",
        "dilate_gamma",
        "dilate_weight",
        mode="before",
    )
    @classmethod
    def _normalize_numeric_fields(cls, value: Any, info: ValidationInfo) -> Any:
        field_name = info.field_name or "numeric_field"
        return _coerce_numeric_string(value, field_name)

    @field_validator("quantiles")
    @classmethod
    def _validate_quantiles(cls, levels: list[float]) -> list[float]:
        if not levels:
            raise ValueError("quantiles must not be empty")
        if levels != sorted(levels):
            raise ValueError("quantiles must be sorted in ascending order")
        if len(set(levels)) != len(levels):
            raise ValueError("quantiles must not contain duplicates")
        for level in levels:
            if level <= 0.0 or level >= 1.0:
                raise ValueError(f"quantiles entries must be in (0, 1), got {level}")
        return levels


class TimesFM3ModelConfigSchema(BaseConfigSchema):
    """Schema contract for standalone TimesFM 3.0 model YAML configs.

    Separate from :class:`TimesFMModelConfigSchema` (the published HF-Transformers
    TimesFM family); TimesFM 3.0 runs on the native ``timesfm3`` package and
    supports native past-only covariates plus LoRA fine-tuning.
    """

    model_type: Literal["timesfm3"] = Field(default="timesfm3")
    model_path: str = Field(default="google/timesfm-3.0-pytorch", min_length=1)

    training_mode: str = Field(default="fine_tune")
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)
    device: Optional[str] = Field(default=None)

    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)

    batch_size: int = Field(default=32, gt=0)
    num_epochs: int = Field(default=10, ge=0)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    early_stopping_patience: int = Field(default=3, ge=0)
    val_fraction: float = Field(default=0.2, ge=0.0, lt=1.0)
    window_stride: Optional[int] = Field(default=None, gt=0)
    max_train_windows: int = Field(default=2048, gt=0)
    covariate_jitter: float = Field(default=1e-3, ge=0.0)

    target_col: str = Field(default="bg_mM", min_length=1)
    covariate_cols: list[str] = Field(default_factory=list)
    make_positive: bool = Field(default=True)
    quantiles: list[float] = Field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )

    lora_r: int = Field(default=8, gt=0)
    lora_alpha: int = Field(default=16, gt=0)
    lora_dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    lora_target_modules: str = Field(default="all-linear", min_length=1)

    @field_validator(
        "learning_rate",
        "weight_decay",
        "grad_clip_norm",
        "val_fraction",
        "covariate_jitter",
        "lora_dropout",
        mode="before",
    )
    @classmethod
    def _normalize_numeric_fields(cls, value: Any, info: ValidationInfo) -> Any:
        field_name = info.field_name or "numeric_field"
        return _coerce_numeric_string(value, field_name)

    @field_validator("quantiles")
    @classmethod
    def _validate_quantiles(cls, levels: list[float]) -> list[float]:
        if not levels:
            raise ValueError("quantiles must not be empty")
        if levels != sorted(levels):
            raise ValueError("quantiles must be sorted in ascending order")
        if len(set(levels)) != len(levels):
            raise ValueError("quantiles must not contain duplicates")
        for level in levels:
            if level <= 0.0 or level >= 1.0:
                raise ValueError(f"quantiles entries must be in (0, 1), got {level}")
        return levels


class AutoGluonModelConfigSchema(BaseConfigSchema):
    """Shared schema surface for AutoGluon-backed model families."""

    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)
    training_mode: str = Field(default="from_scratch")

    min_segment_length: Optional[int] = Field(default=None, gt=0)
    imputation_threshold_mins: int = Field(default=45, gt=0)

    covariate_cols: list[str] = Field(default_factory=list)
    target_col: str = Field(default="bg_mM", min_length=1)
    patient_col: str = Field(default="patient_id", min_length=1)
    time_col: str = Field(default="datetime", min_length=1)
    interval_mins: int = Field(default=5, gt=0)

    eval_metric: str = Field(default="WQL", min_length=1)
    enable_ensemble: bool = Field(default=False)
    time_limit: Optional[int] = Field(default=None, gt=0)
    quantile_levels: Optional[list[float]] = Field(default=None)

    @field_validator("quantile_levels")
    @classmethod
    def _validate_quantile_levels(
        cls, levels: Optional[list[float]]
    ) -> Optional[list[float]]:
        if levels is None:
            return None
        if not levels:
            raise ValueError("quantile_levels must not be empty when provided")
        if levels != sorted(levels):
            raise ValueError("quantile_levels must be sorted in ascending order")
        if len(set(levels)) != len(levels):
            raise ValueError("quantile_levels must not contain duplicates")
        for level in levels:
            if level <= 0.0 or level >= 1.0:
                raise ValueError(
                    f"quantile_levels entries must be in (0, 1), got {level}"
                )
        return levels


class Chronos2ModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for Chronos-2 (AutoGluon backend) YAML configs."""

    model_type: Literal["chronos2"] = Field(default="chronos2")
    model_path: Optional[str] = Field(default="autogluon/chronos-2")
    training_mode: str = Field(default="fine_tune")
    freeze_backbone: bool = Field(default=False)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)

    fine_tune_steps: int = Field(default=15000, gt=0)
    # AutoGluon's name for the learning rate; Chronos-2 has no ``learning_rate``.
    fine_tune_lr: float = Field(default=1e-5, gt=0.0)
    fine_tune_mode: Literal["lora", "full"] = Field(default="lora")
    fine_tune_lora_config: Optional[dict[str, Any]] = Field(default=None)
    fine_tune_context_length: Optional[int] = Field(default=None, gt=0)
    extra_fine_tune_trainer_kwargs: Optional[dict[str, Any]] = Field(default=None)
    fine_tune_batch_size: Optional[int] = Field(default=None, gt=0)
    batch_size: Optional[int] = Field(default=None, gt=0)
    fine_tune_logging_steps: Optional[int] = Field(default=None, gt=0)
    eval_during_fine_tune: bool = Field(default=True)
    cross_learning: bool = Field(default=False)
    fine_tune_eval_max_items: Optional[int] = Field(default=None, gt=0)
    target_scaler: Optional[str] = Field(default=None)
    min_past: int = Field(default=1, gt=0)
    checkpoint_save_steps: Optional[int] = Field(default=None, gt=0)
    covariate_cols: list[str] = Field(default_factory=list)
    known_covariate_cols: list[str] = Field(default_factory=list)
    joint_target_cols: list[str] = Field(default_factory=list)

    @field_validator("fine_tune_lr", mode="before")
    @classmethod
    def _normalize_fine_tune_lr(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "fine_tune_lr")

    @model_validator(mode="after")
    def _validate_joint_target_columns(self) -> "Chronos2ModelConfigSchema":
        if len(self.joint_target_cols) == 1:
            raise ValueError(
                "joint_target_cols must have 0 or >=2 entries; a single entry is invalid"
            )
        if self.joint_target_cols and self.target_col not in self.joint_target_cols:
            raise ValueError(
                f"target_col '{self.target_col}' must be present in joint_target_cols"
            )
        return self


class NaiveBaselineModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for Naive/Average AutoGluon baseline configs."""

    model_type: Literal["naive_baseline"] = Field(default="naive_baseline")
    model_name: Literal["Naive", "Average"] = Field(default="Naive")


class StatisticalModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for AutoGluon statistical model configs."""

    model_type: Literal["statistical"] = Field(default="statistical")
    model_name: Literal["AutoARIMA", "Theta", "NPTS"] = Field(default="AutoARIMA")
    autoarima_max_p: int = Field(default=3, gt=0)
    autoarima_max_q: int = Field(default=3, gt=0)
    autoarima_d: Optional[int] = Field(default=None, ge=0)
    autoarima_D: Optional[int] = Field(default=None, ge=0)
    theta_decomposition_type: Literal["additive", "multiplicative"] = Field(
        default="additive"
    )


class DeepARModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for DeepAR AutoGluon configs."""

    model_type: Literal["deepar"] = Field(default="deepar")
    hidden_size: int = Field(default=64, gt=0)
    num_layers: int = Field(default=2, gt=0)
    dropout_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    num_batches_per_epoch: int = Field(default=50, gt=0)
    batch_size: int = Field(default=128, gt=0)
    max_epochs: int = Field(default=100, gt=0)
    early_stopping_patience: int = Field(default=20, ge=0)
    gradient_clip_val: float = Field(default=10.0, ge=0.0)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")


class PatchTSTModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for PatchTST AutoGluon configs."""

    model_type: Literal["patchtst"] = Field(default="patchtst")
    patch_len: int = Field(default=16, gt=0)
    stride: int = Field(default=8, gt=0)
    d_model: int = Field(default=128, gt=0)
    nhead: int = Field(default=16, gt=0)
    num_encoder_layers: int = Field(default=3, gt=0)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=1e-8, ge=0.0)
    num_batches_per_epoch: int = Field(default=100, gt=0)
    batch_size: int = Field(default=256, gt=0)
    max_epochs: int = Field(default=100, gt=0)
    early_stopping_patience: int = Field(default=20, ge=0)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")

    @field_validator("weight_decay", mode="before")
    @classmethod
    def _normalize_weight_decay(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "weight_decay")

    @model_validator(mode="after")
    def _validate_attention_head_factor(self) -> "PatchTSTModelConfigSchema":
        if self.d_model % self.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        return self


class TFTModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for Temporal Fusion Transformer AutoGluon configs."""

    model_type: Literal["tft"] = Field(default="tft")
    hidden_dim: int = Field(default=32, gt=0)
    variable_dim: int = Field(default=32, gt=0)
    num_heads: int = Field(default=4, gt=0)
    dropout_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    num_outputs: int = Field(default=1, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    num_batches_per_epoch: int = Field(default=50, gt=0)
    batch_size: int = Field(default=256, gt=0)
    max_epochs: int = Field(default=100, gt=0)
    early_stopping_patience: int = Field(default=20, ge=0)
    gradient_clip_val: float = Field(default=1.0, ge=0.0)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")


class TiDEModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for TiDE (AutoGluon backend) YAML configs."""

    model_type: Literal["tide"] = Field(default="tide")
    training_mode: str = Field(default="from_scratch")
    forecast_length: int = Field(default=72, gt=0)

    encoder_hidden_dim: int = Field(default=256, gt=0)
    decoder_hidden_dim: int = Field(default=256, gt=0)
    temporal_hidden_dim: int = Field(default=256, gt=0)
    num_layers_encoder: int = Field(default=2, gt=0)
    num_layers_decoder: int = Field(default=2, gt=0)
    distr_hidden_dim: int = Field(default=8, gt=0)
    layer_norm: bool = Field(default=True)
    decoder_output_dim: int = Field(default=16, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    scaling: Literal["mean"] = Field(default="mean")

    learning_rate: float = Field(default=1.0e-3, gt=0.0)
    num_batches_per_epoch: int = Field(default=300, gt=0)
    batch_size: int = Field(default=256, gt=0)
    gradient_clip_val: float = Field(default=1.0, ge=0.0)
    precision: str = Field(default="16-mixed", min_length=1)
    early_stopping_patience: int = Field(default=20, ge=0)
    max_epochs: int = Field(default=100, gt=0)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")

    @model_validator(mode="after")
    def _validate_encoder_decoder_dims(self) -> "TiDEModelConfigSchema":
        if self.encoder_hidden_dim != self.decoder_hidden_dim:
            raise ValueError(
                "encoder_hidden_dim must equal decoder_hidden_dim for TiDE"
            )
        if self.training_mode != "from_scratch":
            raise ValueError("training_mode must be 'from_scratch' for TiDE")
        return self


class GBMModelConfigSchema(AutoGluonModelConfigSchema):
    """Schema contract for GBM tabular (AutoGluon backend) YAML configs.

    Wraps AutoGluon's RecursiveTabular / DirectTabular reductions with a
    gradient-boosting backend (LightGBM / CatBoost / XGBoost).
    """

    model_type: Literal["gbm"] = Field(default="gbm")
    training_mode: str = Field(default="from_scratch")
    context_length: int = Field(default=288, gt=0)
    forecast_length: int = Field(default=24, gt=0)

    strategy: Literal["recursive", "direct"] = Field(default="recursive")
    backend: Literal["lightgbm", "catboost", "xgboost"] = Field(default="lightgbm")

    lags: Optional[list[int]] = Field(default=None)
    differences: Optional[list[int]] = Field(default=None)
    target_scaler: Optional[str] = Field(default=None)
    max_num_items: Optional[int] = Field(default=None, gt=0)
    max_num_samples: Optional[int] = Field(default=None, gt=0)
    model_hyperparameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("lags", "differences")
    @classmethod
    def _validate_positive_int_lists(
        cls, values: Optional[list[int]]
    ) -> Optional[list[int]]:
        if values is None:
            return None
        for value in values:
            if value <= 0:
                raise ValueError("lags/differences entries must be positive integers")
        return values


class BaselinesModelConfigSchema(BaseConfigSchema):
    """Schema contract for the dependency-light ``baselines`` family.

    A single schema whose ``model_name`` selects one of five point-forecast
    variants (``naive_last``, ``mean``, ``drift``, ``seasonal_naive``,
    ``linear``). Only ``linear`` trains (a scikit-learn Ridge), controlled by
    ``ridge_alpha``. The family is univariate; ``covariate_cols`` is accepted for
    pipeline compatibility but ignored by every variant.
    """

    model_type: Literal["baselines"] = Field(default="baselines")
    training_mode: str = Field(default="from_scratch")
    context_length: int = Field(default=288, gt=0)
    forecast_length: int = Field(default=24, gt=0)

    model_name: Literal["naive_last", "mean", "drift", "seasonal_naive", "linear"] = (
        Field(default="naive_last")
    )
    ridge_alpha: float = Field(default=1.0, gt=0.0)

    covariate_cols: list[str] = Field(default_factory=list)
    target_col: str = Field(default="bg_mM", min_length=1)
    patient_col: str = Field(default="patient_id", min_length=1)
    time_col: str = Field(default="datetime", min_length=1)
    interval_mins: int = Field(default=5, gt=0)

    @field_validator("ridge_alpha", mode="before")
    @classmethod
    def _normalize_ridge_alpha(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "ridge_alpha")


class TTMSplitConfigSchema(BaseConfigSchema):
    """Schema contract for TTM train/val/test split configuration."""

    train: float = Field(default=0.9, ge=0.0, le=1.0)
    val: float = Field(default=0.05, ge=0.0, le=1.0)
    test: float = Field(default=0.05, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_split_sum(self) -> "TTMSplitConfigSchema":
        split_sum = self.train + self.val + self.test
        if abs(split_sum - 1.0) > 1e-6:
            raise ValueError(f"split_config must sum to 1.0, got {split_sum}")
        return self


class TTMModelConfigSchema(BaseConfigSchema):
    """Schema contract for TTM (TinyTimeMixer) YAML configs."""

    model_type: Literal["ttm"] = Field(default="ttm")
    model_path: str = Field(
        default="ibm-granite/granite-timeseries-ttm-r2", min_length=1
    )
    context_length: int = Field(default=512, gt=0)
    forecast_length: int = Field(default=96, gt=0)
    prediction_filter_length: Optional[int] = Field(default=None, gt=0)

    training_mode: Literal["zero_shot", "fine_tune", "from_scratch"] = Field(
        default="fine_tune"
    )
    freeze_backbone: bool = Field(default=False)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    batch_size: int = Field(default=64, gt=0)
    num_epochs: int = Field(default=10, ge=0)
    warmup_steps: int = Field(default=1000, ge=0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    gradient_clip_val: float = Field(default=1.0, ge=0.0)
    eval_strategy: Literal["steps", "epoch", "no"] = Field(default="steps")
    eval_steps: int = Field(default=1000, gt=0)
    save_steps: int = Field(default=2000, gt=0)
    logging_steps: int = Field(default=100, gt=0)
    early_stopping_patience: int = Field(default=10, ge=0)
    metric_for_best_model: str = Field(default="eval_loss", min_length=1)
    greater_is_better: bool = Field(default=False)
    fp16: bool = Field(default=True)
    dataloader_num_workers: int = Field(default=2, ge=0)
    use_cpu: bool = Field(default=False)
    loss_function: Literal["mse", "mae", "huber", "pinball"] = Field(default="mse")

    scaler_type: Literal["standard", "minmax"] = Field(default="standard")
    use_tracking_callback: bool = Field(default=True)
    find_optimal_lr: bool = Field(default=False)
    fewshot_percent: int = Field(default=5, ge=0, le=100)
    logging_dir: Optional[str] = Field(default=None)
    covariate_cols: list[str] = Field(default_factory=list)
    target_col: str = Field(default="bg_mM", min_length=1)
    resolution_min: int = Field(default=5, gt=0)
    split_config: TTMSplitConfigSchema = Field(default_factory=TTMSplitConfigSchema)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")


class CgmJepaModelConfigSchema(BaseConfigSchema):
    """Schema contract for CGM-JEPA (encoder + quantile head) YAML configs.

    The encoder was pre-trained on 24 h windows (288 steps at 5 min) split into
    hourly patches of 12, so ``context_length`` must be a multiple of 12.
    ``pretrained_subfolder`` picks the published weights; leave it out to use
    the default ``cgm_jepa`` weights.
    """

    model_type: Literal["cgm_jepa"] = Field(default="cgm_jepa")
    model_path: Optional[str] = Field(default="CRUISEResearchGroup/CGM-JEPA")
    training_mode: Literal["fine_tune", "from_scratch"] = Field(default="fine_tune")
    context_length: int = Field(default=288, gt=0)
    forecast_length: int = Field(default=24, gt=0)
    use_cpu: bool = Field(default=False)
    fp16: bool = Field(default=True)

    learning_rate: float = Field(default=1e-3, gt=0.0)
    batch_size: int = Field(default=128, gt=0)
    num_epochs: int = Field(default=20, ge=0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    loss_function: Literal["pinball", "mse", "mae"] = Field(default="pinball")
    quantile_levels: Optional[list[float]] = Field(default=None)
    early_stopping_patience: int = Field(default=10, ge=0)
    val_fraction: float = Field(default=0.2, ge=0.0, lt=1.0)

    pretrained_subfolder: Literal["cgm_jepa", "x_cgm_jepa"] = Field(default="cgm_jepa")
    pretrained_repo_id: Optional[str] = Field(default=None)
    pretrained_local_dir: Optional[str] = Field(default=None)
    freeze_encoder: bool = Field(default=True)
    encoder_lr_mult: float = Field(default=0.1, ge=0.0)
    head_type: Literal["linear", "mlp"] = Field(default="mlp")
    head_hidden: int = Field(default=256, gt=0)
    head_dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    token_pool: Literal["mean", "last", "mean_last", "all"] = Field(default="mean_last")
    out_scale_mgdl: float = Field(default=50.0, gt=0.0)
    window_stride: int = Field(default=6, gt=0)
    max_train_windows: Optional[int] = Field(default=None, gt=0)
    seed: int = Field(default=42)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _normalize_learning_rate(cls, value: Any) -> Any:
        return _coerce_numeric_string(value, "learning_rate")

    @field_validator("context_length")
    @classmethod
    def _validate_context_length(cls, value: int) -> int:
        if value % 12 != 0:
            raise ValueError("context_length must be a multiple of 12 (hourly patches)")
        if value < 24:
            raise ValueError(
                "context_length must be at least 24 (the 1-h change feature needs "
                "a reading 12 steps before the last one)"
            )
        return value


class ModelEntry(NamedTuple):
    """What the factory needs to know about one model type.

    The classes are named as ``"module:Class"`` and imported on use, so the
    registry itself needs none of the models' packages.
    """

    schema_type: type[BaseConfigSchema]
    config: str
    forecaster: str
    #: A pretrained model: it predicts without fitting unless asked to fine-tune.
    zero_shot: bool = False
    #: ``load()`` takes a config built from the caller's settings. Otherwise
    #: the checkpoint's saved config is used.
    load_with_config: bool = False

    def config_class(self) -> type:
        """The model's config class. Importable without the model's packages."""
        module_name, _, class_name = self.config.partition(":")
        return getattr(_import_config_module(module_name), class_name)

    def forecaster_class(self) -> type:
        """The model class. Needs the model's packages."""
        module_name, _, class_name = self.forecaster.partition(":")
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"Could not import {self.forecaster}: {exc}. Each model has its "
                "own packages; install them with "
                "`source scripts/setup_model_env.sh <model>`."
            ) from exc
        return getattr(module, class_name)


def _import_config_module(module_name: str) -> Any:
    """Import a model's config module, even without the model's packages.

    A model package's ``__init__`` imports its config module first and its
    model second, and only the model needs the model's packages. When that
    second import fails, the config module has still been imported and is
    usable. A config module that builds on another model's (Moirai 2 on
    Moirai) gets there in two attempts.
    """
    while True:
        imported_before = len(sys.modules)
        try:
            return importlib.import_module(module_name)
        except ImportError:
            if module_name in sys.modules:
                return sys.modules[module_name]
            if len(sys.modules) == imported_before:
                raise


def _entry(
    schema_type: type[BaseConfigSchema],
    package: str,
    config: str,
    forecaster: str,
    **flags: bool,
) -> ModelEntry:
    return ModelEntry(
        schema_type=schema_type,
        config=f"src.models.{package}.config:{config}",
        forecaster=f"src.models.{package}.model:{forecaster}",
        **flags,
    )


#: Every model type the workflows can build. Adding a model means adding its
#: entry here; nothing else lists the model types.
MODEL_REGISTRY: dict[str, ModelEntry] = {
    "baselines": _entry(
        BaselinesModelConfigSchema,
        "baselines",
        "BaselinesConfig",
        "BaselinesForecaster",
    ),
    "cgm_jepa": _entry(
        CgmJepaModelConfigSchema, "cgm_jepa", "CgmJepaConfig", "CgmJepaForecaster"
    ),
    "chronos2": _entry(
        Chronos2ModelConfigSchema,
        "chronos2",
        "Chronos2Config",
        "Chronos2Forecaster",
        zero_shot=True,
    ),
    "deepar": _entry(
        DeepARModelConfigSchema, "deepar", "DeepARConfig", "DeepARForecaster"
    ),
    "gbm": _entry(GBMModelConfigSchema, "gbm", "GBMConfig", "GBMForecaster"),
    "moirai": _entry(
        MoiraiModelConfigSchema,
        "moirai",
        "MoiraiConfig",
        "MoiraiForecaster",
        zero_shot=True,
        load_with_config=True,
    ),
    "moirai2": _entry(
        Moirai2ModelConfigSchema,
        "moirai2",
        "Moirai2Config",
        "Moirai2LoraForecaster",
        zero_shot=True,
        load_with_config=True,
    ),
    "moment": _entry(
        MomentModelConfigSchema,
        "moment",
        "MomentConfig",
        "MomentForecaster",
        zero_shot=True,
        load_with_config=True,
    ),
    "naive_baseline": _entry(
        NaiveBaselineModelConfigSchema,
        "naive_baseline",
        "NaiveBaselineConfig",
        "NaiveBaselineForecaster",
    ),
    "patchtst": _entry(
        PatchTSTModelConfigSchema, "patchtst", "PatchTSTConfig", "PatchTSTForecaster"
    ),
    "statistical": _entry(
        StatisticalModelConfigSchema,
        "statistical",
        "StatisticalConfig",
        "StatisticalForecaster",
    ),
    "sundial": _entry(
        SundialModelConfigSchema,
        "sundial",
        "SundialConfig",
        "SundialForecaster",
        zero_shot=True,
        load_with_config=True,
    ),
    "tft": _entry(TFTModelConfigSchema, "tft", "TFTConfig", "TFTForecaster"),
    "tide": _entry(TiDEModelConfigSchema, "tide", "TiDEConfig", "TiDEForecaster"),
    "timegrad": _entry(
        TimeGradModelConfigSchema,
        "timegrad",
        "TimeGradConfig",
        "TimeGradForecaster",
        load_with_config=True,
    ),
    "timesfm": _entry(
        TimesFMModelConfigSchema,
        "timesfm",
        "TimesFMConfig",
        "TimesFMForecaster",
        zero_shot=True,
        load_with_config=True,
    ),
    "timesfm3": _entry(
        TimesFM3ModelConfigSchema,
        "timesfm3",
        "TimesFM3Config",
        "TimesFM3Forecaster",
        zero_shot=True,
        load_with_config=True,
    ),
    "toto": _entry(
        TotoModelConfigSchema, "toto", "TotoConfig", "TotoForecaster", zero_shot=True
    ),
    "tsmixer": _entry(
        TSMixerModelConfigSchema, "tsmixer", "TSMixerConfig", "TSMixerForecaster"
    ),
    "ttm": _entry(
        TTMModelConfigSchema,
        "ttm",
        "TTMConfig",
        "TTMForecaster",
        zero_shot=True,
        load_with_config=True,
    ),
}


def get_model_entry(model_type: str) -> ModelEntry:
    """The registry entry for *model_type*, or a ``ValueError`` naming the known types."""
    entry = MODEL_REGISTRY.get(model_type.lower()) if model_type else None
    if entry is None:
        raise ValueError(
            f"Unknown model type: {model_type!r}. "
            f"Known types: {', '.join(sorted(MODEL_REGISTRY))}"
        )
    return entry


def build_model_runtime_config(
    model_type: str, config_data: dict[str, Any]
) -> dict[str, Any]:
    """Validate *config_data* against the model's schema and fill its defaults."""
    schema_type = get_model_entry(model_type).schema_type
    try:
        schema = schema_type.model_validate(config_data)
    except ValidationError as exc:
        details = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", "validation error")
            details.append(f"  - {loc}: {msg}" if loc else f"  - {msg}")
        raise ValueError(
            f"Invalid config for model_type={model_type} via "
            f"{schema_type.__name__}:\n" + "\n".join(details)
        ) from exc
    return schema.model_dump(exclude_none=True)
