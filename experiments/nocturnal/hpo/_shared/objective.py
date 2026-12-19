# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Model-agnostic per-trial objective for the nocturnal HPO sweeps.

Each trial: build a model from the family's suggested hyperparameters, fit it on
the fit rows (skipped for zero-shot models unless the point asks for
``training_mode="fine_tune"``), evaluate it on the midnight-anchored episodes of
the **validation** split (carved from training data, see
:mod:`experiments.nocturnal.hpo._shared.data`) via
:func:`experiments.nocturnal.eval.evaluate_nocturnal_forecasting`, and return the
primary reported metric (WQL by default). RMSE / Brier@3.9 / MACE / coverage /
DILATE are logged as trial user attributes.

The covariates a model sees come from the study's fixed ``input_set`` (see
:mod:`experiments.nocturnal.hpo._shared.covariates`), never from the search
space.
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import optuna
import pandas as pd

from experiments.nocturnal.eval import evaluate_nocturnal_forecasting
from experiments.nocturnal.hpo._shared.covariates import (
    DEFAULT_INPUT_SET,
    covariates_for_input_set,
)
from experiments.nocturnal.hpo._shared.data import PATIENT_COL, NocturnalData
from src.models.parameters import ParameterCount, count_parameters
from src.workflows.forecasting.modeling import (
    ZERO_SHOT_INFERENCE_MODEL_TYPES,
    ModelFactory,
    create_model_and_config,
    get_model_config_schema,
)

logger = logging.getLogger(__name__)

# Maps an engine metric name (e.g. "wql") to the key returned by
# evaluate_nocturnal_forecasting (e.g. "overall_wql").
_METRIC_KEYS: Dict[str, str] = {
    "wql": "overall_wql",
    "rmse": "overall_rmse",
    "brier": "overall_brier",
    "mace": "overall_mace",
}

# Non-scalar result keys (arrays / per-patient records) that must not be logged
# as Optuna user attrs.
_NON_SCALAR_RESULT_KEYS = frozenset({"per_patient", "per_episode", "quantile_levels"})


def should_fit(model: Any, point: Dict[str, Any]) -> bool:
    """Fit unless the model is zero-shot and the point does not ask to fine-tune.

    Foundation families put ``training_mode="fine_tune"`` in their point; without
    this, their fine-tuning dimensions would be sampled but never used.
    """
    if not getattr(model, "supports_zero_shot", False):
        return True
    return point.get("training_mode") == "fine_tune"


def _config_has_field(model_type: str, name: str, *, default: bool) -> bool:
    schema = get_model_config_schema(model_type)
    if schema is None:
        return default
    return name in getattr(schema, "model_fields", {})


def config_accepts_covariates(model_type: str) -> bool:
    """Whether *model_type*'s config schema has a ``covariate_cols`` field.

    TimesFM's schema rejects the key outright, even as an empty list.
    """
    return _config_has_field(model_type, "covariate_cols", default=True)


def config_has_covariate_dim(model_type: str) -> bool:
    """Whether *model_type*'s config declares ``past_covariate_dim``.

    Moirai and Moirai 2 require it to equal ``len(covariate_cols)``.
    """
    return _config_has_field(model_type, "past_covariate_dim", default=False)


def build_trial_model(
    model_type: str, model_kwargs: Dict[str, Any], *, fine_tune: bool
) -> Any:
    """Build the trial's model, honouring ``training_mode="fine_tune"``.

    ``create_model_and_config`` always builds zero-shot inference types
    (Chronos-2, Moirai, TimesFM, ...) with ``training_mode="zero_shot"`` and no
    epochs. Fine-tune points go through the training pipeline's
    ``ModelFactory.create_finetune_config`` instead.
    """
    if fine_tune and model_type.lower() in ZERO_SHOT_INFERENCE_MODEL_TYPES:
        extra = dict(model_kwargs)
        config = ModelFactory.create_finetune_config(
            model_type=model_type.lower(),
            context_length=int(extra.pop("context_length")),
            forecast_length=int(extra.pop("forecast_length")),
            batch_size=extra.pop("batch_size", None),
            learning_rate=extra.pop("learning_rate", None),
            extra_config=extra,
        )
        return ModelFactory.create_model(config)
    model, _config = create_model_and_config(model_type, **model_kwargs)
    return model


def warn_on_sparse_covariates(
    frame: pd.DataFrame,
    covariate_cols: Sequence[str],
    *,
    min_patient_fraction: float = 0.8,
) -> Dict[str, float]:
    """Warn when a fixed covariate has no data for many patients.

    Returns, per covariate, the fraction of patients with any non-missing
    value (e.g. Brown 2019 has no COB, so pooled ``iob_cob`` studies feed its
    patients an empty channel).
    """
    fractions: Dict[str, float] = {}
    if not covariate_cols or frame.empty:
        return fractions
    for col in covariate_cols:
        if col not in frame.columns:
            fractions[col] = 0.0
        else:
            has_data = pd.Series(frame[col].notna()).groupby(frame[PATIENT_COL]).any()
            fractions[col] = float(np.mean(has_data.to_numpy()))
        if fractions[col] < min_patient_fraction:
            logger.warning(
                "Covariate %r has data for only %.0f%% of validation patients; "
                "trials will see an empty channel for the rest.",
                col,
                100 * fractions[col],
            )
    return fractions


def _record_parameters(trial: optuna.Trial, model: Any) -> ParameterCount:
    """Count *model*'s parameters and store the count (or why not) on the trial."""
    params = count_parameters(model)
    trial.set_user_attr("parameter_count_method", params.method)
    if params.total is None:
        trial.set_user_attr("parameter_count_reason", params.reason)
    else:
        trial.set_user_attr("n_parameters", params.total)
        trial.set_user_attr("n_trainable_parameters", params.trainable)
        # A lazy pipeline counted before its first prediction left a reason;
        # Optuna can't delete attrs, so clear it once the recount succeeds.
        if "parameter_count_reason" in trial.user_attrs:
            trial.set_user_attr("parameter_count_reason", None)
    return params


def _jsonable(value: Any) -> Any:
    """Make a model kwarg storable as an Optuna user attr (JSON)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    return str(value)


class NocturnalObjective:
    """Callable Optuna objective that trains + scores one config per trial."""

    def __init__(
        self,
        data: NocturnalData,
        bounds: Any,
        output_root: str | Path,
        *,
        model_type: str,
        forecast_length: int,
        primary_metric: str = "wql",
        gpu_label: str = "",
        compute_dilate: bool = False,
        keep_models: bool = False,
        flop_probe_episodes: int = 8,
        input_set: str = DEFAULT_INPUT_SET,
        covariate_cols: Optional[Sequence[str]] = None,
    ) -> None:
        self.data = data
        self.bounds = bounds
        self.output_root = Path(output_root)
        self.model_type = model_type
        self.forecast_length = int(forecast_length)
        self.primary_metric = primary_metric
        self.gpu_label = gpu_label
        self.compute_dilate = bool(compute_dilate)
        self.keep_models = bool(keep_models)
        self.flop_probe_episodes = int(flop_probe_episodes)
        self.input_set = input_set
        self.covariate_cols: List[str] = (
            list(covariate_cols)
            if covariate_cols is not None
            else covariates_for_input_set(input_set, model_type)
        )
        self.config_has_covariates = config_accepts_covariates(model_type)
        self.config_has_covariate_dim = config_has_covariate_dim(model_type)

    def _result_key(self, metric: str) -> str:
        return _METRIC_KEYS.get(metric, f"overall_{metric}")

    def __call__(self, trial: optuna.Trial) -> float:
        point: Dict[str, Any] = self.bounds.suggest(trial)
        if "covariate_cols" in point:
            raise ValueError(
                "Search spaces must not set covariate_cols; the study's input_set "
                "fixes the covariates."
            )
        context_length = int(point["context_length"])
        covariate_cols = list(self.covariate_cols)

        model_kwargs = dict(point)
        model_kwargs["context_length"] = context_length
        model_kwargs["forecast_length"] = self.forecast_length
        # Explicit whenever the config has the field: some default to
        # covariates (Chronos-2 and TimesFM3 default to ["iob"]), which would
        # make a glucose study fit with IOB and then predict without it.
        if covariate_cols or self.config_has_covariates:
            model_kwargs["covariate_cols"] = covariate_cols
        if self.config_has_covariate_dim:
            model_kwargs["past_covariate_dim"] = len(covariate_cols)

        model = build_trial_model(
            self.model_type,
            model_kwargs,
            fine_tune=point.get("training_mode") == "fine_tune",
        )
        fit = should_fit(model, point)
        trial.set_user_attr("context_length", context_length)
        trial.set_user_attr("input_set", self.input_set)
        trial.set_user_attr("covariate_cols", covariate_cols)
        trial.set_user_attr("model_kwargs", _jsonable(model_kwargs))
        trial.set_user_attr("fitted", fit)
        trial.set_user_attr("gpu", self.gpu_label)
        # Tells a disabled FLOP probe from one that counted nothing.
        trial.set_user_attr("flop_probe_episodes", self.flop_probe_episodes)

        trial_dir = self.output_root / f"trial_{trial.number:05d}"
        try:
            started = time.perf_counter()
            if fit:
                model.fit(train_data=self.data.train, output_dir=str(trial_dir))
            fitted_at = time.perf_counter()
            trial.set_user_attr("fit_seconds", fitted_at - started)
            # Before evaluation, so failed evaluations still record the count.
            params = _record_parameters(trial, model)

            results = evaluate_nocturnal_forecasting(
                model=model,
                holdout_data=self.data.validation,
                context_length=context_length,
                forecast_length=self.forecast_length,
                covariate_cols=covariate_cols or None,
                probabilistic=True,
                compute_dilate=self.compute_dilate,
                flop_probe_episodes=self.flop_probe_episodes,
            )
            trial.set_user_attr("eval_seconds", time.perf_counter() - fitted_at)
            proxy = results.get("compute_proxy")
            if proxy is not None:
                trial.set_user_attr("forward_flops_per_episode", proxy["value"])
            if params.total is None:
                # Zero-shot pipelines load lazily at the first prediction.
                params = _record_parameters(trial, model)
        finally:
            if not self.keep_models and trial_dir.exists():
                shutil.rmtree(trial_dir, ignore_errors=True)

        # Log every scalar summary metric the evaluator produced (overall_* plus
        # coverage/sharpness/DILATE/episode counts) so stored trial metadata
        # matches evaluate_nocturnal_forecasting's output. Non-scalar records
        # (per-patient/per-episode frames, quantile_levels) are skipped.
        for key, value in results.items():
            if key in _NON_SCALAR_RESULT_KEYS:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                trial.set_user_attr(key, float(value))

        primary_key = self._result_key(self.primary_metric)
        if primary_key not in results or results[primary_key] is None:
            raise optuna.TrialPruned(
                f"Model produced no '{primary_key}' (needs probabilistic forecasts "
                f"for {self.primary_metric})."
            )
        return float(results[primary_key])


def build_objective(
    config: Dict[str, Any],
    data: NocturnalData,
    bounds: Any,
    gpu_label: str,
    metric_names: Sequence[str],
    is_multi: bool,
    *,
    model_type: str,
) -> NocturnalObjective:
    """Construct a :class:`NocturnalObjective` from engine-provided arguments."""
    data_cfg = config.get("data", {}) or {}
    objective = NocturnalObjective(
        data,
        bounds,
        config["output_root"],
        model_type=model_type,
        forecast_length=int(data_cfg.get("forecast_length", 96)),
        primary_metric=metric_names[0],
        gpu_label=gpu_label,
        compute_dilate=bool(config.get("compute_dilate", False)),
        keep_models=bool(config.get("keep_models", False)),
        flop_probe_episodes=int(config.get("flop_probe_episodes", 8)),
        input_set=str(config.get("input_set", DEFAULT_INPUT_SET)),
    )
    warn_on_sparse_covariates(data.validation, objective.covariate_cols)
    return objective
