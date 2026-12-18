# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Count a forecaster's parameters for compute accounting (#175).

:func:`count_parameters` finds the network a forecaster actually runs:

- a model's own ``parameter_count()`` hook, when it defines one;
- a torch module on ``model.model`` (most foundation families), or the module
  inside a Darts model after fitting;
- the Chronos-2 zero-shot pipeline;
- an AutoGluon predictor: the GluonTS ``prediction_net`` (TFT, DeepAR,
  PatchTST, TiDE), or the Chronos-2 pipeline when fine-tuned there;
- a GluonTS predictor's ``prediction_net`` (TimeGrad).

It never guesses. When no network is reachable, or parameters aren't
comparable (tree ensembles, per-series statistical fits), ``total`` is
``None`` and ``reason`` says why. Baselines with no learned parameters
report ``0``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Optional

log = logging.getLogger(__name__)

# AutoGluon local models with nothing learned beyond the observed series.
_AG_PARAMETER_FREE = frozenset(
    {
        "NaiveModel",
        "SeasonalNaiveModel",
        "AverageModel",
        "SeasonalAverageModel",
        "ZeroModel",
    }
)
_AG_TABULAR = frozenset({"DirectTabularModel", "RecursiveTabularModel"})


@dataclass(frozen=True)
class ParameterCount:
    """Parameter count of one forecaster.

    Attributes:
        total: All parameters of the network run at inference, or ``None``.
        trainable: Parameters with ``requires_grad`` (e.g. LoRA adapters only),
            or ``None``.
        method: Where the count came from, e.g. ``"torch:model"``.
        reason: Why ``total`` is ``None`` (or a caveat); otherwise ``None``.
    """

    total: Optional[int]
    trainable: Optional[int]
    method: str
    reason: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def unavailable(reason: str, method: str = "none") -> ParameterCount:
    return ParameterCount(None, None, method, reason)


def no_parameters(method: str) -> ParameterCount:
    return ParameterCount(0, 0, method)


def _is_module(obj: Any) -> bool:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a core dependency
        return False
    return isinstance(obj, torch.nn.Module)


def count_modules(modules: Iterable[Any], method: str) -> ParameterCount:
    """Count parameters across torch modules, each tensor once."""
    seen: set[int] = set()
    total = trainable = 0
    for module in modules:
        for param in module.parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            total += param.numel()
            if param.requires_grad:
                trainable += param.numel()
    return ParameterCount(int(total), int(trainable), method)


def _autogluon_count(predictor: Any) -> ParameterCount:
    try:
        name = predictor.model_best
        trainer = predictor._learner.load_trainer()
        model = trainer.load_model(name)
    except Exception as exc:  # noqa: BLE001 - accounting must not fail a run
        return unavailable(f"could not load AutoGluon model: {exc}", "autogluon")
    inner = getattr(model, "most_recent_model", None) or model
    kind = type(inner).__name__
    method = f"autogluon:{name}"
    if kind in _AG_PARAMETER_FREE:
        return no_parameters(method)
    if kind in _AG_TABULAR:
        return unavailable(
            "tree ensemble; parameter counts are not comparable to networks",
            method,
        )
    gts = getattr(inner, "gts_predictor", None)
    net = getattr(gts, "prediction_net", None)
    if _is_module(net):
        return count_modules([net], f"{method}:prediction_net")
    if kind == "Chronos2Model":
        try:
            if getattr(inner, "_model_pipeline", None) is None:
                inner.load_model_pipeline()
            return count_modules(
                [inner._model_pipeline.model], f"{method}:pipeline.model"
            )
        except Exception as exc:  # noqa: BLE001
            return unavailable(f"could not load Chronos-2 pipeline: {exc}", method)
    if "Ensemble" in kind:
        return unavailable("ensemble of models", method)
    return unavailable(f"{kind}: no network reachable (local/per-series model)", method)


def count_parameters(model: Any) -> ParameterCount:
    """Count the parameters of *model*; see the module docstring for the search.

    Never raises: failures come back as ``total=None`` with a reason.
    """
    hook = getattr(model, "parameter_count", None)
    if callable(hook):
        try:
            result = hook()
        except Exception as exc:  # noqa: BLE001
            return unavailable(f"parameter_count() failed: {exc}", "hook")
        if isinstance(result, ParameterCount):
            return result

    inner = getattr(model, "model", None)
    if _is_module(inner):
        return count_modules([inner], "torch:model")
    darts_module = getattr(inner, "model", None)
    if _is_module(darts_module):
        return count_modules([darts_module], "darts:model.model")

    pipeline = getattr(model, "_zs_pipeline", None)
    if _is_module(getattr(pipeline, "model", None)):
        return count_modules([pipeline.model], "chronos2:zero_shot_pipeline.model")

    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        if hasattr(predictor, "model_best") and hasattr(predictor, "_learner"):
            return _autogluon_count(predictor)
        net = getattr(predictor, "prediction_net", None)
        if _is_module(net):
            return count_modules([net], "gluonts:prediction_net")

    if inner is not None:
        return unavailable(
            f"model.model is a {type(inner).__name__}, not a torch module"
        )
    return unavailable("no network reachable (model not loaded or not fitted)")
