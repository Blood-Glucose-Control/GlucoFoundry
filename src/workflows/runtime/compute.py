# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The ``compute`` block of run manifests (schema 2.1, #175).

Records what a run cost and on what hardware, so benchmark results can be
compared against compute:

- ``n_parameters`` / ``n_trainable_parameters`` with ``parameter_count_method``
  and, when the count is unavailable, ``parameter_count_reason``;
- ``timings``: named wall-clock phases in seconds (e.g. ``load_seconds``,
  ``fit_seconds``, ``evaluate_seconds``); a phase that didn't run is absent;
- ``hardware``: GPU availability, count and names, and
  ``CUDA_VISIBLE_DEVICES``;
- ``compute_proxy``: ``{kind, value, method}`` (e.g. forward FLOPs per
  episode), or ``None``;
- ``hpo_budget_ref``: ``{study_name, storage}`` when the evaluated config came
  from a sweep, or ``None``.

Pretrained foundation models' pretraining compute is not ours and is not
included; these fields cover this run only.
"""

from __future__ import annotations

import math
import os
from typing import Any, Mapping, Optional

COMPUTE_FIELDS: tuple[str, ...] = (
    "n_parameters",
    "n_trainable_parameters",
    "parameter_count_method",
    "parameter_count_reason",
    "timings",
    "hardware",
    "compute_proxy",
    "hpo_budget_ref",
)


def collect_hardware() -> dict[str, Any]:
    """GPU availability, count and names, plus ``CUDA_VISIBLE_DEVICES``."""
    from .hardware import get_gpu_info

    info = dict(get_gpu_info())
    info.setdefault("gpu_names", [])
    info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return info


def _clean_timings(timings: Optional[Mapping[str, Any]]) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    for name, value in (timings or {}).items():
        if value is None or isinstance(value, bool):
            continue
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"timing {name!r} must be a finite, non-negative number")
        cleaned[str(name)] = seconds
    return cleaned


def _parameter_fields(parameters: Any) -> dict[str, Any]:
    if parameters is None:
        return {
            "n_parameters": None,
            "n_trainable_parameters": None,
            "parameter_count_method": None,
            "parameter_count_reason": "not recorded",
        }
    data = parameters.as_dict() if hasattr(parameters, "as_dict") else parameters
    return {
        "n_parameters": data.get("total"),
        "n_trainable_parameters": data.get("trainable"),
        "parameter_count_method": data.get("method"),
        "parameter_count_reason": data.get("reason"),
    }


def build_compute_block(
    *,
    parameters: Any = None,
    timings: Optional[Mapping[str, Any]] = None,
    compute_proxy: Optional[Mapping[str, Any]] = None,
    hpo_budget_ref: Optional[Mapping[str, Any]] = None,
    hardware: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a manifest ``compute`` block.

    Args:
        parameters: A :class:`src.models.parameters.ParameterCount` or its
            ``as_dict()``; ``None`` records the count as not recorded.
        timings: Phase name to seconds; ``None`` values are dropped.
        compute_proxy: ``{"kind", "value", "method"}``.
        hpo_budget_ref: ``{"study_name", "storage"}``.
        hardware: Override the detected hardware (tests, remote runs).

    Raises:
        ValueError: On a negative or non-finite timing, or a malformed proxy.
    """
    if compute_proxy is not None:
        missing = {"kind", "value", "method"} - set(compute_proxy)
        if missing:
            raise ValueError(f"compute_proxy lacks {sorted(missing)}")
    return {
        **_parameter_fields(parameters),
        "timings": _clean_timings(timings),
        "hardware": dict(hardware) if hardware is not None else collect_hardware(),
        "compute_proxy": dict(compute_proxy) if compute_proxy is not None else None,
        "hpo_budget_ref": dict(hpo_budget_ref) if hpo_budget_ref is not None else None,
    }


#: Columns :func:`compute_summary` adds to a run summary, in order.
COMPUTE_SUMMARY_FIELDS: tuple[str, ...] = (
    "n_parameters",
    "n_trainable_parameters",
    "fit_seconds",
    "evaluate_seconds",
    "gpu_name",
    "compute_proxy_kind",
    "compute_proxy_value",
)


def compute_summary(compute: Any) -> dict[str, Any]:
    """Flat columns for run summaries; tolerant of manifests without the block."""
    block = compute if isinstance(compute, Mapping) else {}
    timings = block.get("timings") if isinstance(block.get("timings"), Mapping) else {}
    hardware = (
        block.get("hardware") if isinstance(block.get("hardware"), Mapping) else {}
    )
    proxy = (
        block.get("compute_proxy")
        if isinstance(block.get("compute_proxy"), Mapping)
        else {}
    )
    names = hardware.get("gpu_names") or []
    return {
        "n_parameters": block.get("n_parameters"),
        "n_trainable_parameters": block.get("n_trainable_parameters"),
        "fit_seconds": timings.get("fit_seconds"),
        "evaluate_seconds": timings.get("evaluate_seconds"),
        "gpu_name": names[0] if names else None,
        "compute_proxy_kind": proxy.get("kind"),
        "compute_proxy_value": proxy.get("value"),
    }
