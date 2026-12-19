# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Boilerplate helpers shared by every nocturnal family's ``study.py``.

Each family supplies only its ``MODEL_TYPE``, a search-space bounds dataclass,
and any family-specific config overrides; :func:`make_study` wires those into a
:class:`~src.workflows.hpo.engine.StudySpec` with the shared data builder,
objective, and dashboard metadata.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Dict, Optional, Sequence, Type

import optuna

from experiments.nocturnal.hpo._shared.covariates import (
    DEFAULT_INPUT_SET,
    covariates_for_input_set,
)
from experiments.nocturnal.hpo._shared.data import (
    DEFAULT_DATASETS,
    DEFAULT_HOLDOUT_CONFIG_DIR,
    ValidationSplitConfig,
)
from experiments.nocturnal.hpo._shared.data import build_data as _build_data
from experiments.nocturnal.hpo._shared.objective import (
    build_objective as _build_objective,
)
from src.experiments.registry import get_experiment_paths
from src.workflows.hpo.budget import agree_study_attr
from src.workflows.hpo.engine import StudySpec, _parse_objectives

EXPERIMENT = "nocturnal"

# Study user attr marking how trials are scored. Studies from before the
# validation split scored trials on the final holdout and must not be extended.
SELECTION_SPLIT_ATTR = "selection_split"
SELECTION_SPLIT = "validation"
# Study user attr holding the selection config (model family, input set and
# selection data) that every worker of the study must share.
SELECTION_CONFIG_ATTR = "selection_config"


def _experiment_storage() -> str:
    """Shared nocturnal journal DB under the experiment's own results/ dir.

    Per RFC-001, run artifacts live inside ``experiments/<name>/`` (redirectable
    to scratch via ``GLUCOFOUNDRY_ARTIFACTS_ROOT``), not the shared repo-root
    ``results/`` — so experiments stay self-contained and never collide.
    """
    results = get_experiment_paths(EXPERIMENT).results
    return str(results / "optuna" / "nocturnal_hpo.journal")


_BASE_CONFIG: Dict[str, Any] = {
    "storage_backend": "journal",
    "primary_metric": "wql",
    "direction": "minimize",
    "timeout": None,
    "keep_models": False,
    "compute_dilate": False,
    "early_stopping_patience": None,
    # Fixed covariate input set for the whole study (glucose / iob / iob_cob).
    # Not tuned: run one study per input set, with the set in the study name.
    "input_set": DEFAULT_INPUT_SET,
    "data": {
        "datasets": ["aleppo_2017", "brown_2019", "lynch_2022"],
        "holdout_config_dir": "configs/data/holdout_10pct",
        "forecast_length": 96,
        "patient_limit": None,
        # Validation split carved from training rows; see
        # experiments.nocturnal.hpo._shared.data.ValidationSplitConfig.
        "validation": {},
    },
    "search_space": {},
    "smoke": {
        "data": {"datasets": ["aleppo_2017"], "patient_limit": 2},
        "search_space": {},
    },
}


def default_output_root(study_name: str) -> str:
    """Per-study trial model directory under the experiment's trained_models/.

    Keyed on the study name the worker actually runs (after ``--study-name``),
    so concurrent studies of one family (e.g. ``tft_glucose`` and ``tft_iob``)
    never share ``trial_NNNNN`` directories.
    """
    trained_models = get_experiment_paths(EXPERIMENT).trained_models
    return str(trained_models / f"nocturnal_{study_name}_models")


def base_default_config(
    study_name: str,
    *,
    output_root: Optional[str] = None,
    search_space: Optional[Dict[str, Any]] = None,
    smoke_search_space: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a family DEFAULT_CONFIG from the shared base + family specifics.

    Storage and per-trial model output both resolve under the nocturnal
    experiment's own artifact dirs (``experiments/nocturnal/{results,trained_models}/``).
    Pass *output_root* only to pin one directory regardless of study name.
    """
    config = copy.deepcopy(_BASE_CONFIG)
    config["study_name"] = study_name
    config["storage"] = _experiment_storage()
    # None: derived from the final study name when the objective is built (see
    # default_output_root), so a --study-name override gets its own directory.
    config["output_root"] = output_root
    if search_space:
        config["search_space"] = search_space
    if smoke_search_space is not None:
        config["smoke"]["search_space"] = smoke_search_space
    if overrides:
        config.update(overrides)
    return config


def selection_config(
    config: Dict[str, Any], model_type: Optional[str] = None
) -> Dict[str, Any]:
    """What decides how this worker's trials are scored.

    Every trial of a study must share it, or best-trial comparisons mix
    validation populations. ``data.validation`` is resolved to its full
    settings, so ``{}`` and the explicit defaults compare equal.
    """
    data = config.get("data", {}) or {}
    split = ValidationSplitConfig.from_config(data.get("validation"))
    metric_names, directions = _parse_objectives(config)
    return {
        "model_type": model_type,
        "input_set": config.get("input_set", DEFAULT_INPUT_SET),
        "objectives": [
            {"metric": m, "direction": d} for m, d in zip(metric_names, directions)
        ],
        "data": {
            "datasets": list(data.get("datasets", DEFAULT_DATASETS)),
            "holdout_config_dir": data.get(
                "holdout_config_dir", DEFAULT_HOLDOUT_CONFIG_DIR
            ),
            "forecast_length": int(data.get("forecast_length", 96)),
            "patient_limit": data.get("patient_limit"),
            "validation": dataclasses.asdict(split),
        },
    }


_SELECTION_HINTS = {
    "model_type": "Use one study per model family.",
    "input_set": "Use one study per input set.",
    "objectives": "Use the same primary_metric/objectives and direction for "
    "every worker, or a new study name.",
    "data": "Use the same datasets and data.validation settings for every "
    "worker, or a new study name.",
}


def check_study_compatible(
    study: optuna.Study, config: Dict[str, Any], model_type: Optional[str] = None
) -> None:
    """Refuse to extend a study scored differently from this worker.

    Compares this worker's :func:`selection_config` with the one recorded on the
    study (falling back to the ``input_set`` / ``model_type`` attrs of studies
    that predate it). ``model_type=None`` skips the family check.

    Raises:
        ValueError: If the study already has trials scored on the final holdout
            (from before the validation split), or was run with another model
            family, ``input_set``, objective metrics or directions, or
            selection data (datasets, holdout config,
            forecast length, patient limit or ``data.validation``).
    """
    attrs = study.user_attrs
    if study.trials and attrs.get(SELECTION_SPLIT_ATTR) != SELECTION_SPLIT:
        raise ValueError(
            f"Study '{study.study_name}' has trials scored on the final holdout "
            "(it predates the validation split). Start a new study name."
        )
    expected = selection_config(config, model_type)
    recorded = attrs.get(SELECTION_CONFIG_ATTR) or {
        "model_type": attrs.get("model_type") or None,
        "input_set": attrs.get("input_set"),
    }
    for key, hint in _SELECTION_HINTS.items():
        have, want = recorded.get(key), expected[key]
        if have is not None and want is not None and have != want:
            raise ValueError(
                f"Study '{study.study_name}' uses {key}={have!r}, but this "
                f"worker has {key}={want!r}. {hint}"
            )


def _dashboard_fn(model_name: str, bounds_cls: Type[Any], model_type: str = ""):
    def _apply(study: optuna.Study, config: Dict[str, Any]) -> None:
        # Before anything is recorded: an input set the family cannot use would
        # otherwise bind the study name to settings that can never run.
        if model_type:
            covariates_for_input_set(
                config.get("input_set", DEFAULT_INPUT_SET), model_type
            )
        check_study_compatible(study, config, model_type or None)
        # Race-safe record of the selection config: two workers starting a new
        # study together with different settings cannot both proceed.
        agree_study_attr(
            study,
            SELECTION_CONFIG_ATTR,
            selection_config(config, model_type or None),
            hint="Every worker of a study must use the same model family, "
            "input_set, objectives, datasets and data.validation settings.",
        )
        metric_names, directions = _parse_objectives(config)
        bounds = bounds_cls(**config.get("search_space", {}))
        data = config.get("data", {})
        objective_desc = ", ".join(f"{d} {m}" for m, d in zip(metric_names, directions))
        study.set_user_attr("model", model_name)
        if model_type:
            study.set_user_attr("model_type", model_type)
        study.set_user_attr(SELECTION_SPLIT_ATTR, SELECTION_SPLIT)
        study.set_user_attr("input_set", config.get("input_set", DEFAULT_INPUT_SET))
        study.set_user_attr(
            "objective",
            f"{objective_desc} on midnight-anchored episodes of a validation "
            "split carved from training data (the final holdout is not used)",
        )
        study.set_user_attr("datasets", ", ".join(data.get("datasets", [])))
        study.set_user_attr(
            "forecast",
            f"{data.get('forecast_length', 96)}-step overnight forecast (+6h)",
        )
        study.set_user_attr("search_space", repr(vars(bounds)))
        study.set_user_attr(
            "logged_metrics", "rmse/wql/brier/mace stored as trial user attrs"
        )

    return _apply


def make_study(
    model_type: str,
    default_config: Dict[str, Any],
    bounds_cls: Type[Any],
    model_name: str,
) -> StudySpec:
    """Wire a family's config + search space into a shared-objective StudySpec."""

    def build_bounds(config: Dict[str, Any]) -> Any:
        return bounds_cls(**config.get("search_space", {}))

    def build_objective(
        config: Dict[str, Any],
        data: Any,
        bounds: Any,
        gpu_label: str,
        metric_names: Sequence[str],
        is_multi: bool,
    ) -> Any:
        if not config.get("output_root"):
            config = {
                **config,
                "output_root": default_output_root(config["study_name"]),
            }
        return _build_objective(
            config,
            data,
            bounds,
            gpu_label,
            metric_names,
            is_multi,
            model_type=model_type,
        )

    return StudySpec(
        default_config=default_config,
        build_bounds=build_bounds,
        build_objective=build_objective,
        build_data=_build_data,
        apply_dashboard_metadata=_dashboard_fn(model_name, bounds_cls, model_type),
    )
