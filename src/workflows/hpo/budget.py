# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Search-budget accounting for Optuna studies.

Model comparisons are only fair when each family's search budget is known.
The engine records, on every study:

- ``budget_plan``: the study-wide plan (global trial cap, per-worker timeout).
  Workers must agree on it, so the cap means the same thing for every worker
  (see :func:`agree_study_attr`).
- ``budget_worker:<host>:<pid>:<start>``: one record per worker run with the
  trials it ran, its elapsed time, the hardware it saw and the git commit.

:func:`summarize_budget` combines those with the trials themselves (counts by
state, summed trial time, wall-clock span) into one auditable record.
"""

from __future__ import annotations

import os
import socket
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import optuna

BUDGET_PLAN_ATTR = "budget_plan"
WORKER_ATTR_PREFIX = "budget_worker:"

# Trials that consumed compute and count towards a cap. RUNNING trials are not
# counted: a worker that crashed mid-trial leaves one behind.
COUNTED_STATES = (
    optuna.trial.TrialState.COMPLETE,
    optuna.trial.TrialState.PRUNED,
    optuna.trial.TrialState.FAIL,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _positive_or_none(config: Dict[str, Any], key: str, cast: Any) -> Any:
    value = config.get(key)
    if value is None:
        return None
    value = cast(value)
    if value <= 0:
        raise ValueError(
            f"{key} must be positive, got {value}; leave it unset for no limit."
        )
    return value


def budget_plan(config: Dict[str, Any]) -> Dict[str, Any]:
    """Study-wide budget plan from a run config.

    ``max_trials`` caps finished (complete, pruned or failed) trials across all
    workers; ``timeout`` is each worker's wall-clock limit in seconds. Either
    may be unset (``None``); a zero or negative value is an error rather than
    "no limit", so a typo cannot silently lift the cap.
    """
    return {
        "max_trials": _positive_or_none(config, "max_trials", int),
        "worker_timeout_s": _positive_or_none(config, "timeout", float),
    }


CLAIM_INFIX = ":claim:"


def _differences(recorded: Any, mine: Any, path: str = "") -> List[str]:
    """Where two JSON values differ, e.g. ``["max_trials: 5, this worker: 8"]``."""
    if isinstance(recorded, dict) and isinstance(mine, dict):
        return [
            line
            for key in sorted({*recorded, *mine})
            for line in _differences(
                recorded.get(key), mine.get(key), f"{path}.{key}" if path else key
            )
        ]
    if recorded == mine:
        return []
    return [f"{path or 'value'}: {recorded!r}, this worker: {mine!r}"]


def agree_study_attr(study: optuna.Study, attr: str, value: Any, *, hint: str) -> None:
    """Record *value* as the study's ``attr``, or refuse a worker that disagrees.

    Optuna storages have no compare-and-set, so a plain "read, then write if
    missing" lets two workers that start together both see nothing and both
    write. Instead, while ``attr`` is unset each worker first writes its value
    under its own claim key (``<attr>:claim:<uuid>``), then re-reads every
    claim and continues only if all of them equal its value; only then does it
    write ``attr``. Each worker writes its claim before reading, so of any two
    racing workers at least the later reader sees the other's claim: two
    workers with different values can never both continue, and ``attr`` is
    only ever written with one value. Conflicting claims fail closed: a worker
    that arrives before ``attr`` is written is refused too, and if the racing
    workers refuse each other no worker can proceed (use a new study name).
    Once ``attr`` is set, workers only compare against it.

    Raises:
        ValueError: If the recorded value, or another worker's claim, differs
            from *value*. *hint* is appended to the message.
    """
    existing = study.user_attrs.get(attr)
    if existing is None:
        prefix = f"{attr}{CLAIM_INFIX}"
        study.set_user_attr(f"{prefix}{uuid.uuid4().hex}", value)
        conflicts = [
            claim
            for key, claim in study.user_attrs.items()
            if key.startswith(prefix) and claim != value
        ]
        if conflicts:
            raise ValueError(
                f"Workers of study '{study.study_name}' started with different "
                f"{attr} ({'; '.join(_differences(conflicts[0], value))}). {hint}"
            )
        study.set_user_attr(attr, value)
        return
    if existing != value:
        raise ValueError(
            f"Study '{study.study_name}' was recorded with a different {attr} "
            f"({'; '.join(_differences(existing, value))}). {hint}"
        )


def record_plan(study: optuna.Study, plan: Dict[str, Any]) -> None:
    """Store the plan on the study, or check it matches the stored one."""
    agree_study_attr(
        study,
        BUDGET_PLAN_ATTR,
        plan,
        hint="Use the same max_trials and timeout for every worker, or a new "
        "study name.",
    )


def counted_trials(study: optuna.Study) -> int:
    """Finished trials that count towards ``max_trials``."""
    return len(study.get_trials(deepcopy=False, states=COUNTED_STATES))


def _hardware() -> Dict[str, Any]:
    from src.workflows.runtime.hardware import get_gpu_info

    info = get_gpu_info()
    info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return info


def _git_commit() -> Optional[str]:
    try:
        from src.utils import get_git_commit_hash

        return get_git_commit_hash()
    except Exception:  # noqa: BLE001 - provenance must never fail a sweep
        return None


class WorkerRecord:
    """Collects one worker's trials; written to the study when it finishes."""

    def __init__(
        self,
        study: optuna.Study,
        *,
        n_trials_requested: Optional[int],
        gpu_label: str,
    ) -> None:
        self.study = study
        self.started_at = _utc_now()
        self.key = (
            f"{WORKER_ATTR_PREFIX}{socket.gethostname()}:{os.getpid()}:"
            f"{self.started_at}"
        )
        self.n_trials_requested = n_trials_requested
        self.gpu_label = gpu_label
        self.trial_numbers: List[int] = []
        self._start = datetime.now(timezone.utc)

    def callback(self, _study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        self.trial_numbers.append(int(trial.number))

    def write(self) -> Dict[str, Any]:
        ended = datetime.now(timezone.utc)
        record = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "gpu_label": self.gpu_label,
            "hardware": _hardware(),
            "git_commit": _git_commit(),
            "started_at": self.started_at,
            "ended_at": ended.isoformat(),
            "elapsed_seconds": (ended - self._start).total_seconds(),
            "n_trials_requested": self.n_trials_requested,
            "trial_numbers": self.trial_numbers,
        }
        self.study.set_user_attr(self.key, record)
        return record


def _trial_seconds(trial: optuna.trial.FrozenTrial) -> Optional[float]:
    if trial.datetime_start is None or trial.datetime_complete is None:
        return None
    return (trial.datetime_complete - trial.datetime_start).total_seconds()


def _dimension_size(distribution: Any) -> Optional[int]:
    """Number of values a distribution can take, or ``None`` if continuous."""
    from optuna.distributions import (
        CategoricalDistribution,
        FloatDistribution,
        IntDistribution,
    )

    if isinstance(distribution, CategoricalDistribution):
        return len(distribution.choices)
    if isinstance(distribution, IntDistribution) and not distribution.log:
        return (distribution.high - distribution.low) // distribution.step + 1
    if isinstance(distribution, FloatDistribution) and distribution.step is not None:
        return int(
            round((distribution.high - distribution.low) / distribution.step) + 1
        )
    return None


def search_space_size(study: optuna.Study) -> Dict[str, Any]:
    """Size of the search space the trials sampled from.

    Built from the union of the trials' distributions, so values a search
    space fixes (not sampled) are not dimensions. ``n_configurations`` is the
    product of the finite dimensions, or ``None`` when any is continuous (or
    log-scaled integers).
    """
    distributions: Dict[str, Any] = {}
    for trial in study.get_trials(deepcopy=False):
        distributions.update(trial.distributions)
    sizes = {name: _dimension_size(d) for name, d in sorted(distributions.items())}
    finite = [size for size in sizes.values() if size is not None]
    n_continuous = len(sizes) - len(finite)
    n_configurations: Optional[int] = None
    if sizes and not n_continuous:
        n_configurations = 1
        for size in finite:
            n_configurations *= size
    return {
        "n_dimensions": len(sizes),
        "n_continuous": n_continuous,
        "n_configurations": n_configurations,
        "dimensions": {
            name: size if size is not None else "continuous"
            for name, size in sizes.items()
        },
    }


def summarize_budget(study: optuna.Study) -> Dict[str, Any]:
    """One auditable record of a study's search budget.

    ``trial_seconds_total`` sums the duration of every finished trial (compute
    used, counting parallel workers separately); ``span_seconds`` is the
    wall-clock time from the first trial start to the last trial end.
    """
    trials = study.get_trials(deepcopy=False)
    by_state: Dict[str, int] = {}
    for trial in trials:
        by_state[trial.state.name.lower()] = (
            by_state.get(trial.state.name.lower(), 0) + 1
        )
    durations = [
        seconds
        for trial in trials
        if trial.state in COUNTED_STATES
        for seconds in [_trial_seconds(trial)]
        if seconds is not None
    ]
    starts = [t.datetime_start for t in trials if t.datetime_start is not None]
    ends = [t.datetime_complete for t in trials if t.datetime_complete is not None]
    workers = [
        value
        for key, value in sorted(study.user_attrs.items())
        if key.startswith(WORKER_ATTR_PREFIX)
    ]
    plan = study.user_attrs.get(BUDGET_PLAN_ATTR, {})
    n_counted = counted_trials(study)
    max_trials = plan.get("max_trials")
    gpu_names = sorted(
        {
            name
            for worker in workers
            for name in (worker.get("hardware") or {}).get("gpu_names", [])
        }
    )
    return {
        "study_name": study.study_name,
        "plan": plan,
        "n_trials_counted": n_counted,
        "n_trials_by_state": by_state,
        "max_trials_exceeded_by": (
            max(0, n_counted - int(max_trials)) if max_trials else None
        ),
        "trial_seconds_total": float(sum(durations)),
        "span_seconds": (
            (max(ends) - min(starts)).total_seconds() if starts and ends else None
        ),
        "n_worker_runs": len(workers),
        "worker_seconds_total": float(
            sum(float(w.get("elapsed_seconds") or 0.0) for w in workers)
        ),
        "gpu_names": gpu_names,
        "git_commits": sorted(
            {str(w["git_commit"]) for w in workers if w.get("git_commit")}
        ),
        "search_space": search_space_size(study),
    }
