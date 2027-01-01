# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Refuse run directories written by an older version of the evaluation.

Before 1.0 nothing reads an old run. A reader calls :func:`refuse_old_run` on
each run directory before it loads anything, so an old run stops the work with
a message that names the run. It is never skipped: a skipped run leaves a
comparison short of data with only a log line to say so.

These mark an old run:

- the directory holds the single-file ``nocturnal_results.json`` and no
  ``results_summary.json``;
- its ``results_summary.json`` names a model and a dataset but lacks a field
  the current evaluation always records (``input_set``, and for some readers
  ``anchor``, ``cov_bucket``, ``total_episodes`` or ``configured_covariates``);
- the directory holds ``experiment_configs.json`` and no
  ``experiment_config.json`` (:func:`refuse_old_config`, for readers of the
  run's config);
- its ``episodes.parquet`` has columns but lacks one the current evaluation
  always writes and the reader needs (:func:`refuse_old_episodes`);
- its ``forecasts.npz`` lacks ``episode_ids`` (:func:`refuse_old_forecasts`).

A summary with no model or no dataset is damaged, not old. It is left to the
caller, which reports it in its own way. So is an ``episodes.parquet`` with no
columns at all: the evaluation writes one when it scored no episode.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

SUMMARY_FILENAME = "results_summary.json"
EPISODES_FILENAME = "episodes.parquet"
FORECASTS_FILENAME = "forecasts.npz"
SINGLE_FILE_RESULTS_FILENAME = "nocturnal_results.json"
CONFIG_FILENAME = "experiment_config.json"
PLURAL_CONFIG_FILENAME = "experiment_configs.json"


class OldRunError(ValueError):
    """A run directory is in a format that is no longer read."""


def missing_field_error(run_dir: str | Path, field: str) -> OldRunError:
    """Error for a run whose ``results_summary.json`` lacks *field*."""
    return OldRunError(
        f"{run_dir}: {SUMMARY_FILENAME} has no {field!r}. The run was written "
        "by an older version of the nocturnal evaluation and is not read. "
        "Re-run the evaluation, or move the run out of the results directory."
    )


def single_file_run_error(run_dir: str | Path) -> OldRunError:
    """Error for a run that holds only ``nocturnal_results.json``."""
    return OldRunError(
        f"{run_dir} holds {SINGLE_FILE_RESULTS_FILENAME}, the "
        "single-file results format, which is no longer read "
        f"(expected {SUMMARY_FILENAME}). Re-run the evaluation, or "
        "move the run out of the results directory."
    )


def refuse_old_run(
    run_dir: str | Path, *, fields: tuple[str, ...] = ("input_set",)
) -> None:
    """Raise :class:`OldRunError` if *run_dir* is a run in an old format.

    Args:
        run_dir: The run directory.
        fields: Summary fields the caller needs that the current evaluation
            always records.

    Raises:
        OldRunError: See the module docstring for what marks an old run.
    """
    run_dir = Path(run_dir)
    summary_path = run_dir / SUMMARY_FILENAME
    if not summary_path.is_file():
        if (run_dir / SINGLE_FILE_RESULTS_FILENAME).is_file():
            raise single_file_run_error(run_dir)
        return
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if (
        not isinstance(summary, dict)
        or summary.get("model") is None
        or summary.get("dataset") is None
    ):
        return
    for field in fields:
        if summary.get(field) is None:
            raise missing_field_error(run_dir, field)


def refuse_old_config(run_dir: str | Path) -> None:
    """Raise :class:`OldRunError` if *run_dir* holds only the old config file.

    The evaluation writes ``experiment_config.json``. A directory that holds
    ``experiment_configs.json`` in its place was written by an older version.
    """
    run_dir = Path(run_dir)
    if (run_dir / CONFIG_FILENAME).is_file():
        return
    if (run_dir / PLURAL_CONFIG_FILENAME).is_file():
        raise OldRunError(
            f"{run_dir} holds {PLURAL_CONFIG_FILENAME} and no {CONFIG_FILENAME}. "
            "The run was written by an older version of the nocturnal "
            "evaluation and is not read. Re-run the evaluation, or move the "
            "run out of the results directory."
        )


def refuse_old_episodes(
    run_dir: str | Path, columns: Iterable[Any], *, required: Iterable[str]
) -> None:
    """Raise :class:`OldRunError` if a run's episodes table is in an old format.

    Args:
        run_dir: The run directory.
        columns: The columns of the run's ``episodes.parquet``, as read.
        required: Columns the caller needs that the current evaluation always
            writes. A column that is present and empty is not missing.

    Raises:
        OldRunError: When the table has columns but lacks one of *required*.
            A table with no columns is not old: the evaluation writes one when
            it scored no episode.
    """
    present = {str(column) for column in columns}
    if not present:
        return
    for column in required:
        if column not in present:
            raise OldRunError(
                f"{run_dir}: {EPISODES_FILENAME} has no {column!r} column. The "
                "run was written by an older version of the nocturnal "
                "evaluation and is not read. Re-run the evaluation, or move "
                "the run out of the results directory."
            )


def refuse_old_forecasts(
    run_dir: str | Path,
    arrays: Iterable[str],
    *,
    required: Iterable[str] = ("episode_ids",),
) -> None:
    """Raise :class:`OldRunError` if a run's forecast archive is in an old format.

    Args:
        run_dir: The run directory, or the path of its ``forecasts.npz``.
        arrays: The names of the arrays in the run's ``forecasts.npz``.
        required: Arrays the caller needs that the current evaluation always
            writes.

    Raises:
        OldRunError: When the archive lacks one of *required*.
    """
    present = set(arrays)
    for name in required:
        if name not in present:
            raise OldRunError(
                f"{run_dir}: {FORECASTS_FILENAME} has no {name!r} array. The "
                "run was written by an older version of the nocturnal "
                "evaluation and is not read. Re-run the evaluation, or move "
                "the run out of the results directory."
            )
