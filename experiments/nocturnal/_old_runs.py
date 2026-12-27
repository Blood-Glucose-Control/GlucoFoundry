# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Refuse run directories written by an older version of the evaluation.

Before 1.0 nothing reads an old run. A reader calls :func:`refuse_old_run` on
each run directory before it loads anything, so an old run stops the work with
a message that names the run. It is never skipped: a skipped run leaves a
comparison short of data with only a log line to say so.

Two things mark an old run:

- the directory holds the single-file ``nocturnal_results.json`` and no
  ``results_summary.json``;
- its ``results_summary.json`` names a model and a dataset but lacks a field
  the current evaluation always records (``input_set``, and for some readers
  ``anchor`` or ``cov_bucket``).

A summary with no model or no dataset is damaged, not old. It is left to the
caller, which reports it in its own way.
"""

from __future__ import annotations

import json
from pathlib import Path

SUMMARY_FILENAME = "results_summary.json"
SINGLE_FILE_RESULTS_FILENAME = "nocturnal_results.json"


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
        fields: Summary fields the caller needs that older runs lack.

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
