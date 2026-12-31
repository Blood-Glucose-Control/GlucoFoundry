# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Stop a dataset load when a patient could not be processed."""

from collections.abc import Sequence


def raise_for_failed_patients(
    dataset: str, failures: Sequence[tuple[str, BaseException]], total: int
) -> None:
    """Raise one error that names the patients whose processing failed.

    A loader calls this after it has tried every patient and before it returns
    any, so that a dataset with patients missing is never cached as complete.

    Args:
        dataset: The dataset's name, for the message.
        failures: The patient (or file) and the exception, for each failure.
        total: The number of patients that were tried.

    Raises:
        RuntimeError: If there is a failure. It lists the first five and is
            chained to the first one.
    """
    if not failures:
        return
    listed = "; ".join(f"{name}: {exc}" for name, exc in failures[:5])
    more = f" (and {len(failures) - 5} more)" if len(failures) > 5 else ""
    raise RuntimeError(
        f"Failed to clean {len(failures)} of {total} {dataset} patients: {listed}{more}"
    ) from failures[0][1]
