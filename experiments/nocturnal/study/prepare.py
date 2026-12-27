# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The checks of the ``prepare`` stage, each run as its own program.

    python -m experiments.nocturnal.study.prepare data <dataset> <holdout dir> <out>
    python -m experiments.nocturnal.study.prepare model <model>

``data`` loads a dataset, which builds its processed cache the first time, and
writes down what the study will read. ``model`` runs in the model's own
environment and imports what the later stages import there.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.config.schemas import MODEL_REGISTRY
from src.data.cache_manager import get_cache_manager
from src.data.versioning.dataset_registry import DatasetRegistry

#: The columns the study's results depend on. The rest can change freely.
_USED_COLUMNS = ("patient_id", "datetime", "bg_mM", "iob", "cob")


def current_snapshot(dataset: str) -> Optional[str]:
    """The id of the dataset's processed cache, or ``None`` without one."""
    snapshot = get_cache_manager().current_snapshot(dataset)
    return snapshot.snapshot_id if snapshot else None


def _digest(frames: Sequence[pd.DataFrame]) -> str:
    """The same for the same rows in the same order, whenever they were built."""
    digest = hashlib.sha256()
    for frame in frames:
        used = frame[[column for column in _USED_COLUMNS if column in frame]]
        digest.update(" ".join(used.columns).encode())
        digest.update(
            pd.util.hash_pandas_object(used, index=False).to_numpy().tobytes()
        )
    return digest.hexdigest()[:16]


def check_data(dataset: str, holdout_config_dir: str) -> dict[str, Any]:
    """Load both splits and describe them."""
    registry = DatasetRegistry(holdout_config_dir=holdout_config_dir)
    training, holdout = registry.load_dataset_with_split(dataset)
    report: dict[str, Any] = {
        "snapshot": current_snapshot(dataset),
        "content": _digest([training, holdout]),
    }
    for name, frame in (("training", training), ("holdout", holdout)):
        report[name] = {
            "patients": int(frame["patient_id"].nunique()),
            "rows": len(frame),
            "share_of_rows_with": {
                column: round(float(frame[column].notna().mean()), 4)
                for column in ("bg_mM", "iob", "cob")
                if column in frame
            },
        }
    return report


def check_model(model: str) -> None:
    """Import the model, its sweep and the commands that train and score it."""
    MODEL_REGISTRY[model].forecaster_class()
    for module in (
        f"experiments.nocturnal.hpo.{model}.study",
        "experiments.nocturnal.run_evaluation",
        "src.workflows.forecasting.pipeline",
    ):
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as exc:
            # A model without a sweep is fine: the config has its settings.
            if not (exc.name or "").startswith("experiments.nocturnal.hpo."):
                raise


def main(argv: Sequence[str]) -> int:
    what, *rest = argv
    if what == "data":
        dataset, holdout_config_dir, out = rest
        report = check_data(dataset, holdout_config_dir)
        Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif what == "model":
        check_model(*rest)
        print(f"{rest[0]}: ready")
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
