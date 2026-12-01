# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Result summarizer for the ``example`` experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.experiments.base.experiment import ExperimentSummarizer
from src.experiments.registry import get_experiment_paths

#: Run-artifact subdirectory this experiment writes under
#: (``<results>/<experiment_type>/...``).
_EXPERIMENT_TYPE = "example_forecasting"


class ExampleSummarizer(ExperimentSummarizer):
    """Summarize runs under this experiment's ``results/example_forecasting/``."""

    def __init__(self, experiments_root: str | Path | None = None) -> None:
        if experiments_root is None:
            experiments_root = get_experiment_paths("example").results
        super().__init__(experiments_root, _EXPERIMENT_TYPE)

    def _parse_run_dir(
        self,
        ctx_fh: str,
        model: str,
        run_dir: Path,
    ) -> dict[str, Any] | None:
        """Read ``metrics.json`` from a run directory into a flat summary row."""
        metrics_file = run_dir / "metrics.json"
        if not metrics_file.is_file():
            return None
        try:
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        return {
            "ctx_fh": ctx_fh,
            "model": model,
            "dataset": data.get("dataset", "unknown"),
            "run": run_dir.name,
            "rmse": data.get("rmse"),
            "mae": data.get("mae"),
            "num_units": data.get("num_units"),
        }
