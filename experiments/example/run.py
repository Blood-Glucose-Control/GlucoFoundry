# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""End-to-end driver for the ``example`` reproducibility smoke.

Generates synthetic CGM data, **trains** a simple linear model, scores it next
to a carry-forward baseline, and writes per-model run artifacts under this
experiment's ``results/`` tree. This proves a fresh clone can run an experiment
end-to-end (data -> train -> evaluate -> artifacts) on the base dependencies.

Run it with::

    python -m experiments.example.run        # or: make smoke

Artifacts honor ``GLUCOFOUNDRY_ARTIFACTS_ROOT`` (see
``src/experiments/registry.py``), so CI can redirect them to a scratch path.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.example.baselines import CARRY_FORWARD_NAME, carry_forward
from experiments.example.data import TARGET_COL, make_synthetic_cgm
from experiments.example.episodes import build_episodes
from experiments.example.eval import evaluate
from experiments.example.models import LINEAR_NAME, LinearForecaster
from experiments.example.summarize import _EXPERIMENT_TYPE, ExampleSummarizer
from src.experiments.registry import get_experiment_paths

_DATASET_NAME = "synthetic"

Predictor = Callable[[np.ndarray, int], np.ndarray]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="experiments.example.run",
        description="Run the self-contained example reproducibility smoke.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-patients", type=int, default=3)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--forecast-length", type=int, default=12)
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.7,
        help="Fraction of each subject's series used for training (temporal split).",
    )
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    return parser


def _temporal_split(
    data: pd.DataFrame, train_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each subject's series temporally into train/test portions."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, patient_df in data.groupby("patient_id", sort=True):
        cut = int(len(patient_df) * train_frac)
        train_parts.append(patient_df.iloc[:cut])
        test_parts.append(patient_df.iloc[cut:])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def _training_units(
    train_data: pd.DataFrame, *, context_length: int, forecast_length: int
) -> list[dict[str, object]]:
    """Dense (partly overlapping) training windows across all subjects."""
    units: list[dict[str, object]] = []
    for _, patient_df in train_data.groupby("patient_id", sort=True):
        patient_units, _ = build_episodes(
            patient_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=TARGET_COL,
            stride=forecast_length,
        )
        units.extend(patient_units)
    return units


def _write_run(
    results_root: Path,
    *,
    model: Predictor,
    model_name: str,
    test_data: pd.DataFrame,
    metrics: dict[str, object],
    context_length: int,
    forecast_length: int,
    seed: int,
) -> Path:
    ctx_fh = f"{context_length}ctx_{forecast_length}fh"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    run_dir = (
        results_root
        / _EXPERIMENT_TYPE
        / ctx_fh
        / model_name
        / f"{timestamp}_{_DATASET_NAME}_smoke"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "dataset": _DATASET_NAME,
        "model": model_name,
        "context_length": context_length,
        "forecast_length": forecast_length,
        "seed": seed,
        **metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    rows: list[dict[str, object]] = []
    for patient_id, patient_df in test_data.groupby("patient_id", sort=True):
        units, _ = build_episodes(
            patient_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=TARGET_COL,
        )
        for unit_index, unit in enumerate(units):
            prediction = np.asarray(
                model(unit["context"], forecast_length), dtype=float
            )
            for step in range(forecast_length):
                rows.append(
                    {
                        "patient_id": patient_id,
                        "unit": unit_index,
                        "step": step,
                        "prediction": float(prediction[step]),
                        "target": float(unit["target"][step]),
                    }
                )
    pd.DataFrame(rows).to_csv(run_dir / "predictions.csv", index=False)
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    data = make_synthetic_cgm(
        num_patients=args.num_patients, days=args.days, seed=args.seed
    )
    train_data, test_data = _temporal_split(data, args.train_frac)

    train_units = _training_units(
        train_data,
        context_length=args.context_length,
        forecast_length=args.forecast_length,
    )
    linear_model = LinearForecaster(
        context_length=args.context_length,
        forecast_length=args.forecast_length,
        alpha=args.ridge_alpha,
    ).fit(train_units)

    models: dict[str, Predictor] = {
        CARRY_FORWARD_NAME: carry_forward,
        LINEAR_NAME: linear_model,
    }

    paths = get_experiment_paths("example").ensure()
    scored: dict[str, dict[str, object]] = {}
    for model_name, model in models.items():
        metrics = evaluate(
            model,
            test_data,
            context_length=args.context_length,
            forecast_length=args.forecast_length,
            target_col=TARGET_COL,
        )
        scored[model_name] = metrics
        _write_run(
            paths.results,
            model=model,
            model_name=model_name,
            test_data=test_data,
            metrics=metrics,
            context_length=args.context_length,
            forecast_length=args.forecast_length,
            seed=args.seed,
        )

    summary = ExampleSummarizer().summarize(metric="rmse")

    print(f"[example] trained LinearForecaster on {len(train_units)} windows")
    for model_name, metrics in scored.items():
        print(
            f"[example]   {model_name:<13} "
            f"rmse={metrics['rmse']:.3f}  mae={metrics['mae']:.3f}  "
            f"units={metrics['num_units']}"
        )
    print(f"[example] summary rows: {len(summary)} -> {paths.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
