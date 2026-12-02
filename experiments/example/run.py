# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""End-to-end driver for the ``example`` reproducibility smoke.

Generates synthetic CGM data, builds two forecasters from the base-dependency
``src/models/baselines`` family via the model registry (a zero-shot
``naive_last`` baseline and a **trained** ``linear`` Ridge), scores them, and
writes per-model run artifacts under this experiment's ``results/`` tree. This
proves a fresh clone can run an experiment end-to-end
(data -> build -> train -> evaluate -> artifacts) on the base dependencies —
no AutoGluon, GPU, or weight downloads.

Run it with::

    python -m experiments.example.run        # or: make smoke

Artifacts honor ``GLUCOFOUNDRY_ARTIFACTS_ROOT`` (see
``src/experiments/registry.py``), so CI can redirect them to a scratch path.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.example.data import TARGET_COL, make_synthetic_cgm
from experiments.example.episodes import build_episodes
from experiments.example.eval import evaluate
from experiments.example.plotting import plot_forecast_comparison
from experiments.example.splitting import temporal_split
from experiments.example.summarize import _EXPERIMENT_TYPE, ExampleSummarizer
from src.data.preprocessing.data_splitting import split_multipatient_dataframe
from src.experiments.registry import get_experiment_paths
from src.models.base.base_model import BaseTimeSeriesFoundationModel
from src.models.base.registry import ModelRegistry
from src.models.baselines import BaselinesConfig

_DATASET_NAME = "synthetic"

#: ``src/models/baselines`` variants exercised by the smoke: a zero-shot
#: baseline and the trained Ridge, keyed by the label recorded in artifacts.
_NAIVE_NAME = "naive_last"
_LINEAR_NAME = "linear"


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


def _build_model(
    model_name: str,
    *,
    context_length: int,
    forecast_length: int,
    ridge_alpha: float,
) -> BaseTimeSeriesFoundationModel:
    """Instantiate a ``baselines`` variant through the model registry."""
    config = BaselinesConfig(
        model_name=model_name,
        context_length=context_length,
        forecast_length=forecast_length,
        ridge_alpha=ridge_alpha,
        target_col=TARGET_COL,
        use_cpu=True,
    )
    return ModelRegistry.get("baselines")(config)


def _write_run(
    results_root: Path,
    *,
    model: BaseTimeSeriesFoundationModel,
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
    for patient_id, patient_df in split_multipatient_dataframe(test_data).items():
        units, _ = build_episodes(
            patient_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=TARGET_COL,
        )
        for unit_index, unit in enumerate(units):
            context_df = pd.DataFrame({TARGET_COL: unit["context"]})
            prediction = np.asarray(model.predict(context_df), dtype=float)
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
    train_data, test_data = temporal_split(data, args.train_frac)

    paths = get_experiment_paths("example").ensure()

    naive_model = _build_model(
        _NAIVE_NAME,
        context_length=args.context_length,
        forecast_length=args.forecast_length,
        ridge_alpha=args.ridge_alpha,
    )
    linear_model = _build_model(
        _LINEAR_NAME,
        context_length=args.context_length,
        forecast_length=args.forecast_length,
        ridge_alpha=args.ridge_alpha,
    )

    # The linear Ridge is the only variant that trains; it builds its own
    # (context -> horizon) windows from ``train_data`` internally. Its training
    # metadata goes to a throwaway, reserved (``_``-prefixed) results subdir so
    # the summarizer skips it.
    train_output_dir = paths.results / _EXPERIMENT_TYPE / "_train" / _LINEAR_NAME
    fit_metrics = linear_model.fit(train_data, output_dir=str(train_output_dir))
    n_windows = fit_metrics.get("train_metrics", {}).get("n_windows", 0)

    models: dict[str, BaseTimeSeriesFoundationModel] = {
        _NAIVE_NAME: naive_model,
        _LINEAR_NAME: linear_model,
    }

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

    ctx_fh = f"{args.context_length}ctx_{args.forecast_length}fh"
    plot_path = None
    per_patient = split_multipatient_dataframe(test_data)
    first_patient = sorted(per_patient)[0]
    window_units, _ = build_episodes(
        per_patient[first_patient],
        context_length=args.context_length,
        forecast_length=args.forecast_length,
        target_col=TARGET_COL,
    )
    if window_units:
        window = window_units[0]
        window_context = pd.DataFrame({TARGET_COL: window["context"]})
        window_predictions = {
            name: np.asarray(model.predict(window_context), dtype=float)
            for name, model in models.items()
        }
        plot_path = plot_forecast_comparison(
            window["context"],
            window["target"],
            window_predictions,
            paths.results / _EXPERIMENT_TYPE / ctx_fh / "forecast_comparison.png",
        )

    print(f"[example] trained baselines 'linear' Ridge on {n_windows} windows")
    for model_name, metrics in scored.items():
        print(
            f"[example]   {model_name:<13} "
            f"rmse={metrics['rmse']:.3f}  mae={metrics['mae']:.3f}  "
            f"units={metrics['num_units']}"
        )
    print(f"[example] summary rows: {len(summary)} -> {paths.results}")
    if plot_path is not None:
        print(f"[example] wrote plot {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
