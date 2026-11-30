# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""End-to-end driver for the ``example`` reproducibility smoke.

Generates synthetic CGM data, scores a carry-forward baseline, and writes run
artifacts under this experiment's ``results/`` tree, proving that a fresh clone
can run an experiment end-to-end on the base dependencies.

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

import pandas as pd

from experiments.example.baselines import CARRY_FORWARD_NAME, carry_forward
from experiments.example.data import TARGET_COL, make_synthetic_cgm
from experiments.example.episodes import build_episodes
from experiments.example.eval import evaluate
from experiments.example.summarize import _EXPERIMENT_TYPE, ExampleSummarizer
from src.experiments.registry import get_experiment_paths

_DATASET_NAME = "synthetic"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="experiments.example.run",
        description="Run the self-contained example reproducibility smoke.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-patients", type=int, default=3)
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--forecast-length", type=int, default=12)
    return parser


def _write_predictions(
    run_dir: Path,
    data: pd.DataFrame,
    *,
    context_length: int,
    forecast_length: int,
) -> None:
    rows: list[dict[str, object]] = []
    for patient_id, patient_df in data.groupby("patient_id", sort=True):
        units, _ = build_episodes(
            patient_df,
            context_length=context_length,
            forecast_length=forecast_length,
            target_col=TARGET_COL,
        )
        for unit_index, unit in enumerate(units):
            prediction = carry_forward(unit["context"], forecast_length)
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


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    data = make_synthetic_cgm(
        num_patients=args.num_patients, days=args.days, seed=args.seed
    )
    metrics = evaluate(
        carry_forward,
        data,
        context_length=args.context_length,
        forecast_length=args.forecast_length,
        target_col=TARGET_COL,
    )

    paths = get_experiment_paths("example").ensure()
    ctx_fh = f"{args.context_length}ctx_{args.forecast_length}fh"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = (
        paths.results
        / _EXPERIMENT_TYPE
        / ctx_fh
        / CARRY_FORWARD_NAME
        / f"{timestamp}_{_DATASET_NAME}_smoke"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "dataset": _DATASET_NAME,
        "model": CARRY_FORWARD_NAME,
        "context_length": args.context_length,
        "forecast_length": args.forecast_length,
        "seed": args.seed,
        **metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    _write_predictions(
        run_dir,
        data,
        context_length=args.context_length,
        forecast_length=args.forecast_length,
    )

    summary = ExampleSummarizer().summarize(metric="rmse")

    print(
        f"[example] wrote {run_dir / 'metrics.json'} "
        f"(rmse={metrics['rmse']:.3f}, mae={metrics['mae']:.3f}, "
        f"units={metrics['num_units']})"
    )
    print(f"[example] summary rows: {len(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
