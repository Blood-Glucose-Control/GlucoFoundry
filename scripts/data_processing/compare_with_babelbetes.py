#!/usr/bin/env python3
# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Compare a processed dataset with BabelBetes' output for the same study.

BabelBetes (https://github.com/nudgebg/babelbetes) reads the same Jaeb raw files
as some of our loaders. This script reports, per participant and for the whole
dataset, where the two outputs differ in reading counts, glucose distribution,
daily bolus, basal, total insulin and carbohydrate totals, and time coverage.
The rules of the comparison are in ``src/data/babelbetes_comparison.py``.

It works for any dataset both projects cover; nothing in it is specific to one.
BabelBetes runs in its own environment, and this script only reads the Parquet
files it wrote. docs/user-guide/datasets/babelbetes-comparison.md has the setup.

Usage:
    # Real timestamps on both sides
    python scripts/data_processing/compare_with_babelbetes.py \
        --dataset brown_2019 --study DCLP3 \
        --reference-dir /path/to/babelbetes/out

    # Day offsets: each project picked its own start date
    python scripts/data_processing/compare_with_babelbetes.py \
        --dataset aleppo_2017 --study ReplaceBG \
        --reference-dir /path/to/babelbetes/out \
        --ours-base-date 2020-01-01 --reference-base-date 2015-01-01 \
        --output-dir cache/babelbetes_comparison/aleppo_2017

``--output-dir`` receives ``report.md``, ``summary.csv``, ``participants.csv``
and ``metrics.csv``. The last two hold per-participant values derived from the
study data: keep them out of the repository (``cache/`` is ignored by git).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data.babelbetes_comparison import (
    compare_extracts,
    extract_from_processed,
    extract_from_reference,
    format_report,
    load_reference_tables,
    summarize,
)
from src.data.diabetes_datasets.data_loader import get_loader
from src.data.loader_registry import get_dataset_spec

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a processed dataset with BabelBetes' output."
    )
    parser.add_argument(
        "--dataset", required=True, help="GlucoFoundry dataset name, e.g. brown_2019."
    )
    parser.add_argument(
        "--study", required=True, help="BabelBetes study name, e.g. DCLP3."
    )
    parser.add_argument(
        "--reference-dir",
        required=True,
        type=Path,
        help="BabelBetes output directory (the one holding cgm/, bolus/, basal/).",
    )
    parser.add_argument(
        "--ours-base-date",
        type=pd.Timestamp,
        help="Start date our loader gives day-offset timestamps (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--reference-base-date",
        type=pd.Timestamp,
        help="Start date BabelBetes gives the same timestamps (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--max-basal-hold-minutes",
        type=float,
        help=(
            "Longest time a BabelBetes basal rate is held when no later row "
            "replaces it; use it where the pump log has gaps. Default: until "
            "the next row."
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for the report and CSV tables."
    )
    args = parser.parse_args(argv)
    if (args.ours_base_date is None) != (args.reference_base_date is None):
        parser.error("--ours-base-date and --reference-base-date go together")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    spec = get_dataset_spec(args.dataset)
    if spec.patient_id_prefix is None:
        raise ValueError(f"Dataset {args.dataset!r} declares no patient_id_prefix")
    time_shift = pd.Timedelta(0)
    if args.ours_base_date is not None:
        time_shift = args.ours_base_date - args.reference_base_date
    max_basal_hold = (
        None
        if args.max_basal_hold_minutes is None
        else pd.Timedelta(minutes=args.max_basal_hold_minutes)
    )

    logger.info("Reading BabelBetes %s from %s", args.study, args.reference_dir)
    reference = extract_from_reference(
        load_reference_tables(args.reference_dir, args.study),
        time_shift=time_shift,
        max_basal_hold=max_basal_hold,
    )
    logger.info("Loading processed %s", args.dataset)
    processed = get_loader(args.dataset, use_cached=True).processed_data
    if not isinstance(processed, dict) or not processed:
        raise ValueError(f"Dataset {args.dataset!r} has no processed data")
    ours = extract_from_processed(processed, spec.patient_id_prefix)

    comparison = compare_extracts(ours, reference)
    summary = summarize(comparison)
    report = "\n".join(
        [
            f"### `{args.dataset}` against BabelBetes `{args.study}`",
            "",
            f"BabelBetes timestamps shifted by {time_shift.days} days. "
            + (
                "A basal rate is held until the next basal row."
                if max_basal_hold is None
                else "A basal rate is held until the next basal row, for at most "
                f"{args.max_basal_hold_minutes:g} minutes."
            ),
            "",
            format_report(comparison, summary),
        ]
    )
    print(report)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "report.md").write_text(report + "\n")
        summary.to_csv(args.output_dir / "summary.csv", index=False)
        comparison.participants.to_csv(
            args.output_dir / "participants.csv", index=False
        )
        comparison.metrics.to_csv(args.output_dir / "metrics.csv", index=False)
        logger.info("Wrote the report and tables to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
