# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""``glucofoundry runs`` — list and compare run manifests.

A thin, dependency-free CLI over
:mod:`src.workflows.runtime.manifest_reader`. It scans an artifacts root for
``run_manifest.json`` files and either tabulates them (``runs list``) or picks
the best run for a metric (``runs best``). MLflow remains the opt-in UI for
users who enable the tracking extra; this is the always-available view.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from src.workflows.runtime.manifest_reader import (
    GLUCOSE_POLICY_FIELD,
    RunRecord,
    best_run,
    filter_runs,
    load_runs,
    metric_names,
    summarize_runs,
)

#: Display columns shown before the per-run metric columns.
_DISPLAY_FIELDS: tuple[str, ...] = (
    "run_id",
    "workflow_name",
    "status",
    "duration_seconds",
    GLUCOSE_POLICY_FIELD,
)


def _load_filtered(args: argparse.Namespace) -> list[RunRecord]:
    records = load_runs(args.root)
    return filter_runs(
        records,
        status=args.status,
        workflow_name=args.workflow,
        glucose_policy=args.glucose_policy,
    )


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    header = list(columns)
    table = [header]
    for row in rows:
        table.append([_format_cell(row.get(col)) for col in header])
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(r)).rstrip()
        for r in table
    ]
    lines.insert(1, "  ".join("-" * widths[i] for i in range(len(header))))
    return "\n".join(lines)


def _render_csv(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: _format_cell(row.get(col)) for col in columns})
    return buffer.getvalue().rstrip("\n")


def _run_list(args: argparse.Namespace) -> int:
    records = _load_filtered(args)
    if not records:
        # Emit a valid empty payload for machine formats so piped consumers
        # (the compare-view use case) never receive a non-structured line.
        if args.format == "json":
            print("[]")
        elif args.format == "csv":
            pass  # no rows and no known columns -> empty output
        else:
            where = args.root or "(default artifacts root)"
            print(f"No run manifests found under {where}.")
        return 0

    selected_metrics = (
        [m.strip() for m in args.metrics.split(",") if m.strip()]
        if args.metrics
        else metric_names(records)
    )
    rows = summarize_runs(records, metrics=selected_metrics)
    columns = [*_DISPLAY_FIELDS, *selected_metrics]

    if args.sort_by:
        # Partition so rows missing the sort column always land last (and the
        # sort key never compares ``None`` against ``None``, which would raise).
        col = args.sort_by
        present = [r for r in rows if r.get(col) is not None]
        missing = [r for r in rows if r.get(col) is None]
        present.sort(key=lambda r: r[col], reverse=args.desc)
        rows = present + missing

    if args.format == "json":
        print(json.dumps(rows, indent=2, default=str))
    elif args.format == "csv":
        print(_render_csv(rows, columns))
    else:
        print(_render_table(rows, columns))
    return 0


def _run_best(args: argparse.Namespace) -> int:
    records = _load_filtered(args)
    try:
        winner = best_run(records, args.metric, maximize=args.maximize)
    except ValueError as exc:
        print(f"{exc} Select one with --glucose-policy.", file=sys.stderr)
        return 1
    if winner is None:
        print(f"No run reports metric '{args.metric}'.")
        return 1

    summary = winner.summary()
    if args.format == "json":
        print(json.dumps(summary, indent=2, default=str))
    else:
        direction = "max" if args.maximize else "min"
        print(
            f"Best run by {args.metric} ({direction}): "
            f"{winner.run_id} = {winner.key_metrics[args.metric]:.6g}"
        )
        print(f"  workflow: {winner.workflow_name}  status: {winner.status}")
        print(f"  glucose conversion policy: {winner.glucose_policy}")
        print(f"  manifest: {winner.path}")
    return 0


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Artifacts root to scan (default: GLUCOFOUNDRY_ARTIFACTS_ROOT or "
        "the repository experiments/ directory).",
    )
    parser.add_argument(
        "--status",
        default=None,
        help="Only include runs with this status (e.g. success, failed).",
    )
    parser.add_argument(
        "--workflow",
        default=None,
        help="Only include runs with this workflow_name.",
    )
    parser.add_argument(
        "--glucose-policy",
        help="Only include runs with this loader glucose policy (or 'unknown').",
    )


def add_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "runs",
        help="List and compare run manifests across an artifacts root.",
        description="Enumerate, filter, and compare run manifests.",
    )
    runs_sub = parser.add_subparsers(dest="runs_command", required=True)

    list_p = runs_sub.add_parser(
        "list",
        help="Tabulate every run's key metrics.",
        description="Enumerate and compare run manifests across an artifacts root.",
    )
    _add_common(list_p)
    list_p.add_argument(
        "--metrics",
        default=None,
        help="Comma-separated subset of metric columns (default: all metrics).",
    )
    list_p.add_argument(
        "--sort-by",
        default=None,
        help="Column (field or metric) to sort by.",
    )
    list_p.add_argument(
        "--desc",
        action="store_true",
        help="Sort in descending order.",
    )
    list_p.add_argument(
        "--format",
        choices=("table", "json", "csv"),
        default="table",
        help="Output format (default: table).",
    )
    list_p.set_defaults(func=_run_list)

    best_p = runs_sub.add_parser(
        "best",
        help="Find the best run by a metric.",
        description="Select the run with the best value for a metric.",
    )
    _add_common(best_p)
    best_p.add_argument(
        "--metric",
        required=True,
        help="Metric name to rank runs by.",
    )
    best_p.add_argument(
        "--maximize",
        action="store_true",
        help="Treat higher as better (default: lower is better, for error metrics).",
    )
    best_p.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    best_p.set_defaults(func=_run_best)

    return parser
