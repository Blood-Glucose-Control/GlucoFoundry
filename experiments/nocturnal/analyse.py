# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""One command for each analysis of nocturnal evaluation runs.

    python -m experiments.nocturnal.analyse <analysis> --output-dir <folder> RUN_DIR...

Each writes its tables as CSV files and what the tables do not say (settings,
exclusions, notes) as ``notes.json``. The analyses themselves are in the modules
this one imports; it only decides which tables they are asked for. The study's
``analyse`` stage runs all of them on the study's own runs.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from experiments.nocturnal import (
    alarm_analysis,
    anchor_robustness,
    covariate_uplift,
    error_analysis,
    risk_aggregation,
    significance,
    sleep_robustness,
)
from experiments.nocturnal.summarize import NocturnalSummarizer

#: The per-episode metrics the tables are made for; lower is better for each.
METRICS = ("wql", "rmse")


@dataclass(frozen=True)
class Options:
    """What the analyses can be told."""

    #: Label of the run every other is compared with, such as ``tft+iob``.
    reference: str
    #: The anchor the others are compared with, such as ``0000``.
    baseline_anchor: str = "0000"
    n_boot: int = 10000
    seed: int = 0

    @property
    def bootstrap(self) -> dict[str, int]:
        return {"n_boot": self.n_boot, "random_state": self.seed}


@dataclass
class Tables:
    """What an analysis returns."""

    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, table in self.tables.items():
            table.to_csv(folder / f"{name}.csv", index=False)
        text = json.dumps(self.notes, indent=2, default=str)
        (folder / "notes.json").write_text(text + "\n", encoding="utf-8")


def leaderboard(runs: Sequence[Path], _options: Options) -> Tables:
    """Every metric, the model's size and the time it took, one row per run."""
    table = NocturnalSummarizer().summarize_runs(runs)
    return Tables({"leaderboard": table})


def compare_models(runs: Sequence[Path], options: Options) -> Tables:
    """Means with intervals, differences from the reference, and average ranks."""
    result = Tables()
    for metric in METRICS:
        episodes = significance.load_episode_metrics(runs, metric=metric)
        result.tables[f"{metric}_by_model"] = significance.clustered_metric_cis(
            episodes, metric=metric, **options.bootstrap
        )
        result.tables[f"{metric}_vs_reference"] = significance.paired_model_comparisons(
            episodes, reference=options.reference, metric=metric, **options.bootstrap
        )
        try:
            ranking = significance.cross_dataset_critical_difference(
                episodes, metric=metric
            )
        except ValueError as exc:
            # Too few models or datasets to rank, or a model without a dataset.
            result.notes[f"{metric}_ranks"] = f"not made: {exc}"
            continue
        ranks = sorted(ranking.average_ranks.items(), key=lambda item: item[1])
        result.tables[f"{metric}_ranks"] = pd.DataFrame(
            ranks, columns=pd.Index(["model", "average_rank"])
        )
        result.notes[f"{metric}_ranks"] = {
            "n_datasets": ranking.n_datasets,
            "friedman_p_value": ranking.friedman_p_value,
            "critical_difference": ranking.critical_difference,
            "different_pairs": ranking.significant_pairs,
        }
    return result


def covariates(runs: Sequence[Path], options: Options) -> Tables:
    """What insulin and carbohydrate inputs change for the same model."""
    report = covariate_uplift.covariate_uplift(
        runs, episode_metrics=["wql"], **options.bootstrap
    )
    ranks = {
        regime: {
            "average_ranks": ranking.average_ranks,
            "friedman_p_value": ranking.friedman_p_value,
            "critical_difference": ranking.critical_difference,
        }
        for regime, ranking in report.glucose_ranking.items()
    }
    return Tables(
        {
            "uplift": report.uplift,
            "skipped": report.skipped,
            "glucose_means": report.glucose_means,
        },
        {
            "settings": report.settings,
            "notes": report.notes,
            "glucose_ranking": ranks,
        },
    )


def errors(runs: Sequence[Path], options: Options) -> Tables:
    """Where the forecasts fail: glucose range, trend, lead time, patients."""
    report = error_analysis.analyze_errors(runs, **options.bootstrap)
    return Tables(
        {
            "by_regime": report.regime_metrics,
            "failure_modes": report.failure_modes,
            "systematic_failures": report.systematic_failures,
            "by_cohort": report.cohort.estimates,
            "cohort_comparisons": report.cohort.comparisons,
            "cohort_summary": report.cohort_summary,
            "metadata_coverage": report.metadata_coverage,
            "by_patient": report.patient_summary,
            "patient_consistency": report.patient_consistency,
            "skipped": report.skipped_runs,
        },
        {"settings": report.settings, "notes": report.notes},
    )


def alarms(runs: Sequence[Path], _options: Options) -> Tables:
    """Hypoglycemia alarms: caught, missed and false, per alarm policy."""
    report = alarm_analysis.analyze_alarms(runs)
    return Tables(
        {
            "alarms": report.metrics,
            "by_cohort": report.subgroup_metrics,
            "by_patient": report.patient_metrics,
            "point_vs_risk": report.ranking_comparison,
        }
    )


def risk(runs: Sequence[Path], options: Options) -> Tables:
    """Whether the way a night's risk is summed up changes the ranking."""
    episodes = risk_aggregation.load_episode_risk(runs)
    metrics = risk_aggregation.episode_risk_metrics(episodes, **options.bootstrap)
    stability = risk_aggregation.ranking_stability(metrics)
    return Tables(
        {
            "by_aggregation": metrics,
            "ranking_stability": stability,
            "summary": risk_aggregation.aggregation_sensitivity_summary(stability),
        }
    )


def sleep(runs: Sequence[Path], options: Options) -> Tables:
    """Whether nights with signs of being awake change the ranking."""
    result = Tables()
    for metric in METRICS:
        episodes = sleep_robustness.load_sleep_metrics(runs, metric=metric)
        stability = sleep_robustness.ranking_stability(episodes, metric=metric)
        result.tables[f"{metric}_by_subset"] = sleep_robustness.metric_by_sleep_subset(
            episodes, metric=metric, **options.bootstrap
        )
        result.tables[f"{metric}_summary"] = sleep_robustness.sleep_stability_summary(
            stability
        )
    return result


def anchors(runs: Sequence[Path], options: Options) -> Tables:
    """Whether another start of the night changes the scores and the ranking."""
    result = Tables(notes={"baseline_anchor": options.baseline_anchor})
    baseline = {"baseline_anchor": options.baseline_anchor}
    for metric in METRICS:
        episodes = anchor_robustness.load_anchor_metrics(runs, metric=metric)
        stability = anchor_robustness.ranking_stability(
            episodes, metric=metric, **baseline
        )
        result.tables[f"{metric}_by_anchor"] = anchor_robustness.metric_by_anchor(
            episodes, metric=metric, **options.bootstrap
        )
        result.tables[f"{metric}_ranking_stability"] = stability
        result.tables[f"{metric}_summary"] = anchor_robustness.anchor_stability_summary(
            stability, **baseline
        )
    return result


#: Every analysis by the name of its command. All but ``anchors`` pool the runs
#: they get by model and dataset, so they need runs of a single anchor.
ANALYSES: Mapping[str, Callable[[Sequence[Path], Options], Tables]] = {
    "leaderboard": leaderboard,
    "models": compare_models,
    "covariates": covariates,
    "errors": errors,
    "alarms": alarms,
    "risk": risk,
    "sleep": sleep,
    "anchors": anchors,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.nocturnal.analyse",
        description=(__doc__ or "").split("\n\n")[0],
    )
    commands = parser.add_subparsers(dest="analysis", required=True, metavar="ANALYSIS")
    for name, analysis in ANALYSES.items():
        summary = (analysis.__doc__ or "").strip()
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument(
            "--reference",
            default="naive_baseline",
            help="the run the others are compared with, as the tables label it "
            "(default: naive_baseline)",
        )
        command.add_argument(
            "--baseline-anchor",
            default="0000",
            help="the anchor the others are compared with (default: 0000)",
        )
        command.add_argument("--n-boot", type=int, default=10000)
        command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    options = Options(args.reference, args.baseline_anchor, args.n_boot, args.seed)
    result = ANALYSES[args.analysis](args.run_dirs, options)
    result.write(args.output_dir)
    for name, table in result.tables.items():
        print(f"{args.output_dir / name}.csv: {len(table)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
