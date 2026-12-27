# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Figures drawn from the tables of ``experiments.nocturnal.analyse``.

    python -m experiments.nocturnal.figures <tables> --output-dir <folder>

``<tables>`` holds one folder per analysis, by the analysis's name. A figure
shows one row per model and one panel per dataset, and is written as PNG and
PDF. Its numbers are in the table it is drawn from.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

_INK, _QUIET_INK, _GRID = "#191919", "#666666", "#e4e4e4"
#: In this order; checked to stay apart for colour-blind readers.
_SERIES = ("#257de0", "#f47230", "#00b894")
_BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
_STYLE = {
    "font.size": 9,
    "text.color": _INK,
    "axes.labelcolor": _QUIET_INK,
    "axes.titlesize": 10,
    "axes.edgecolor": _GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.color": _QUIET_INK,
    "ytick.color": _INK,
    "ytick.major.size": 0,
    "xtick.major.size": 0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def _panels(
    datasets: Sequence[str], n_rows: int, width: float = 3.6
) -> tuple[Any, Any]:
    """One panel per dataset, side by side, with the same rows and scale."""
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(1.8 + width * len(datasets), 1.6 + 0.26 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, dataset in zip(axes[0], datasets):
        ax.set_title(dataset, loc="left")
    return fig, axes[0]


def _rows(ax: Any, labels: Sequence[str]) -> None:
    """Name the rows, the first one on top."""
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)


def _reference_line(ax: Any, x: float) -> None:
    """A line to compare with; the axis label says what it stands for."""
    ax.axvline(x, color=_QUIET_INK, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)


def _dots(
    ax: Any, x: Any, y: Any, low: Any, high: Any, color: str, label: str = ""
) -> None:
    ax.hlines(y, low, high, color=color, linewidth=2, zorder=2)
    ax.scatter(
        x, y, s=52, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=label
    )
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color=_GRID, linewidth=1)
    ax.set_axisbelow(True)


def _best_first(table: pd.DataFrame, value: str) -> list[str]:
    """Models by their mean rank over the datasets, the lowest *value* first."""
    ranks = table.groupby("dataset")[value].rank()
    return list(ranks.groupby(table["model"]).mean().sort_values(kind="stable").index)


def scores(tables: Path) -> Optional[Figure]:
    """WQL of every model with its 95% interval."""
    table = pd.read_csv(tables / "models" / "wql_by_model.csv")
    models = _best_first(table, "estimate")
    fig, axes = _panels(sorted(table["dataset"].unique()), len(models))
    for ax, (_, part) in zip(axes, table.groupby("dataset", sort=True)):
        part = part.set_index("model").reindex(models)
        rows = np.arange(len(models))
        _dots(ax, part["estimate"], rows, part["ci_low"], part["ci_high"], _SERIES[0])
        ax.set_xlabel("WQL (mmol/L), lower is better")
        _rows(ax, models)
    fig.suptitle("Forecast error by model", x=0.01, ha="left")
    return fig


def covariates(tables: Path) -> Optional[Figure]:
    """How much insulin and carbohydrate inputs lower each model's WQL."""
    table = pd.read_csv(tables / "covariates" / "uplift.csv")
    table = table[table["metric"] == "wql"]
    if table.empty:
        return None
    models = sorted(table["model"].unique())
    input_sets = sorted(table["input_set"].unique())
    fig, axes = _panels(sorted(table["dataset"].unique()), 2 * len(models))
    for ax, (_, part) in zip(axes, table.groupby("dataset", sort=True)):
        for number, input_set in enumerate(input_sets):
            of_set = part[part["input_set"] == input_set].set_index("model")
            of_set = of_set.reindex(models)
            rows = np.arange(len(models)) + 0.26 * (number - (len(input_sets) - 1) / 2)
            _dots(
                *(ax, of_set["uplift"], rows, of_set["ci_low"], of_set["ci_high"]),
                *(_SERIES[number], input_set),
            )
        _reference_line(ax, 0.0)
        ax.set_xlabel("WQL saved over glucose only (mmol/L)")
        _rows(ax, models)
    if len(input_sets) > 1:
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=3
        )
    title = "What the extra inputs change"
    fig.suptitle(
        title if len(input_sets) > 1 else f"{title} ({input_sets[0]})",
        x=0.01,
        ha="left",
    )
    return fig


def _heatmap(
    table: pd.DataFrame, columns: Sequence[str], unit: str, title: str, digits: int
) -> Figure:
    """*table* has ``model``, ``dataset``, ``column`` and ``value``."""
    models = _best_first(
        table.groupby(["dataset", "model"], as_index=False)["value"].mean(), "value"
    )
    fig, axes = _panels(
        sorted(table["dataset"].unique()), len(models), width=0.9 + 0.36 * len(columns)
    )
    low, high = float(table["value"].min()), float(table["value"].max())
    image = None
    for ax, (_, part) in zip(axes, table.groupby("dataset", sort=True)):
        grid = part.pivot(index="model", columns="column", values="value")
        grid = grid.reindex(index=models, columns=list(columns))
        cells = grid.to_numpy(dtype=float)
        image = ax.pcolormesh(
            *(np.arange(len(columns) + 1) - 0.5, np.arange(len(models) + 1) - 0.5),
            *(np.ma.masked_invalid(cells),),
            cmap=_BLUES,
            vmin=low,
            vmax=high,
            edgecolors="white",
            linewidth=1.5,
        )
        for (row, column), value in np.ndenumerate(cells):
            if np.isfinite(value):
                dark = value > low + 0.45 * (high - low)
                color = "white" if dark else _INK
                ax.text(
                    *(column, row, f"{value:.{digits}f}"),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=color,
                )
        ax.set_xticks(range(len(columns)), columns)
        ax.spines["bottom"].set_visible(False)
        _rows(ax, models)
    assert image is not None
    bar = fig.colorbar(image, ax=list(axes), shrink=0.7, aspect=30, pad=0.02)
    bar.set_label(unit)
    bar.outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left")
    return fig


def lead_time(tables: Path) -> Optional[Figure]:
    """MAE in each hour after the start of the night."""
    table = pd.read_csv(tables / "errors" / "by_regime.csv")
    table = table[table["axis"] == "lead_time"].copy()
    ends = table["band"].str.extract(r"(\d+)\]$")[0]
    table = table[ends.notna()]
    if table.empty:
        return None
    hours = ends[ends.notna()].astype(int) // 60
    table["column"], table["value"] = hours.astype(str), table["mae"]
    fig = _heatmap(
        table[["model", "dataset", "column", "value"]],
        [str(hour) for hour in sorted(hours.unique())],
        "MAE (mmol/L)",
        "Forecast error by hour of the night",
        digits=1,
    )
    for ax in fig.axes[:-1]:
        ax.set_xlabel("hour after the start")
    return fig


def calibration(tables: Path) -> Optional[Figure]:
    """How often the glucose was inside the 80% forecast interval."""
    table = pd.read_csv(tables / "leaderboard" / "leaderboard.csv")
    table = table.dropna(subset=["coverage_80"])
    if table.empty:
        return None
    table["model"] = _labels(table)
    table["distance"] = (table["coverage_80"] - 0.8).abs()
    models = _best_first(table, "distance")
    fig, axes = _panels(sorted(table["dataset"].unique()), len(models))
    for ax, (_, part) in zip(axes, table.groupby("dataset", sort=True)):
        share = part.set_index("model")["coverage_80"].reindex(models)
        _dots(ax, share, np.arange(len(models)), 0.8, share, _SERIES[0])
        _reference_line(ax, 0.8)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f}%")
        ax.set_xlabel("glucose readings inside the 80% interval")
        _rows(ax, models)
    fig.suptitle("Calibration by model", x=0.01, ha="left")
    return fig


def _labels(leaderboard: pd.DataFrame) -> pd.Series:
    """The other tables' model labels; the leaderboard adds the chosen variant."""
    model = leaderboard["model"].str.replace(r"[/+].*", "", regex=True)
    extra = leaderboard["input_set"].map(lambda s: "" if s == "glucose" else f"+{s}")
    return model + extra


def anchors(tables: Path) -> Optional[Figure]:
    """WQL when the night starts at another time."""
    path = tables / "anchors" / "wql_by_anchor.csv"
    table = pd.read_csv(path, dtype={"anchor": str})
    if table["anchor"].nunique() < 2:
        return None

    def through_the_night(anchor: str) -> tuple[bool, int]:
        """22:00 before 00:30, and the meal anchor last."""
        if not anchor.isdigit():
            return True, 0
        return False, (int(anchor) + 1200) % 2400

    order = sorted(table["anchor"].unique(), key=through_the_night)
    names = {a: f"{a[:2]}:{a[2:]}" if a.isdigit() else a for a in order}
    table["column"], table["value"] = table["anchor"].map(names), table["estimate"]
    fig = _heatmap(
        table[["model", "dataset", "column", "value"]],
        [names[anchor] for anchor in order],
        "WQL (mmol/L)",
        "Forecast error by start of the night",
        digits=2,
    )
    for ax in fig.axes[:-1]:
        ax.set_xlabel("start of the night")
        ax.tick_params(axis="x", labelsize=7)
    return fig


#: Every figure by its file name, with the analyses whose tables it needs.
FIGURES: Mapping[str, tuple[Callable[[Path], Optional[Figure]], tuple[str, ...]]] = {
    "scores": (scores, ("models",)),
    "covariates": (covariates, ("covariates",)),
    "lead_time": (lead_time, ("errors",)),
    "calibration": (calibration, ("leaderboard",)),
    "anchors": (anchors, ("anchors",)),
}


def draw(tables: Path, folder: Path, names: Sequence[str] = ()) -> list[str]:
    """Draw the named figures, or all. Returns those the tables have data for."""
    folder.mkdir(parents=True, exist_ok=True)
    drawn = []
    with plt.rc_context(_STYLE):
        for name in names or FIGURES:
            figure, _ = FIGURES[name]
            fig = figure(tables)
            if fig is None:
                print(f"{name}: not drawn, the study has no data for it")
                continue
            for suffix in ("png", "pdf"):
                fig.savefig(folder / f"{name}.{suffix}", dpi=200)
            plt.close(fig)
            drawn.append(name)
            print(f"{folder / name}.png")
    return drawn


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.nocturnal.figures",
        description=(__doc__ or "").split("\n\n")[0],
    )
    parser.add_argument("tables", type=Path, help="one folder per analysis")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--figure",
        nargs="+",
        choices=list(FIGURES),
        default=[],
        help="only these figures (default: all)",
    )
    args = parser.parse_args(argv)
    draw(args.tables, args.output_dir, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
