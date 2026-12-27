# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Compare a processed GlucoFoundry dataset with BabelBetes' output for the same study.

`BabelBetes <https://github.com/nudgebg/babelbetes>`_ extracts CGM, bolus, basal
and carbohydrate events from the Jaeb type 1 diabetes studies. For a study both
projects cover, it is an independent reading of the same raw files, so a
difference between the two outputs points at a defect or a policy difference in
one of them.

BabelBetes keeps each event at its original time. GlucoFoundry resamples to a
regular grid. Rows therefore can't be matched, and this module compares what
resampling preserves: per-participant reading counts, the glucose distribution,
insulin and carbohydrate totals, and time coverage.

How each side is read:

- **Days.** A participant's days are the calendar days with at least one glucose
  reading. The *shared days* are the days both sides have. Unless a metric says
  ``all_days``, it is computed on the shared days only, so that a difference in
  coverage (BabelBetes drops whole participants and periods) is not reported
  again as a difference in every total.
- **GlucoFoundry insulin.** ``dose_units`` is all insulin a loader recorded.
  ``bolus`` is the bolus part, for the loaders that keep it; basal is then
  ``dose_units - bolus``. A loader without a ``bolus`` column gives a total
  only.
- **BabelBetes insulin.** A bolus is delivered evenly over its
  ``delivery_duration``. A basal rate holds until the participant's next basal
  row (BabelBetes' definition), and the last one until the participant's last
  row of any kind.
- **Time.** Both sides are compared on their own clock. Studies that publish
  day offsets are given a synthetic start date by each project; ``time_shift``
  moves BabelBetes' timestamps onto ours.

The reference environment and the command line are described in CONTRIBUTING.md
and ``scripts/data_processing/compare_with_babelbetes.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.unit import mmol_l_to_mg_dl
from .models import ColumnNames

PARTICIPANT = "participant"
DAY = "day"
DATETIME = "datetime"
GLUCOSE = "glucose_mg_dl"

#: Per-day quantities (U, U, U, g). A column a side can't provide is all-NaN.
DAILY_QUANTITIES = ("insulin_u", "bolus_u", "basal_u", "carbs_g")

#: BabelBetes event tables this module reads; only ``cgm`` is required.
REFERENCE_TABLES = ("cgm", "bolus", "basal", "carbs", "age")

GLUCOSE_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)

#: Out-of-range readings are stored as 39 and 401 mg/dL by Dexcom exports and
#: as 40 and 400 by BabelBetes. Counting readings strictly outside 40 to 400
#: shows which convention a side follows.
REPORTABLE_LOW_MG_DL = 40.0
REPORTABLE_HIGH_MG_DL = 400.0

#: Metrics that are counts or amounts, so the dataset figure is their sum over
#: participants. Every other metric is summarised by the participant median.
ADDITIVE_METRICS = frozenset(
    {
        "days",
        "readings_all_days",
        "readings",
        "readings_below_40_mg_dl",
        "readings_above_400_mg_dl",
        *DAILY_QUANTITIES,
        *(f"{name}_all_days" for name in DAILY_QUANTITIES),
    }
)


@dataclass(frozen=True)
class Extract:
    """One side of the comparison, in a form both sides can be reduced to.

    Attributes:
        glucose: One row per reading: ``participant``, ``datetime``,
            ``glucose_mg_dl``.
        daily: One row per participant and calendar day with any insulin or
            carbohydrate data: ``participant``, ``day`` and the
            :data:`DAILY_QUANTITIES`.
        age_years: Age per participant, indexed by ``participant``. Empty when
            the side has none.
    """

    glucose: pd.DataFrame
    daily: pd.DataFrame
    age_years: pd.Series


@dataclass(frozen=True)
class Comparison:
    """Result of :func:`compare_extracts`.

    Attributes:
        participants: One row per participant on either side: which side has
            them, each side's first and last reading and number of days, and the
            number of shared days.
        metrics: Long table, one row per participant and metric: ``ours``,
            ``reference`` and ``difference`` (ours minus reference).
    """

    participants: pd.DataFrame
    metrics: pd.DataFrame


def participant_key(value: object) -> str:
    """Return a participant ID in the form both sides are matched on.

    Whole numbers lose leading zeros and a trailing ``.0``; anything else is
    kept as a stripped string.
    """
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def _strip_prefix(patient_id: str, prefix: str) -> str:
    head = f"{prefix}_"
    if not patient_id.startswith(head):
        raise ValueError(
            f"Patient ID {patient_id!r} does not start with the dataset prefix {head!r}"
        )
    return participant_key(patient_id[len(head) :])


def _empty_daily() -> pd.DataFrame:
    frame = pd.DataFrame(
        {name: pd.Series(dtype=float) for name in DAILY_QUANTITIES},
    )
    frame.insert(0, DAY, pd.Series(dtype="datetime64[ns]"))
    frame.insert(0, PARTICIPANT, pd.Series(dtype=object))
    return frame


def _empty_glucose() -> pd.DataFrame:
    return pd.DataFrame(
        {
            PARTICIPANT: pd.Series(dtype=object),
            DATETIME: pd.Series(dtype="datetime64[ns]"),
            GLUCOSE: pd.Series(dtype=float),
        }
    )


def extract_from_processed(
    frames: Mapping[str, pd.DataFrame], patient_id_prefix: str
) -> Extract:
    """Reduce processed GlucoFoundry frames to an :class:`Extract`.

    Args:
        frames: ``patient_id`` to that patient's processed frame (datetime
            index), as ``DatasetBase.processed_data`` holds them.
        patient_id_prefix: The dataset's registered prefix (``"ale"`` for
            ``ale_229``); it is removed to match BabelBetes' raw IDs.

    Returns:
        Glucose in mg/dL, daily sums of ``dose_units`` (``insulin_u``),
        ``bolus`` (``bolus_u``) and ``carbohydrate_g`` (``carbs_g``), and
        ``basal_u`` as ``insulin_u - bolus_u`` where the frame has a ``bolus``
        column. A missing column gives NaN for every day.

    Raises:
        ValueError: If a frame has no datetime index or no ``bg_mM`` column, or
            a patient ID does not carry the prefix.
    """
    glucose_parts: list[pd.DataFrame] = []
    daily_parts: list[pd.DataFrame] = []
    ages: dict[str, float] = {}
    sources = {
        "insulin_u": ColumnNames.DOSE_UNITS.value,
        "bolus_u": ColumnNames.BOLUS.value,
        "carbs_g": ColumnNames.CARBOHYDRATE_G.value,
    }
    for patient_id, frame in frames.items():
        key = _strip_prefix(str(patient_id), patient_id_prefix)
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError(f"Processed frame of {patient_id} has no datetime index")
        if ColumnNames.BG.value not in frame.columns:
            raise ValueError(
                f"Processed frame of {patient_id} has no {ColumnNames.BG.value} column"
            )
        index = pd.DatetimeIndex(frame.index).as_unit("ns")
        bg = pd.to_numeric(frame[ColumnNames.BG.value], errors="coerce").to_numpy(
            dtype=float
        )
        has_reading = ~np.isnan(bg)
        glucose_parts.append(
            pd.DataFrame(
                {
                    PARTICIPANT: key,
                    DATETIME: index[has_reading],
                    GLUCOSE: mmol_l_to_mg_dl(bg[has_reading]),
                }
            )
        )

        day = index.normalize()
        sums = {}
        for name, column in sources.items():
            if column in frame.columns:
                values = pd.to_numeric(frame[column], errors="coerce")
                sums[name] = values.groupby(day).sum(min_count=1)
        if sums:
            daily = pd.DataFrame(sums).rename_axis(DAY).reset_index()
            daily.insert(0, PARTICIPANT, key)
            if "insulin_u" in daily and "bolus_u" in daily:
                daily["basal_u"] = daily["insulin_u"] - daily["bolus_u"]
            daily_parts.append(daily)

        if "age_years" in frame.columns:
            age = pd.to_numeric(frame["age_years"], errors="coerce").dropna()
            if not age.empty:
                ages[key] = float(age.iloc[0])

    glucose = (
        pd.concat(glucose_parts, ignore_index=True)
        if glucose_parts
        else _empty_glucose()
    )
    daily = pd.concat(daily_parts, ignore_index=True) if daily_parts else _empty_daily()
    daily = daily.reindex(columns=[PARTICIPANT, DAY, *DAILY_QUANTITIES])
    return Extract(
        glucose=glucose,
        daily=daily,
        age_years=pd.Series(ages, dtype=float).rename_axis(PARTICIPANT),
    )


def load_reference_tables(reference_dir: Path, study: str) -> dict[str, pd.DataFrame]:
    """Read one study's event tables from a BabelBetes output directory.

    BabelBetes writes ``<reference_dir>/<table>/study_name=<study>/patient_id=<id>/``
    Parquet files. Tables it did not extract for the study (carbohydrates for
    most studies) are left out of the result.

    Raises:
        FileNotFoundError: If the study has no ``cgm`` table there. The message
            lists the studies that do.
    """
    reference_dir = Path(reference_dir)
    tables: dict[str, pd.DataFrame] = {}
    for name in REFERENCE_TABLES:
        if not (reference_dir / name / f"study_name={study}").is_dir():
            continue
        table = pd.read_parquet(
            reference_dir / name, filters=[("study_name", "in", [study])]
        )
        tables[name] = table.drop(columns=["study_name"])
    if "cgm" not in tables:
        found = sorted(
            path.name.removeprefix("study_name=")
            for path in (reference_dir / "cgm").glob("study_name=*")
        )
        raise FileNotFoundError(
            f"No BabelBetes cgm table for study {study!r} under {reference_dir}. "
            f"Studies found there: {found}"
        )
    return tables


def spread_over_days(
    participant: pd.Series, start: pd.Series, end: pd.Series, amount: pd.Series
) -> pd.DataFrame:
    """Split amounts delivered evenly over intervals into calendar-day sums.

    Args:
        participant: Participant of each interval.
        start: Start of each interval.
        end: End of each interval. An interval that ends at or before its start
            delivers its whole amount on the start day.
        amount: Amount delivered over each interval.

    Returns:
        ``participant``, ``day`` and ``amount``, one row per participant and day
        with at least one interval.
    """
    frame = pd.DataFrame(
        {
            PARTICIPANT: participant.to_numpy(),
            "start": pd.to_datetime(start).to_numpy(dtype="datetime64[ns]"),
            "end": pd.to_datetime(end).to_numpy(dtype="datetime64[ns]"),
            "amount": pd.to_numeric(amount).to_numpy(dtype=float),
        }
    )
    frame["end"] = frame["end"].where(frame["end"] > frame["start"], frame["start"])
    first_day = frame["start"].dt.normalize()
    # An interval ending exactly at midnight delivers nothing on the next day.
    last_day = (frame["end"] - pd.Timedelta(1, "ns")).dt.normalize()
    last_day = last_day.where(last_day > first_day, first_day)
    extra_days = ((last_day - first_day) // pd.Timedelta(days=1)).to_numpy(dtype=int)

    repeats = extra_days + 1
    rows = frame.loc[frame.index.repeat(repeats)].reset_index(drop=True)
    offset = np.concatenate([np.arange(n) for n in repeats]) if len(frame) else []
    rows[DAY] = (
        np.repeat(first_day.to_numpy(), repeats) + pd.to_timedelta(offset, unit="D")
    ).astype("datetime64[ns]")
    length = (rows["end"] - rows["start"]) / pd.Timedelta(hours=1)
    overlap = (
        np.minimum(rows["end"], rows[DAY] + pd.Timedelta(days=1))
        - np.maximum(rows["start"], rows[DAY])
    ) / pd.Timedelta(hours=1)
    share = (overlap / length).where(length > 0, 1.0)
    rows["amount"] = rows["amount"] * share
    return rows.groupby([PARTICIPANT, DAY], as_index=False, sort=True)["amount"].sum()


def _prepare_reference_table(
    table: pd.DataFrame, time_shift: pd.Timedelta
) -> pd.DataFrame:
    out = table.copy()
    out[PARTICIPANT] = out["patient_id"].astype(str).map(participant_key)
    out = out.drop(columns=["patient_id"])
    if DATETIME in out.columns:
        out[DATETIME] = pd.to_datetime(out[DATETIME]).astype("datetime64[ns]")
        out[DATETIME] = out[DATETIME] + time_shift
        out = out.sort_values([PARTICIPANT, DATETIME], kind="stable")
    return out.reset_index(drop=True)


def extract_from_reference(
    tables: Mapping[str, pd.DataFrame],
    time_shift: pd.Timedelta = pd.Timedelta(0),
    max_basal_hold: pd.Timedelta | None = None,
) -> Extract:
    """Reduce BabelBetes event tables to an :class:`Extract`.

    Args:
        tables: BabelBetes tables by name, as :func:`load_reference_tables`
            returns them: ``cgm`` (``patient_id``, ``datetime``, ``cgm`` in
            mg/dL) and optionally ``bolus`` (``bolus`` in U,
            ``delivery_duration``), ``basal`` (``basal_rate`` in U/h),
            ``carbs`` (``carbs`` in g) and ``age`` (``age`` in years).
        time_shift: Added to every BabelBetes timestamp, to put it on our clock.
        max_basal_hold: Longest time a basal rate is held when no later row
            replaces it. ``None`` holds it until the next row, as BabelBetes
            defines the table.

    Returns:
        Glucose, and daily bolus, basal, total insulin and carbohydrates.
        ``insulin_u`` is bolus plus basal; a table BabelBetes did not extract
        gives NaN.

    Raises:
        ValueError: If there is no ``cgm`` table.
    """
    if "cgm" not in tables:
        raise ValueError("BabelBetes tables must include 'cgm'")
    prepared = {
        name: _prepare_reference_table(table, time_shift)
        for name, table in tables.items()
    }

    cgm = prepared["cgm"]
    glucose = cgm.rename(columns={"cgm": GLUCOSE})[[PARTICIPANT, DATETIME, GLUCOSE]]

    daily_parts: dict[str, pd.Series] = {}
    if "bolus" in prepared:
        bolus = prepared["bolus"]
        duration = pd.to_timedelta(bolus["delivery_duration"]).fillna(pd.Timedelta(0))
        spread = spread_over_days(
            bolus[PARTICIPANT],
            bolus[DATETIME],
            bolus[DATETIME] + duration,
            bolus["bolus"],
        )
        daily_parts["bolus_u"] = spread.set_index([PARTICIPANT, DAY])["amount"]
    if "basal" in prepared:
        basal = prepared["basal"]
        # A rate with no later row is held to the participant's last row of any kind.
        last_row = (
            pd.concat(
                [
                    table[[PARTICIPANT, DATETIME]]
                    for table in prepared.values()
                    if DATETIME in table.columns
                ]
            )
            .groupby(PARTICIPANT)[DATETIME]
            .max()
        )
        end = basal.groupby(PARTICIPANT)[DATETIME].shift(-1)
        end = end.fillna(basal[PARTICIPANT].map(last_row))
        if max_basal_hold is not None:
            end = end.where(
                end <= basal[DATETIME] + max_basal_hold,
                basal[DATETIME] + max_basal_hold,
            )
        hours = (end - basal[DATETIME]) / pd.Timedelta(hours=1)
        spread = spread_over_days(
            basal[PARTICIPANT],
            basal[DATETIME],
            end,
            basal["basal_rate"] * hours.clip(lower=0),
        )
        daily_parts["basal_u"] = spread.set_index([PARTICIPANT, DAY])["amount"]
    if "carbs" in prepared:
        carbs = prepared["carbs"]
        daily_parts["carbs_g"] = carbs.groupby(
            [carbs[PARTICIPANT], carbs[DATETIME].dt.normalize().rename(DAY)]
        )["carbs"].sum()

    if daily_parts:
        daily = pd.DataFrame(daily_parts)
        insulin = [name for name in ("bolus_u", "basal_u") if name in daily]
        if insulin:
            daily["insulin_u"] = daily[insulin].sum(axis=1, min_count=1)
        daily = daily.rename_axis([PARTICIPANT, DAY]).reset_index()
    else:
        daily = _empty_daily()
    daily = daily.reindex(columns=[PARTICIPANT, DAY, *DAILY_QUANTITIES])

    age = pd.Series(dtype=float).rename_axis(PARTICIPANT)
    if "age" in prepared:
        age = prepared["age"].set_index(PARTICIPANT)["age"].astype(float)
    return Extract(glucose=glucose, daily=daily, age_years=age)


def _glucose_metrics(values: np.ndarray) -> dict[str, float]:
    """Distribution metrics of one participant's glucose readings (mg/dL)."""
    if values.size == 0:
        return {"readings": 0.0}
    # Our readings were converted to mmol/L and back; rounding removes the float
    # error so a reading of exactly 40 or 400 is not counted as out of range.
    values = np.round(values, 6)
    metrics = {
        "readings": float(values.size),
        "glucose_mean_mg_dl": float(values.mean()),
        "glucose_sd_mg_dl": float(values.std(ddof=1)) if values.size > 1 else np.nan,
    }
    for q, value in zip(GLUCOSE_QUANTILES, np.quantile(values, GLUCOSE_QUANTILES)):
        metrics[f"glucose_p{round(q * 100):02d}_mg_dl"] = float(value)
    metrics["pct_below_54_mg_dl"] = float((values < 54).mean() * 100)
    metrics["pct_below_70_mg_dl"] = float((values < 70).mean() * 100)
    metrics["pct_70_to_180_mg_dl"] = float(
        ((values >= 70) & (values <= 180)).mean() * 100
    )
    metrics["pct_above_180_mg_dl"] = float((values > 180).mean() * 100)
    metrics["pct_above_250_mg_dl"] = float((values > 250).mean() * 100)
    metrics["readings_below_40_mg_dl"] = float((values < REPORTABLE_LOW_MG_DL).sum())
    metrics["readings_above_400_mg_dl"] = float((values > REPORTABLE_HIGH_MG_DL).sum())
    return metrics


def _glucose_days(extract: Extract) -> pd.DataFrame:
    """The participant-days on which a side has at least one glucose reading."""
    glucose = extract.glucose
    return pd.DataFrame(
        {
            PARTICIPANT: glucose[PARTICIPANT].to_numpy(),
            DAY: glucose[DATETIME].dt.normalize().to_numpy(dtype="datetime64[ns]"),
        }
    ).drop_duplicates(ignore_index=True)


def _on_days(frame: pd.DataFrame, days: pd.DataFrame) -> np.ndarray:
    """Boolean mask of the rows of ``frame`` whose participant-day is in ``days``."""
    marked = frame[[PARTICIPANT, DAY]].merge(
        days.assign(_shared=True), on=[PARTICIPANT, DAY], how="left"
    )
    return marked["_shared"].notna().to_numpy()


def _side_metrics(extract: Extract, shared: pd.DataFrame) -> pd.DataFrame:
    """One side's metrics, indexed by participant, one column per metric."""
    glucose = extract.glucose.assign(
        **{
            DAY: extract.glucose[DATETIME]
            .dt.normalize()
            .to_numpy(dtype="datetime64[ns]")
        }
    )
    by_participant = glucose.groupby(PARTICIPANT)
    metrics = pd.DataFrame(
        {
            "days": by_participant[DAY].nunique().astype(float),
            "readings_all_days": by_participant.size().astype(float),
        }
    )

    shared_rows = {
        participant: _glucose_metrics(group[GLUCOSE].to_numpy(dtype=float))
        for participant, group in glucose[_on_days(glucose, shared)].groupby(
            PARTICIPANT
        )
    }
    if shared_rows:
        metrics = metrics.join(pd.DataFrame.from_dict(shared_rows, orient="index"))

    daily = extract.daily
    available = [name for name in DAILY_QUANTITIES if daily[name].notna().any()]
    if available:
        all_days = daily.groupby(PARTICIPANT)[available].sum(min_count=1)
        metrics = metrics.join(all_days.add_suffix("_all_days"), how="outer")
        on_shared = daily[_on_days(daily, shared)]
        metrics = metrics.join(
            on_shared.groupby(PARTICIPANT)[available].sum(min_count=1)
        )
        shared_days = shared[PARTICIPANT].value_counts().reindex(metrics.index)
        for name in available:
            metrics[f"{name}_per_day"] = metrics[name] / shared_days.to_numpy()
    if not extract.age_years.empty:
        metrics = metrics.join(extract.age_years.rename("age_years"))
    return metrics.rename_axis(PARTICIPANT)


def _coverage(extract: Extract, side: str) -> pd.DataFrame:
    glucose = extract.glucose
    grouped = glucose.groupby(PARTICIPANT)[DATETIME]
    return pd.DataFrame(
        {
            f"{side}_first_reading": grouped.min(),
            f"{side}_last_reading": grouped.max(),
            f"{side}_days": _glucose_days(extract)[PARTICIPANT].value_counts(),
        }
    )


def compare_extracts(ours: Extract, reference: Extract) -> Comparison:
    """Compare two extracts participant by participant.

    Args:
        ours: The GlucoFoundry side, from :func:`extract_from_processed`.
        reference: The BabelBetes side, from :func:`extract_from_reference`.

    Returns:
        The participants table and the long metrics table. Metrics are on the
        shared days unless their name ends in ``_all_days`` (``days`` also
        counts each side's own days). A participant on one side only has NaN
        for the other side, and a difference only where both sides have a
        value.
    """
    shared = _glucose_days(ours).merge(
        _glucose_days(reference), on=[PARTICIPANT, DAY], how="inner"
    )

    participants = _coverage(ours, "ours").join(
        _coverage(reference, "reference"), how="outer"
    )
    for position, side in enumerate(("ours", "reference")):
        present = participants[f"{side}_days"].notna()
        participants[f"{side}_days"] = (
            participants[f"{side}_days"].fillna(0).astype(int)
        )
        participants.insert(position, f"in_{side}", present)
    participants["shared_days"] = (
        shared[PARTICIPANT]
        .value_counts()
        .reindex(participants.index)
        .fillna(0)
        .astype(int)
        .to_numpy()
    )
    participants = participants.rename_axis(PARTICIPANT).reset_index()

    ours_metrics = _side_metrics(ours, shared)
    reference_metrics = _side_metrics(reference, shared)
    order = list(dict.fromkeys([*ours_metrics.columns, *reference_metrics.columns]))
    index = ours_metrics.index.union(reference_metrics.index)
    metrics = pd.DataFrame(
        {
            "ours": ours_metrics.reindex(index=index, columns=order).stack(
                future_stack=True
            ),
            "reference": reference_metrics.reindex(index=index, columns=order).stack(
                future_stack=True
            ),
        }
    )
    metrics["difference"] = metrics["ours"] - metrics["reference"]
    metrics = metrics.rename_axis([PARTICIPANT, "metric"]).reset_index()
    return Comparison(participants=participants, metrics=metrics)


def summarize(comparison: Comparison) -> pd.DataFrame:
    """Reduce a comparison to one row per metric for the whole dataset.

    Returns:
        A table with, per metric: ``aggregate`` (``sum`` for counts and
        amounts, ``median`` for everything else), the ``ours`` and
        ``reference`` figures, ``difference`` and ``difference_pct`` (of the
        reference figure), the number of ``participants`` with a value on both
        sides, and over those the median, 5th and 95th percentile of the
        per-participant difference and the participant with the largest
        absolute difference.

        The two figures cover the participants with a value on both sides, so
        that they describe the same people. There are two exceptions, where
        each figure covers every participant its own side has: the coverage
        metrics (``days`` and names ending in ``_all_days``), and a metric only
        one side provides.
    """
    rows = []
    for metric, group in comparison.metrics.groupby("metric", sort=False):
        additive = metric in ADDITIVE_METRICS
        both = group.dropna(subset=["difference"])
        coverage = metric == "days" or str(metric).endswith("_all_days")
        compared = group if coverage or both.empty else both
        if additive:
            ours = compared["ours"].sum(min_count=1)
            reference = compared["reference"].sum(min_count=1)
        else:
            ours = compared["ours"].median()
            reference = compared["reference"].median()
        difference = ours - reference
        row = {
            "metric": metric,
            "aggregate": "sum" if additive else "median",
            "ours": ours,
            "reference": reference,
            "difference": difference,
            "difference_pct": difference / reference * 100 if reference else np.nan,
            "participants": len(both),
            "participant_difference_median": np.nan,
            "participant_difference_p05": np.nan,
            "participant_difference_p95": np.nan,
            "largest_difference": np.nan,
            "largest_difference_participant": None,
        }
        if not both.empty:
            values = both["difference"].to_numpy(dtype=float)
            largest = int(np.abs(values).argmax())
            row.update(
                participant_difference_median=float(np.median(values)),
                participant_difference_p05=float(np.quantile(values, 0.05)),
                participant_difference_p95=float(np.quantile(values, 0.95)),
                largest_difference=float(values[largest]),
                largest_difference_participant=both[PARTICIPANT].iloc[largest],
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _format_number(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, str):
        return value
    number = float(value)  # type: ignore[arg-type]
    return f"{number:,.0f}" if number.is_integer() else f"{number:,.3f}"


def format_report(comparison: Comparison, summary: pd.DataFrame) -> str:
    """Render the participant counts and the summary table as Markdown."""
    participants = comparison.participants
    in_ours = participants["in_ours"]
    in_reference = participants["in_reference"]
    lines = [
        "| Participants | Count |",
        "| --- | --- |",
        f"| GlucoFoundry | {int(in_ours.sum())} |",
        f"| BabelBetes | {int(in_reference.sum())} |",
        f"| Both | {int((in_ours & in_reference).sum())} |",
        f"| GlucoFoundry only | {int((in_ours & ~in_reference).sum())} |",
        f"| BabelBetes only | {int((~in_ours & in_reference).sum())} |",
        f"| Shared days | {int(participants['shared_days'].sum())} |",
        "",
    ]
    columns = list(summary.columns)
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in summary.itertuples(index=False):
        lines.append("| " + " | ".join(_format_number(value) for value in row) + " |")
    return "\n".join(lines)
