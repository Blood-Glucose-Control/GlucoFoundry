# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Made-up files shaped like the ShanghaiT1DM and ShanghaiT2DM archive.

Shared by the tests of the two loaders and of the parsing they have in common.
Every value is invented; only the headers and the layout follow the source.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from src.data.diabetes_datasets.shanghai_archive.tables import Cohort

# The top folder of data.zip as a tool that can't decode its Chinese name shows it
GARBLED_TOP_FOLDER = "2022.11╫╙▒φ▓╣│Σ"

DATE, CGM, DIET, INJECTION, BOLUS, BASAL, INFUSION = (
    "Date",
    "CGM (mg / dl)",
    "Dietary intake",
    "Insulin dose - s.c.",
    "CSII - bolus insulin (Novolin R, IU)",
    "CSII - basal insulin (Novolin R, IU / H)",
    "Insulin dose - i.v.",
)
PERIOD_HEADERS = (
    DATE,
    CGM,
    "CBG (mg / dl)",
    "Blood Ketone (mmol / L)",
    DIET,
    "饮食",
    INJECTION,
    "Non-insulin hypoglycemic agents",
    BOLUS,
    BASAL,
    INFUSION,
)


def period_table(
    start: str,
    glucose: Sequence[float | None],
    cells: Mapping[str, Mapping[int, object]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """One period table: a reading every 15 minutes from ``start``.

    Args:
        start: Time of the first reading.
        glucose: Sensor glucose in mg/dL, one per row.
        cells: Other cells to fill, as ``{header: {row number: value}}``.
        headers: Headers to rename, as ``{usual header: header to write}``.
    """
    table = pd.DataFrame(
        {header: None for header in PERIOD_HEADERS},
        index=range(len(glucose)),
        dtype=object,
    )
    table[DATE] = pd.date_range(start, periods=len(glucose), freq="15min")
    table[CGM] = pd.Series(glucose, dtype=float)
    for header, by_row in (cells or {}).items():
        for row, value in by_row.items():
            table.at[row, header] = value
    return table.rename(columns=dict(headers or {}))


def summary_row(cohort: Cohort, **given: object) -> dict[str, object]:
    """One row of a summary sheet; ``given`` overrides a column by header."""
    return {
        "Gender (Female=1, Male=2)": 1,
        "Age (years)": 61,
        "Height (m)": 1.62,
        "Weight (kg)": 64.3,
        "BMI (kg/m2)": 24.5,
        "Smoking History (pack year)": 0.0,
        "Alcohol Drinking History (drinker/non-drinker)": "non-drinker",
        "Type of Diabetes": cohort.source_label,
        "Duration of Diabetes  (years)": 9.0,
        "Hypoglycemic Agents": "metformin",
        "Fasting Plasma Glucose (mg/dl)": 151.2,
        # 8.2 % as the source stores it: 10.93 * 8.2 - 23.5
        "HbA1c (mmol/mol)": 66.126,
        "Glycated Albumin (%)": "/",
        "Hypoglycemia (yes/no)": "no",
        **given,
    }


def write_archive(
    raw: Path,
    cohort: Cohort,
    periods: Mapping[str, pd.DataFrame],
    summaries: Mapping[str, Mapping[str, object]] | None = None,
    top_folder: str | None = GARBLED_TOP_FOLDER,
) -> Path:
    """Write period tables and their summary sheet as the unzipped archive.

    Args:
        raw: The loader's ``raw/`` folder.
        cohort: Which cohort's folder and summary sheet to write.
        periods: Tables by file name, for example ``2901_0_20190203.xls``. A
            ``.xls`` name still gets the newer format: no package here writes
            the old one, and pandas reads a workbook by its content.
        summaries: Summary columns to override, by period name (no extension).
        top_folder: Folder the archive unzips into; ``None`` for none.

    Returns:
        The folder that holds the cohort's folder and summary sheet.
    """
    root = raw / top_folder if top_folder else raw
    folder = root / cohort.folder
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for filename, table in periods.items():
        written = folder / f"{filename}.as-written.xlsx"
        table.to_excel(written, index=False)
        written.rename(folder / filename)
        name = Path(filename).stem
        given = dict((summaries or {}).get(name, {}))
        rows.append({"Patient Number": name, **summary_row(cohort, **given)})
    pd.DataFrame(rows).to_excel(root / cohort.summary_file, index=False)
    return root
