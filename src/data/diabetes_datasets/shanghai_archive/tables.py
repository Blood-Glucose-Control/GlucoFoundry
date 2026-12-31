# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Parsing shared by the ShanghaiT1DM and ShanghaiT2DM loaders.

Zhao et al. 2023 (Sci Data 10, 35) released both cohorts in one archive:

- ``Shanghai_T1DM/`` and ``Shanghai_T2DM/``: one Excel table per recording
  period, named ``<patient>_<period>_<date>``. A patient can have up to three
- ``Shanghai_T1DM_Summary.xlsx`` and ``Shanghai_T2DM_Summary.xlsx``: one row
  per period table, with the patient's characteristics at that visit

Each loader passes its own ``Cohort`` and gets only that cohort back. The
loader READMEs say what is read from the tables and what is left.
"""

import re
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id

INTERVAL_MINS = 15
CGM_DEVICE = "FreeStyle Libre H"

# The file-name date is not always the first day of the table, so it is not read
_PERIOD_FILE = re.compile(r"(?P<patient>\d+)_(?P<period>\d+)_\d{8}\.xlsx?")

# The only unit a glucose header may name. Two tables name none ("CGM")
_CGM_HEADERS = frozenset({"cgm (mg / dl)", "cgm"})
# The sensor reports 2.2-27.8 mmol/L. A table in mmol/L would stay below this
_MIN_PLAUSIBLE_MAX_MG_DL = 30.0

# Text the pump bolus column holds in place of a number. Neither is a dose: a
# note that the pump was suspended, and a tablet entered in the wrong column
_NOT_A_PUMP_BOLUS = frozenset(
    {"temporarily suspend insulin delivery", "acarbose 50 mg"}
)

#: Injected insulins loaded into ``dose_units``: short- and rapid-acting
BOLUS_INSULINS = frozenset(
    {"novolin r", "humulin r", "gansulin r", "insulin aspart", "insulin glulisine"}
)
#: Injected insulins that are not loaded: long-acting, then premixed. One
#: ``dose_units`` column can't tell them from a bolus (see the loader READMEs)
OTHER_INSULINS = frozenset(
    {
        "insulin glargine",
        "insulin glarigine",  # as misspelt in six cells
        "insulin detemir",
        "insulin degludec",
        "novolin 30r",
        "novolin 50r",
        "gansulin 40r",
        "humulin 70/30",
        "insulin aspart 70/30",
        "scilin m30",
    }
)
# "Novolin R, 6 IU", "Humulin 70/30  22 IU", or several joined by "," or ";"
_INJECTION = re.compile(
    r"\s*(?P<name>.+?),?\s+(?P<dose>\d+(?:\.\d+)?)\s*IU\s*(?:[,;]|$)", re.IGNORECASE
)

_SEX_CODES = {1: "F", 2: "M"}  # "Gender (Female=1, Male=2)"
_MISSING_LAB = "/"

#: Fields that hold for the patient; the other fields are as of one period
STATIC_FIELDS = ("sex", "diabetes_type")
# Unknown between periods: nothing was recorded there
_INSULIN_COLUMNS = (
    ColumnNames.DOSE_UNITS.value,
    ColumnNames.IOB.value,
    ColumnNames.INSULIN_AVAILABILITY.value,
)


@dataclass(frozen=True)
class Cohort:
    """One of the two cohorts in the archive.

    Attributes:
        dataset_name: Registry name of the loader; it selects the patient-ID prefix.
        folder: Folder of period tables, for example ``Shanghai_T2DM``.
        summary_file: Summary workbook that sits beside ``folder``.
        source_label: The cohort's value in the summary's "Type of Diabetes".
        diabetes_type: Canonical ``diabetes_type`` for every patient.
    """

    dataset_name: str
    folder: str
    summary_file: str
    source_label: str
    diabetes_type: str


@dataclass(frozen=True)
class RawPeriod:
    """One recording period: its table and its row of the summary sheet."""

    name: str
    table: pd.DataFrame
    summary: pd.Series


def _squash(text: object) -> str:
    """Lower-case ``text`` with every run of whitespace as one space."""
    return re.sub(r"\s+", " ", str(text).replace("\xa0", " ")).strip().lower()


def _column(table: pd.DataFrame, prefix: str, origin: str) -> Hashable:
    """The one column of ``table`` whose header starts with ``prefix``."""
    matches = [c for c in table.columns if _squash(c).startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(
            f"{origin}: expected one column starting with {prefix!r}, found "
            f"{matches}. This is not the archive the loader was written for; "
            "see the README."
        )
    return matches[0]


def _number(value: object, origin: str, what: str) -> float:
    """``value`` as a float; text or an empty cell is an error."""
    if isinstance(value, (int, float, np.integer, np.floating)) and pd.notna(value):
        return float(value)
    raise ValueError(f"{origin}: can't read {what} {value!r}")


def find_archive_root(raw_path: Path, cohort: Cohort) -> Path:
    """Find the extracted folder under ``raw_path`` that holds the cohort.

    The archive's top folder has a Chinese name that many unzip tools garble,
    and a later upload has no top folder, so the search goes by content: the
    folder that holds both ``cohort.folder`` and ``cohort.summary_file``.

    Raises:
        FileNotFoundError: If there is no such folder.
        ValueError: If there is more than one.
    """
    roots = sorted(
        folder.parent
        for folder in raw_path.rglob(cohort.folder)
        if folder.is_dir() and (folder.parent / cohort.summary_file).is_file()
    )
    if not roots:
        raise FileNotFoundError(
            f"No folder under {raw_path} holds both '{cohort.folder}/' and "
            f"'{cohort.summary_file}'. Download data.zip and unzip it there; the "
            f"{cohort.dataset_name} README has the steps."
        )
    if len(roots) > 1:
        raise ValueError(
            f"More than one copy of '{cohort.folder}/' under {raw_path}: "
            f"{[str(root) for root in roots]}. Keep one."
        )
    return roots[0]


def read_summary(root: Path, cohort: Cohort) -> pd.DataFrame:
    """Read the cohort's summary sheet, indexed by period-table name."""
    origin = cohort.summary_file
    summary = pd.read_excel(root / cohort.summary_file)
    key = _column(summary, "patient number", origin)
    summary.index = pd.Index(summary[key].astype(str).str.strip())
    if summary.index.has_duplicates:
        raise ValueError(f"{origin} lists a period table more than once")
    labels = set(summary[_column(summary, "type of diabetes", origin)])
    if labels != {cohort.source_label}:
        raise ValueError(
            f"{origin}: 'Type of Diabetes' is {sorted(map(str, labels))}, "
            f"expected only '{cohort.source_label}'"
        )
    return summary


def load_raw_periods(raw_path: Path, cohort: Cohort) -> dict[str, list[RawPeriod]]:
    """Read every period table of the cohort, grouped by patient ID.

    A table without a summary row, or a summary row without a table, is an
    error: the two are released together.
    """
    root = find_archive_root(raw_path, cohort)
    summary = read_summary(root, cohort)
    # Skips what Office and macOS leave behind ("~$...", "._...", ".DS_Store")
    files = {
        path.stem: path
        for path in sorted((root / cohort.folder).iterdir())
        if _PERIOD_FILE.fullmatch(path.name)
    }
    if set(files) != set(summary.index):
        raise ValueError(
            f"{cohort.folder}/ and {cohort.summary_file} disagree. Tables without "
            f"a summary row: {sorted(set(files) - set(summary.index))}; summary "
            f"rows without a table: {sorted(set(summary.index) - set(files))}"
        )
    periods: dict[str, list[RawPeriod]] = {}
    for name, path in files.items():
        patient_id = format_patient_id(cohort.dataset_name, name.split("_")[0])
        period = RawPeriod(name, pd.read_excel(path), summary.loc[name])
        periods.setdefault(patient_id, []).append(period)
    return periods


def injected_bolus_units(cell: object, origin: str) -> float:
    """Units of short- or rapid-acting insulin in one "Insulin dose - s.c." cell.

    A cell names one or more insulins, each with a dose, for example
    ``"insulin detemir, 6 IU; Novolin R, 8 IU"`` (8.0). Long-acting and
    premixed insulins count as nothing.

    Raises:
        ValueError: If the cell does not parse, or names an unknown insulin.
    """
    text = re.sub(r"\s+", " ", str(cell).replace("\xa0", " ")).strip()
    units, parsed_to = 0.0, 0
    for injection in _INJECTION.finditer(text):
        name = injection["name"].lower()
        known = name in BOLUS_INSULINS or name in OTHER_INSULINS
        if injection.start() != parsed_to or not known:
            break
        if name in BOLUS_INSULINS:
            units += float(injection["dose"])
        parsed_to = injection.end()
    if parsed_to != len(text) or not text:
        raise ValueError(
            f"{origin}: can't read the injection {str(cell)!r}. Expected "
            "'<insulin>, <dose> IU' with an insulin the loader knows; see "
            "BOLUS_INSULINS and OTHER_INSULINS."
        )
    return units


def _pump_bolus_units(cell: object, origin: str) -> float:
    """Units in one "CSII - bolus insulin" cell; the known notes are no dose."""
    if isinstance(cell, str) and _squash(cell) in _NOT_A_PUMP_BOLUS:
        return 0.0
    return _number(cell, origin, "the pump bolus")


def clean_period(table: pd.DataFrame, patient_id: str, origin: str) -> pd.DataFrame:
    """Convert one period table to ``bg_mM``, ``dose_units`` and ``msg_type``.

    Rows keep the table's own times; the caller puts them on the 15-min grid.

    Raises:
        ValueError: If a column is missing, glucose is not in mg/dL, or a row
            that holds a value to load has no date.
    """
    date_col = _column(table, "date", origin)
    cgm_col = _column(table, "cgm", origin)
    diet_col = _column(table, "dietary intake", origin)
    injection_col = _column(table, "insulin dose - s.c.", origin)
    bolus_col = _column(table, "csii - bolus insulin", origin)

    if _squash(cgm_col) not in _CGM_HEADERS:
        raise ValueError(f"{origin}: glucose header {cgm_col!r} is not in mg/dL")
    glucose = table[cgm_col].astype(float)
    if not glucose.max() >= _MIN_PLAUSIBLE_MAX_MG_DL:
        raise ValueError(
            f"{origin}: no glucose above {_MIN_PLAUSIBLE_MAX_MG_DL:g}, so the "
            "values are not mg/dL"
        )

    pump = table[bolus_col].map(
        lambda cell: _pump_bolus_units(cell, origin), na_action="ignore"
    )
    injected = table[injection_col].map(
        lambda cell: injected_bolus_units(cell, origin), na_action="ignore"
    )
    # Missing where the row has neither; 0 where it has only an insulin not loaded
    dose = pump.astype(float).add(injected.astype(float), fill_value=0.0)
    is_meal = table[diet_col].notna() & (table[diet_col].astype(str).str.strip() != "")

    dated = table[date_col].notna()
    stray = ~dated & (glucose.notna() | dose.notna() | is_meal)
    if stray.any():
        raise ValueError(
            f"{origin}: {int(stray.sum())} row(s) hold glucose, insulin or a meal "
            "but no date"
        )
    cleaned = pd.DataFrame(
        {
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: mg_dl_to_mmol_l(glucose).to_numpy(),
            ColumnNames.DOSE_UNITS.value: dose.to_numpy(),
            ColumnNames.MSG_TYPE.value: np.where(is_meal, "ANNOUNCE_MEAL", ""),
        },
        index=pd.DatetimeIndex(table[date_col], name=ColumnNames.DATETIME.value),
    )
    return cleaned.loc[dated.to_numpy()].sort_index()


def period_demographics(summary: pd.Series, cohort: Cohort) -> dict[str, object]:
    """Canonical demographic fields from one period's row of the summary sheet.

    HbA1c is stored in mmol/mol, converted by the source from a percentage with
    ``10.93 * pct - 23.5``. This undoes that conversion.
    """
    origin = cohort.summary_file

    def cell(prefix: str) -> object:
        matches = [key for key in summary.index if _squash(key).startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(
                f"{origin}: expected one column starting with {prefix!r}, found "
                f"{matches}"
            )
        return summary[matches[0]]

    def number(prefix: str) -> float:
        return _number(cell(prefix), origin, prefix)

    sex_code = number("gender (female=1, male=2)")
    if sex_code not in _SEX_CODES:
        raise ValueError(f"{origin}: unknown gender code {sex_code!r}")
    hba1c = cell("hba1c (mmol/mol)")
    no_hba1c = isinstance(hba1c, str) and hba1c.strip() == _MISSING_LAB
    return {
        "sex": _SEX_CODES[int(sex_code)],
        "diabetes_type": cohort.diabetes_type,
        "age_years": number("age (years)"),
        "bmi": number("bmi (kg/m2)"),
        "diabetes_duration_years": number("duration of diabetes (years)"),
        "hba1c_pct": (
            np.nan if no_hba1c else (number("hba1c (mmol/mol)") + 23.5) / 10.93
        ),
        "device": CGM_DEVICE,
    }


def process_patient(
    patient_id: str, periods: list[RawPeriod], cohort: Cohort
) -> pd.DataFrame:
    """Join a patient's periods into one frame on a 15-min grid, with demographics.

    Periods are put in time order and kept as separate stretches of one frame:
    the rows between two periods hold nothing but ``patient_id``, the time
    features and the patient's static fields. Each period's rows carry that
    period's row of the summary sheet.

    Raises:
        ValueError: If two periods overlap, or disagree on a static field.
    """
    cleaned = sorted(
        (
            (clean_period(period.table, patient_id, period.name), period)
            for period in periods
        ),
        key=lambda pair: pair[0].index[0],
    )
    for (earlier, first), (later, second) in zip(cleaned, cleaned[1:]):
        if later.index[0] <= earlier.index[-1]:
            raise ValueError(f"Periods {first.name} and {second.name} overlap in time")

    processed = preprocessing_pipeline(
        patient_id,
        pd.concat([frame for frame, _ in cleaned]),
        use_aggregation=True,
        freq_mins=INTERVAL_MINS,
    )

    demographics = [
        period_demographics(period.summary, cohort) for _, period in cleaned
    ]
    for field in STATIC_FIELDS:
        values = {fields[field] for fields in demographics}
        if len(values) != 1:
            raise ValueError(f"{patient_id}: periods disagree on {field}: {values}")
        processed[field] = demographics[0][field]

    # Which period each grid row belongs to; -1 between periods
    step = f"{INTERVAL_MINS}min"
    period_of_row = pd.Series(-1, index=processed.index)
    for number, (frame, _) in enumerate(cleaned):
        first_mark, last_mark = frame.index[0].round(step), frame.index[-1].round(step)
        period_of_row.loc[first_mark:last_mark] = number
    between_periods = (period_of_row < 0).to_numpy()
    for field in demographics[0]:
        if field in STATIC_FIELDS:
            continue
        by_period = np.array([fields[field] for fields in demographics], dtype=object)
        values = pd.Series(by_period[period_of_row.to_numpy()], index=processed.index)
        values[between_periods] = None
        processed[field] = values if field == "device" else values.astype(float)

    processed.loc[between_periods, list(_INSULIN_COLUMNS)] = np.nan
    meal_col = ColumnNames.MSG_TYPE.value
    processed[meal_col] = processed[meal_col].fillna("")
    return processed
