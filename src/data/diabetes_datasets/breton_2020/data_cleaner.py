# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the Breton 2020 dataset (DCLP5, Jaeb Center).

``TABLES`` lists the raw files that are read, from the Jaeb public dataset
"DCLP5", release 2022-01-20.

Steps for each participant:

1. Glucose comes from the pump's own CGM log where it has readings, so that it
   shares a clock with the insulin, and from Dexcom Clarity elsewhere.
2. Basal rate and boluses come from the pump log. Where the pump is not worn
   they are unknown and stay missing.
3. The preprocessing pipeline adds insulin on board, which is blanked where part
   of the action window is unknown.
4. Attributes, study period and insulin modality are added per row.

Reading the pump tables whose names end in ``_b``, with the corrected time where
they have one, follows BabelBetes (https://github.com/nudgebg/babelbetes, MIT);
see ``NOTICE``. No BabelBetes code is copied.
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id
from ..jaeb_tandem import (
    blank_unknown_on_board,
    bmi_from_weight_and_height,
    hold_from_visits,
    mean_rate_on_grid,
    nearest_step,
    parse_jaeb_datetime,
    pump_cgm_mg_dl,
    pump_is_worn,
    wear_periods,
)

DATASET_NAME = "breton_2020"
INTERVAL_MINS = 5
CGM_DEVICE = "Dexcom G6"

#: Table name used here -> (file under ``raw/``, columns read from it).
#: ``DCLP5TandemCGMDATAGXB_b.txt`` holds the rows of ``TandemCGMDATAGXB.txt``
#: that Jaeb found usable, with corrected times, so only the first is read.
TABLES: dict[str, tuple[str, list[str]]] = {
    "roster": (
        "PtRoster.txt",
        [
            "PtID",
            "EnrollDt",
            "RandDt",
            "Phase2StartDt",
            "trtGroup",
            "AgeAtEnrollment",
        ],
    ),
    "screening": (
        "DiabScreening.txt",
        [
            "PtID",
            "Gender",
            "Ethnicity",
            "Race",
            "DiagDt",
            "DiagAge",
            "InsModPump",
            "InsModInjections",
        ],
    ),
    "exam": (
        "DiabPhysExam.txt",
        ["PtID", "Visit", "Weight", "WeightUnits", "Height", "HeightUnits"],
    ),
    "visits": ("VisitInfo.txt", ["PtID", "Visit", "VisitDt"]),
    "lab": ("SampleResults.txt", ["PtID", "Visit", "ResultName", "Value"]),
    "clarity": (
        "DexcomClarityCGM.txt",
        ["PtID", "DataDtTm", "CGM", "DataDtTm_adj"],
    ),
    "other_cgm": ("OtherCGM.txt", ["PtID", "DataDtTm", "CGM"]),
    "pump_cgm": (
        "DCLP5TandemCGMDATAGXB_b.txt",
        ["PtID", "DataDtTm", "CGMValue", "HighLowIndicator", "DataDtTm_adjusted"],
    ),
    "basal": (
        "DCLP5TandemBASALRATECHG_b.txt",
        ["PtID", "DataDtTm", "CommandedBasalRate", "DataDtTm_adjusted"],
    ),
    "bolus": (
        "DCLP5TandemBolus_Completed_Combined_b.txt",
        ["PtID", "DataDtTm", "BolusAmount", "BolusType", "DataDtTm_adjusted"],
    ),
}
PUMP_TABLES = ("pump_cgm", "basal", "bolus")
#: Every table but the pump's writes dates and times like this
ISO_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_DATE_COLUMNS = ("EnrollDt", "RandDt", "Phase2StartDt", "DiagDt", "VisitDt")
#: The device's time, and the time corrected by Jaeb where that was wrong
_DEVICE_TIME = "DataDtTm"
_CORRECTED_TIMES = ("DataDtTm_adj", "DataDtTm_adjusted")

CLOSED_LOOP_GROUP = "CLC"
CONTROL_GROUP = "SC"

# Clarity stores readings outside the sensor's 40-400 mg/dL range as these codes.
# The "other" CGM table stores them as 40 and 400: 1,272 readings are exactly 400
# and 23 are 399.
CLARITY_OUT_OF_RANGE = (39, 401)
OTHER_CGM_OUT_OF_RANGE = (40, 400)
#: On some days the clock of their "other" CGM table is a day off from the pump
#: or Clarity, and the table has no corrected time
OTHER_CGM_WRONG_CLOCK = (41, 69, 70)
#: The clocks of the pump, Clarity and the "other" table are at most 9 minutes
#: apart in every week that can be compared. Readings from two of them that are
#: this close may be one reading.
SAME_READING = timedelta(minutes=10)

STANDARD = "Standard"
EXTENDED = "Extended"

#: A day without a CGM reading or a bolus on the pump means it is not worn: no
#: child with type 1 diabetes goes a day without either
MAX_UNWORN = timedelta(hours=24)

#: Name of a visit in the laboratory table -> its name in ``VisitInfo.txt``
LAB_VISITS = {"Baseline": "Randomization", "16 Week": "16-Week", "28 Week": "28-Week"}
#: Lab results and measurements from these visits describe the baseline, so they
#: also apply to the days of the record before the visit
BASELINE_VISITS = ("Screening", "Randomization")

PERIOD = "period"
PERIOD_BASELINE = "1. Baseline"
PERIOD_TRIAL = "2. Post Randomization"
PERIOD_EXTENSION = "3. Extension"


# ==================== Reading ====================
def _read_table(raw_path: Path, name: str) -> pd.DataFrame:
    """Read the named columns of one pipe-separated table, with parsed dates.

    Device records get one time column, ``DeviceDtTm``: the corrected time where
    there is one, else the device's own.
    """
    filename, columns = TABLES[name]
    path = raw_path / filename
    present = pd.read_csv(path, sep="|", nrows=0).columns
    missing = [column for column in columns if column not in present]
    if missing:
        raise ValueError(
            f"{filename} lacks the column(s) {missing}. The loader was written for "
            "the DCLP5 release of 2022-01-20; see the README."
        )
    table = pd.read_csv(path, sep="|", usecols=columns, low_memory=False)

    times = (*_DATE_COLUMNS, _DEVICE_TIME, *_CORRECTED_TIMES)
    for column in table.columns.intersection(times):
        written = pd.Series(table[column])
        table[column] = (
            parse_jaeb_datetime(written)
            if name in PUMP_TABLES
            else pd.to_datetime(written, format=ISO_DATETIME_FORMAT)
        )
    if _DEVICE_TIME in table:
        for column in table.columns.intersection(_CORRECTED_TIMES):
            table[_DEVICE_TIME] = table.pop(column).fillna(table[_DEVICE_TIME])
        table = table.rename(columns={_DEVICE_TIME: "DeviceDtTm"})
    return table


def load_raw_tables(raw_path: Path) -> dict[str, pd.DataFrame]:
    """Read every table in ``TABLES``, without the rows that can't be used.

    Everyone in the roster was randomised, and the paper analysed all of them.
    Two kinds of device records are left out:

    - what a closed-loop participant's pump logged before they enrolled. They
      got the study pump after that, so the records are not theirs. Control
      participants who already had a t:slim X2 kept their own.
    - the "other" CGM table of the participants for whom its clock is wrong.
    """
    tables = {name: _read_table(raw_path, name) for name in TABLES}
    roster = tables["roster"]
    unknown = set(roster["trtGroup"]) - {CLOSED_LOOP_GROUP, CONTROL_GROUP}
    if unknown:
        raise ValueError(f"Unknown trtGroup: {sorted(map(str, unknown))}")

    # A comparison with a missing date is false
    is_closed_loop = roster["trtGroup"] == CLOSED_LOOP_GROUP
    pump_from = pd.Series(roster["EnrollDt"].where(is_closed_loop))
    pump_from.index = pd.Index(roster["PtID"])
    for name in PUMP_TABLES:
        table = tables[name]
        too_early = table["DeviceDtTm"] < pump_from.reindex(table["PtID"]).to_numpy()
        tables[name] = pd.DataFrame(table[~too_early])
    other = tables["other_cgm"]
    tables["other_cgm"] = pd.DataFrame(
        other[~other["PtID"].isin(OTHER_CGM_WRONG_CLOCK)]
    )
    return tables


def split_by_participant(
    tables: dict[str, pd.DataFrame],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Split the tables into one set per patient ID, in the order of the source IDs.

    A participant without rows in a table gets an empty frame.
    """
    grouped = {
        name: dict(list(table.groupby("PtID"))) for name, table in tables.items()
    }
    return {
        format_patient_id(DATASET_NAME, str(number)): {
            name: pd.DataFrame(grouped[name].get(number, table.iloc[:0]))
            for name, table in tables.items()
        }
        for number in sorted(tables["roster"]["PtID"])
    }


def _steps(times: "pd.Series | pd.DatetimeIndex") -> pd.DatetimeIndex:
    """The grid step of each time. Half-way times go up, so none are paired up."""
    return nearest_step(times, INTERVAL_MINS, ties="up")


# ==================== Glucose ====================
def glucose_on_grid(
    tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex
) -> pd.Series:
    """Glucose (mmol/L) per grid step, averaged over the readings in the step.

    The pump's own CGM log comes first, then Clarity, then the "other" CGM table.
    A reading from a later source counts only if no earlier source has one within
    ``SAME_READING`` of it. A reading that its source marks as out of range stays
    missing and is not filled from another source.
    """
    pump, clarity, other = (
        tables[name] for name in ("pump_cgm", "clarity", "other_cgm")
    )
    readings = (
        (
            pump,
            pump_cgm_mg_dl(
                pd.Series(pump["CGMValue"]), pd.Series(pump["HighLowIndicator"])
            ),
        ),
        (clarity, clarity["CGM"].mask(clarity["CGM"].isin(CLARITY_OUT_OF_RANGE))),
        (other, other["CGM"].mask(other["CGM"].isin(OTHER_CGM_OUT_OF_RANGE))),
    )
    covered = pd.DatetimeIndex([], dtype="datetime64[ns]")
    used: list[pd.Series] = []
    for table, mg_dl in readings:
        times = pd.DatetimeIndex(table["DeviceDtTm"]).as_unit("ns")
        nearby = covered.get_indexer(times, method="nearest", tolerance=SAME_READING)
        is_new = nearby == -1
        values = pd.Series(mg_dl.to_numpy(dtype=float), index=times)
        used.append(pd.Series(values[is_new]))
        covered = covered.append(times[is_new]).unique().sort_values()
    mg_dl = pd.concat(used)
    per_step = pd.Series(mg_dl.groupby(_steps(pd.DatetimeIndex(mg_dl.index))).mean())
    return mg_dl_to_mmol_l(per_step.reindex(grid))


# ==================== Insulin ====================
def basal_while_worn(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The basal rates that apply while the pump is worn, stretch by stretch.

    The pump logs a rate when it changes, so a rate holds until the next record,
    but only as long as the pump is worn. Each stretch starts with the rate in
    effect at that moment, if it was logged within ``MAX_UNWORN`` before it, and
    ends with a missing rate, which is how ``mean_rate_on_grid`` knows.

    Returns:
        Columns ``DeviceDtTm`` and ``CommandedBasalRate``. Of rows with the same
        time, the last counts.
    """
    columns = ["DeviceDtTm", "CommandedBasalRate"]
    basal = pd.DataFrame(tables["basal"][columns])
    basal = basal.sort_values(by="DeviceDtTm", kind="stable")
    signs = pd.DatetimeIndex(
        pd.concat([tables["pump_cgm"]["DeviceDtTm"], tables["bolus"]["DeviceDtTm"]])
    )
    starts, ends = wear_periods(signs, MAX_UNWORN)
    at_start = pd.merge_asof(
        pd.DataFrame({"DeviceDtTm": starts}),
        basal,
        on="DeviceDtTm",
        tolerance=MAX_UNWORN,
    )
    worn = pump_is_worn(pd.DatetimeIndex(basal["DeviceDtTm"]), signs, MAX_UNWORN)
    at_end = pd.DataFrame({"DeviceDtTm": ends, "CommandedBasalRate": np.nan})
    return pd.concat([at_start, pd.DataFrame(basal[worn]), at_end], ignore_index=True)


def _units_per_step(bolus: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.Series:
    """Units per grid step; ``NaN`` in a step without a bolus."""
    units = pd.Series(
        bolus["BolusAmount"].to_numpy(dtype=float),
        index=_steps(pd.Series(bolus["DeviceDtTm"])),
    )
    return pd.Series(units.groupby(level=0).sum()).reindex(grid)


def insulin_on_grid(
    basal: pd.DataFrame, bolus: pd.DataFrame, grid: pd.DatetimeIndex
) -> pd.DataFrame:
    """Basal rate and insulin per grid step.

    A step without a basal rate is one where no pump data exists. What was given
    there is unknown, so its columns are missing instead of zero, except for a
    bolus the pump did log.

    The table has no duration for an extended bolus. All of it is placed at the
    time in the file, which is when the pump completed it.

    Raises:
        ValueError: If ``BolusType`` has a value other than "Standard" and
            "Extended".
    """
    unknown = set(bolus["BolusType"].dropna()) - {STANDARD, EXTENDED}
    if unknown:
        raise ValueError(f"Unknown BolusType: {sorted(unknown)}")
    rate = mean_rate_on_grid(
        grid,
        pd.DatetimeIndex(basal["DeviceDtTm"]),
        basal["CommandedBasalRate"].to_numpy(),
        freq_mins=INTERVAL_MINS,
    )
    extended = pd.DataFrame(bolus[bolus["BolusType"] == EXTENDED])
    recorded = {
        ColumnNames.BOLUS.value: _units_per_step(bolus, grid),
        ColumnNames.EXTENDED_BOLUS.value: _units_per_step(extended, grid),
    }
    out = pd.DataFrame({ColumnNames.RATE.value: rate})
    for name, units in recorded.items():
        out[name] = units.mask(units.isna() & rate.notna(), 0.0)
    out[ColumnNames.DOSE_UNITS.value] = (
        out[ColumnNames.BOLUS.value] + rate * INTERVAL_MINS / 60
    )
    return out


# ==================== Attributes ====================
def static_attributes(tables: dict[str, pd.DataFrame]) -> dict[str, object]:
    """The attributes with one value for the whole record.

    Everyone has type 1 diabetes, by the trial's inclusion criteria.
    """
    roster, screening = tables["roster"].iloc[0], tables["screening"].iloc[0]
    since_diagnosis = roster["EnrollDt"] - screening["DiagDt"]
    return {
        "age_years": float(roster["AgeAtEnrollment"]),
        "sex": screening["Gender"],
        "ethnicity": f"{screening['Race']}, {screening['Ethnicity']}",
        "diabetes_type": "t1d",
        "age_at_diagnosis": float(screening["DiagAge"]),
        "diabetes_duration_years": since_diagnosis / pd.Timedelta(days=365.25),
        "device": CGM_DEVICE,
    }


def hba1c_on_grid(
    tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex
) -> np.ndarray:
    """Most recent central-laboratory HbA1c (%).

    The table repeats most results two or three times, always with one value.
    """
    lab = tables["lab"]
    hba1c = pd.DataFrame(lab[lab["ResultName"] == "GLYHB"])
    unknown = set(hba1c["Visit"]) - set(LAB_VISITS)
    if unknown:
        raise ValueError(f"Unknown laboratory visit: {sorted(unknown)}")
    return hold_from_visits(
        pd.DataFrame(
            {
                "Visit": hba1c["Visit"].replace(LAB_VISITS),
                "value": pd.to_numeric(hba1c["Value"]),
            }
        ),
        tables["visits"],
        grid,
        BASELINE_VISITS,
    )


def bmi_on_grid(tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex) -> np.ndarray:
    """Most recent body-mass index (kg/m²), from the weight and height at visits."""
    exams = tables["exam"]
    value = bmi_from_weight_and_height(
        *(
            pd.Series(exams[column])
            for column in ("Weight", "WeightUnits", "Height", "HeightUnits")
        )
    )
    return hold_from_visits(
        exams.assign(value=value), tables["visits"], grid, BASELINE_VISITS
    )


def period_on_grid(roster: pd.DataFrame, grid: pd.DatetimeIndex) -> np.ndarray:
    """Study period: before randomisation, the 16-week trial, or the extension.

    Someone without an extension date did not take part in it.
    """
    dates = roster.iloc[0]
    # A comparison with a missing date is false
    return np.select(
        [grid < dates["RandDt"], grid >= dates["Phase2StartDt"]],
        [PERIOD_BASELINE, PERIOD_EXTENSION],
        PERIOD_TRIAL,
    )


def insulin_modality_on_grid(
    tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex, pump_in_use: np.ndarray
) -> np.ndarray:
    """Insulin modality: the one reported at screening until a study pump takes over.

    Someone on injections got a pump without closed loop for the run-in, so they
    are on ``pump`` from its first use. The closed-loop system starts with the
    first use of a pump on or after the day of randomisation (closed-loop group)
    or the day the extension starts (control group). From then on it is
    ``closed_loop``, except that it is ``unknown`` where the pump is not used for
    more than a day, and after its last use.
    """
    roster, reported = tables["roster"].iloc[0], tables["screening"].iloc[0]
    has_pump = reported["InsModPump"] == 1
    if has_pump == (reported["InsModInjections"] == 1):
        raise ValueError(
            f"Participant {reported['PtID']} reported both or neither of pump and "
            "injections at screening"
        )
    modality = np.full(len(grid), "pump" if has_pump else "MDI", dtype=object)
    used = grid[pump_in_use]
    if len(used):
        modality[grid >= used[0]] = "pump"
    is_control = roster["trtGroup"] == CONTROL_GROUP
    system_from = roster["Phase2StartDt" if is_control else "RandDt"]
    on_system = pd.DatetimeIndex(used[used >= system_from])
    if len(on_system):
        modality[grid >= on_system[0]] = "unknown"
        modality[pump_is_worn(grid, on_system, MAX_UNWORN)] = "closed_loop"
    return modality


# ==================== One participant ====================
def _grid_for(tables: dict[str, pd.DataFrame], basal: pd.DataFrame) -> pd.DatetimeIndex:
    """The regular grid from the participant's first record to the last."""
    records = (
        *(tables[n] for n in ("clarity", "other_cgm", "pump_cgm", "bolus")),
        basal,
    )
    times = pd.concat([pd.Series(table["DeviceDtTm"]) for table in records])
    steps = _steps(times)
    return pd.date_range(
        steps.min(),
        steps.max(),
        freq=f"{INTERVAL_MINS}min",
        name=ColumnNames.DATETIME.value,
    )


def process_participant(
    tables: dict[str, pd.DataFrame], patient_id: str
) -> pd.DataFrame:
    """Build one participant's processed frame from their raw rows."""
    basal = basal_while_worn(tables)
    grid = _grid_for(tables, basal)
    insulin = insulin_on_grid(basal, tables["bolus"], grid)
    in_use = insulin[ColumnNames.RATE.value].notna().to_numpy()

    # The dose already includes basal delivery, so the pipeline gets no ``rate``
    # to roll over
    model_inputs = pd.DataFrame(
        {
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: glucose_on_grid(tables, grid),
            ColumnNames.DOSE_UNITS.value: insulin[ColumnNames.DOSE_UNITS.value],
        },
        index=grid,
    )
    processed = preprocessing_pipeline(
        patient_id, model_inputs, use_aggregation=True, freq_mins=INTERVAL_MINS
    )

    # The pipeline turns unknown amounts into zeros and rounds doses to 0.01 U,
    # which is too coarse for five minutes of basal insulin. Put the values back.
    processed = processed.assign(**{name: insulin[name] for name in insulin.columns})
    processed = blank_unknown_on_board(processed, in_use, INTERVAL_MINS)

    return processed.assign(
        **{PERIOD: period_on_grid(tables["roster"], grid)},
        **static_attributes(tables),
        insulin_modality=insulin_modality_on_grid(tables, grid, in_use),
        hba1c_pct=hba1c_on_grid(tables, grid),
        bmi=bmi_on_grid(tables, grid),
    )
