# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Data cleaning utilities for the Wadwa 2023 dataset (PEDAP, Jaeb Center).

``TABLES`` lists the raw files that are read, from the Jaeb public dataset
"PEDAP", Release 5 (2025-05-12).

Steps for each randomised participant:

1. Glucose comes from the study pump's own CGM log while the pump is worn, so
   that it shares a clock with the insulin, and from Dexcom Clarity otherwise.
2. Basal rate, boluses and carbohydrates come from the study pump. Where the
   pump is not worn they are unknown and stay missing.
3. The preprocessing pipeline adds insulin and carbohydrates on board, which are
   blanked where part of the action window is unknown.
4. Attributes, study period and insulin modality are added per row.

The start of an extended bolus logged without an immediate part, and leaving
out boluses without a timestamp, follow BabelBetes
(https://github.com/nudgebg/babelbetes, MIT); see ``NOTICE``. No BabelBetes code
is copied.
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ....utils.unit import mg_dl_to_mmol_l
from ...models import ColumnNames
from ...physiological.carb_model.carb_model import CARB_ACTION_WINDOW_MIN
from ...physiological.insulin_model.insulin_model import INSULIN_ACTION_WINDOW_MIN
from ...physiological.kinetics import kernel_length
from ...preprocessing.pipeline import preprocessing_pipeline
from ...utils.patient_id import format_patient_id
from ..jaeb_tandem import (
    bmi_from_weight_and_height,
    has_full_history,
    nearest_step,
    parse_jaeb_datetime,
    pump_cgm_mg_dl,
    pump_is_worn,
    rate_on_grid,
    spread_over_steps,
    values_in_effect,
)

DATASET_NAME = "wadwa_2023"
INTERVAL_MINS = 5
CGM_DEVICE = "Dexcom G6"

#: Table name used here -> (file under ``raw/``, columns read from it)
TABLES: dict[str, tuple[str, list[str]]] = {
    "roster": (
        "Data Files/PtRoster.txt",
        ["PtID", "EnrollDt", "RandDt", "TrtGroup", "AgeAsofEnrollDt"],
    ),
    "screening": (
        "Data Files/PEDAPDiabScreening.txt",
        [
            "PtID",
            "Sex",
            "Ethnicity",
            "Race",
            "DiagDt",
            "DiagAge",
            "InsModPump",
            "InsModInjections",
        ],
    ),
    "exam": (
        "Data Files/PEDAPDiabPhysExam.txt",
        ["PtID", "Visit", "Weight", "WeightUnits", "Height", "HeightUnits"],
    ),
    "follow_up": (
        "Data Files/PEDAPFollowUpCTV.txt",
        ["PtID", "Visit", "Weight", "WeightUnits", "Height", "HeightUnits"],
    ),
    "visits": ("Data Files/PEDAPVisitInfo.txt", ["PtID", "Visit", "VisitDt"]),
    "lab": (
        "Data Files/STASampleResults.txt",
        ["PtID", "Visit", "ResultName", "Value", "STAResultStatus"],
    ),
    "clarity": (
        "Data Files/PEDAPDexcomClarityCGM.txt",
        ["PtID", "DeviceDtTm", "CGM"],
    ),
    "other_cgm": ("Data Files/PEDAPOtherCGM.txt", ["PtID", "DeviceDtTm", "CGM"]),
    "pump_cgm": (
        "Data Files/PEDAPTandemCGMDATAGXB.txt",
        ["PtID", "DeviceDtTm", "CGMValue", "HighLowIndicator"],
    ),
    "basal": (
        "Data Files/PEDAPTandemBASALDELIVERY.txt",
        ["PtID", "DeviceDtTm", "BasalRate"],
    ),
    "bolus": (
        "Data Files/PEDAPTandemBolusDelivered.txt",
        [
            "PtID",
            "BolusID",
            "DeviceDtTm",
            "BolusAmount",
            "CarbAmount",
            "Duration",
            "ExtendedBolusPortion",
        ],
    ),
}
_DATE_COLUMNS = ("EnrollDt", "RandDt", "DiagDt", "VisitDt", "DeviceDtTm")

#: Release 3 (2024-09-25) and older hold the basal data in this file, and only
#: the first 13 days of it for the closed-loop group
OLD_BASAL_FILE = "Data Files/PEDAPTandemBASALRATECHG.txt"

# Clarity and "other" CGM store readings outside the sensor's 40-400 mg/dL range so
CGM_LOW_CODE = 39
CGM_HIGH_CODE = 401

# ``ExtendedBolusPortion``: the part given at once, and the part given over time
NOW = "Now"
LATER = "Later"
#: A "Later" row belongs to the last "Now" row with its BolusID if it was logged
#: within the requested duration plus this. The pump reuses bolus IDs. Three
#: extended parts overran, by 2 to 6 minutes.
PAIRING_SLACK_MINS = 10

#: The pump logs its basal rate every 5 minutes, give or take a few seconds, so
#: now and then a grid step has no record. A longer gap is a gap in the log.
BASAL_HOLD_STEPS = 1
#: A day without a CGM reading or a bolus on the pump means it is not worn: no
#: child with type 1 diabetes goes a day without either
MAX_UNWORN = timedelta(hours=24)

#: Lab results and measurements from these visits describe the baseline, so they
#: also apply to the days of the record before the visit
BASELINE_VISITS = ("Screening", "Randomization")
_BEFORE_ANY_RECORD = pd.Timestamp("1900-01-01")
EXTENSION_VISIT = "Extension Training"

PERIOD = "period"
PERIOD_BASELINE = "1. Baseline"
PERIOD_TRIAL = "2. Post Randomization"
PERIOD_EXTENSION = "3. Extension"


# ==================== Reading ====================
def check_release(raw_path: Path) -> None:
    """Refuse a PEDAP release that lacks most of the basal data."""
    if (raw_path / OLD_BASAL_FILE).exists():
        raise ValueError(
            f"{raw_path} holds '{OLD_BASAL_FILE}', which only PEDAP Release 3 or "
            "older has. Those releases hold 13 days of basal data for the closed-"
            "loop group. Remove the files and download the current release; see "
            "the README."
        )


def _read_table(raw_path: Path, filename: str, columns: list[str]) -> pd.DataFrame:
    """Read the named columns of one pipe-separated table, with parsed dates."""
    path = raw_path / filename
    present = pd.read_csv(path, sep="|", nrows=0).columns
    missing = [column for column in columns if column not in present]
    if missing:
        raise ValueError(
            f"{filename} lacks the column(s) {missing}. The loader was written for "
            "PEDAP Release 5 (2025-05-12); see the README."
        )
    table = pd.read_csv(path, sep="|", usecols=columns, low_memory=False)
    for column in table.columns.intersection(_DATE_COLUMNS):
        table[column] = parse_jaeb_datetime(pd.Series(table[column]))
    return table


def load_raw_tables(raw_path: Path) -> dict[str, pd.DataFrame]:
    """Read every table in ``TABLES``, keeping the randomised participants.

    The paper analysed all of them. Nobody else enrolled was given a treatment.
    """
    tables = {
        name: _read_table(raw_path, filename, columns)
        for name, (filename, columns) in TABLES.items()
    }
    roster = tables["roster"]
    randomised = roster.loc[roster["TrtGroup"].notna(), "PtID"]
    return {
        name: pd.DataFrame(table[table["PtID"].isin(randomised)])
        for name, table in tables.items()
    }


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
        for number, _ in tables["roster"].groupby("PtID")
    }


def _sum_per_step(
    records: pd.DataFrame, amount: str, grid: pd.DatetimeIndex
) -> pd.Series:
    """Total of a column per grid step of ``start``; ``NaN`` in a step without rows."""
    steps = nearest_step(pd.DatetimeIndex(records["start"]), INTERVAL_MINS)
    by_step = pd.Series(records[amount].to_numpy(dtype=float), index=steps)
    return pd.Series(by_step.groupby(level=0).sum()).reindex(grid)


# ==================== Glucose ====================
def _clarity_mg_dl(cgm: pd.Series) -> pd.Series:
    """Clarity readings in mg/dL, with the out-of-range codes missing."""
    return cgm.mask(cgm.isin([CGM_LOW_CODE, CGM_HIGH_CODE]))


def glucose_on_grid(
    tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex, pump_in_use: np.ndarray
) -> pd.Series:
    """Glucose (mmol/L) per grid step, each step from one source.

    The pump's own CGM log counts wherever the pump is in use or logged a
    reading, Clarity elsewhere, and the "other" CGM table where Clarity has no
    row. A reading that the chosen source marks as out of range stays missing
    and is not filled from another source.
    """
    pump = tables["pump_cgm"]
    readings = {
        "pump_cgm": pump_cgm_mg_dl(
            pd.Series(pump["CGMValue"]), pd.Series(pump["HighLowIndicator"])
        ),
        "clarity": _clarity_mg_dl(pd.Series(tables["clarity"]["CGM"])),
        "other_cgm": _clarity_mg_dl(pd.Series(tables["other_cgm"]["CGM"])),
    }
    glucose = pd.Series(np.nan, index=grid)
    is_filled = np.zeros(len(grid), dtype=bool)
    for name, mg_dl in readings.items():
        steps = nearest_step(
            pd.DatetimeIndex(tables[name]["DeviceDtTm"]), INTERVAL_MINS
        )
        per_step = pd.Series(mg_dl.to_numpy(dtype=float), index=steps)
        per_step = pd.Series(per_step.groupby(level=0).mean()).reindex(grid)
        belongs = grid.isin(steps) & ~is_filled
        if name == "pump_cgm":
            belongs |= pump_in_use
        glucose[belongs] = per_step[belongs]
        is_filled |= belongs
    return mg_dl_to_mmol_l(glucose)


# ==================== Insulin and carbohydrates ====================
def bolus_deliveries(bolus: pd.DataFrame) -> pd.DataFrame:
    """One row per delivery: when it started, how long it took, units and grams.

    The pump logs a bolus when it is complete. An extended bolus has a "Later"
    row for the part given over time and, unless all of it was extended, a "Now"
    row for the part given at once. The extended part starts when the "Now" part
    is complete. Without a "Now" row it is taken to have run for its requested
    duration. Both rows repeat the carbohydrates, which are counted once, on the
    first.

    Rows without a timestamp are left out. Release 5 has four, without an insulin
    amount; three have carbohydrates.

    Returns:
        Columns ``start``, ``minutes``, ``units``, ``is_extended`` and
        ``carbohydrate_g``, in order of the start.

    Raises:
        ValueError: If ``ExtendedBolusPortion`` has a value other than "Now" and
            "Later".
    """
    unknown = set(bolus["ExtendedBolusPortion"].dropna()) - {NOW, LATER}
    if unknown:
        raise ValueError(f"Unknown ExtendedBolusPortion: {sorted(unknown)}")
    logged = bolus.dropna(subset=["DeviceDtTm"]).sort_values(
        "DeviceDtTm", kind="stable"
    )
    is_later = logged["ExtendedBolusPortion"] == LATER
    at_once, later = logged[~is_later], logged[is_later]

    now = at_once[at_once["ExtendedBolusPortion"] == NOW]
    later = pd.merge_asof(
        later,
        pd.DataFrame({"BolusID": now["BolusID"], "NowDtTm": now["DeviceDtTm"]}),
        left_on="DeviceDtTm",
        right_on="NowDtTm",
        by="BolusID",
    )
    since_now = (later["DeviceDtTm"] - later["NowDtTm"]).dt.total_seconds() / 60
    has_now = since_now <= later["Duration"] + PAIRING_SLACK_MINS
    minutes = since_now.where(has_now, later["Duration"]).astype(float)

    deliveries = [
        pd.DataFrame(
            {
                "start": at_once["DeviceDtTm"],
                "minutes": 0.0,
                "units": at_once["BolusAmount"],
                "is_extended": False,
                "carbohydrate_g": at_once["CarbAmount"],
            }
        ),
        pd.DataFrame(
            {
                "start": later["DeviceDtTm"] - pd.to_timedelta(minutes, unit="min"),
                "minutes": minutes,
                "units": later["BolusAmount"],
                "is_extended": True,
                "carbohydrate_g": later["CarbAmount"].where(~has_now, 0),
            }
        ),
    ]
    return pd.concat(deliveries, ignore_index=True).sort_values(
        "start", kind="stable", ignore_index=True
    )


def _worn_basal(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The basal records from times when the study pump was worn."""
    basal = tables["basal"]
    signs = pd.concat([tables["pump_cgm"]["DeviceDtTm"], tables["bolus"]["DeviceDtTm"]])
    worn = pump_is_worn(
        pd.DatetimeIndex(basal["DeviceDtTm"]),
        pd.DatetimeIndex(signs.dropna()),
        MAX_UNWORN,
    )
    return pd.DataFrame(basal[worn])


def pump_records_on_grid(
    basal: pd.DataFrame, deliveries: pd.DataFrame, grid: pd.DatetimeIndex
) -> pd.DataFrame:
    """Basal rate, insulin and carbohydrates per grid step.

    A step without a basal rate is one where the study pump was not in use. What
    was given there is unknown, so its columns are missing instead of zero,
    except for a bolus the pump did log.
    """
    rate = rate_on_grid(
        grid,
        pd.DatetimeIndex(basal["DeviceDtTm"]),
        basal["BasalRate"].to_numpy(),
        freq_mins=INTERVAL_MINS,
        hold_steps=BASAL_HOLD_STEPS,
    )
    extended = pd.DataFrame(deliveries[deliveries["is_extended"]])
    at_once = pd.DataFrame(deliveries[~deliveries["is_extended"]])
    over_time = spread_over_steps(
        pd.DatetimeIndex(extended["start"]),
        extended["units"].to_numpy(),
        extended["minutes"].to_numpy(),
        INTERVAL_MINS,
    )
    insulin = _sum_per_step(at_once, "units", grid)
    recorded = {
        ColumnNames.BOLUS.value: insulin.add(over_time.reindex(grid), fill_value=0),
        ColumnNames.EXTENDED_BOLUS.value: _sum_per_step(extended, "units", grid),
        ColumnNames.CARBOHYDRATE_G.value: _sum_per_step(
            deliveries, "carbohydrate_g", grid
        ),
    }
    out = pd.DataFrame({ColumnNames.RATE.value: rate})
    for name, amounts in recorded.items():
        out[name] = amounts.mask(amounts.isna() & rate.notna(), 0.0)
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
        "age_years": float(roster["AgeAsofEnrollDt"]),
        "sex": screening["Sex"],
        "ethnicity": f"{screening['Race']}, {screening['Ethnicity']}",
        "diabetes_type": "t1d",
        "age_at_diagnosis": float(screening["DiagAge"]),
        "diabetes_duration_years": since_diagnosis / pd.Timedelta(days=365.25),
        "device": CGM_DEVICE,
    }


def _at_visits(
    measurements: pd.DataFrame, visits: pd.DataFrame, grid: pd.DatetimeIndex
) -> np.ndarray:
    """Hold each measurement (``Visit``, ``value``) from the day of its visit on.

    Several measurements of one visit are averaged. The baseline measurement also
    applies to the days before its visit.
    """
    measured = measurements.dropna(subset=["value"])
    per_visit = pd.Series(measured.groupby("Visit")["value"].mean())
    dated = pd.DataFrame(visits[visits["Visit"].isin(measured["Visit"])])
    dates = pd.Series(dated.set_index("Visit")["VisitDt"])
    if set(per_visit.index) != set(dates.index) or dates.index.has_duplicates:
        raise ValueError(
            f"Visits with a measurement {sorted(per_visit.index)} do not each have "
            f"one date: {sorted(dates.index)}"
        )
    dates[dates.index.isin(BASELINE_VISITS)] = _BEFORE_ANY_RECORD
    return values_in_effect(
        grid, pd.DatetimeIndex(dates.reindex(per_visit.index)), per_visit.to_numpy()
    )


def hba1c_on_grid(
    tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex
) -> np.ndarray:
    """Most recent central-laboratory HbA1c (%)."""
    lab = tables["lab"]
    complete = pd.DataFrame(
        lab[(lab["ResultName"] == "GLYHB") & (lab["STAResultStatus"] == "Complete")]
    )
    return _at_visits(
        complete.rename(columns={"Value": "value"}), tables["visits"], grid
    )


def bmi_on_grid(tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex) -> np.ndarray:
    """Most recent body-mass index (kg/m²), from the weight and height at visits."""
    exams = pd.concat([tables["exam"], tables["follow_up"]], ignore_index=True)
    value = bmi_from_weight_and_height(
        *(
            pd.Series(exams[column])
            for column in ("Weight", "WeightUnits", "Height", "HeightUnits")
        )
    )
    return _at_visits(exams.assign(value=value), tables["visits"], grid)


def period_on_grid(
    tables: dict[str, pd.DataFrame], grid: pd.DatetimeIndex
) -> np.ndarray:
    """Study period: before randomisation, the 13-week trial, or the extension.

    The extension starts on the day of the extension-training visit. Someone
    without that visit did not take part in it.
    """
    visits = tables["visits"]
    extension = visits.loc[visits["Visit"] == EXTENSION_VISIT, "VisitDt"]
    in_extension = (
        grid >= extension.iloc[0] if len(extension) else np.zeros(len(grid), dtype=bool)
    )
    before = grid < tables["roster"]["RandDt"].iloc[0]
    return np.select(
        [before, in_extension], [PERIOD_BASELINE, PERIOD_EXTENSION], PERIOD_TRIAL
    )


def insulin_modality_on_grid(
    screening: pd.DataFrame, grid: pd.DatetimeIndex, pump_in_use: np.ndarray
) -> np.ndarray:
    """Insulin modality: the one reported at screening until the study pump starts.

    From then on it is ``closed_loop``, except that it is ``unknown`` where the
    study pump is not used for more than a day, and after its last use.
    """
    reported = screening.iloc[0]
    has_pump = reported["InsModPump"] == 1
    if has_pump == (reported["InsModInjections"] == 1):
        raise ValueError(
            f"Participant {reported['PtID']} reported both or neither of pump and "
            "injections at screening"
        )
    modality = np.full(len(grid), "pump" if has_pump else "MDI", dtype=object)
    if pump_in_use.any():
        used = grid[pump_in_use]
        modality[grid >= used[0]] = "unknown"
        modality[pump_is_worn(grid, used, MAX_UNWORN)] = "closed_loop"
    return modality


# ==================== One participant ====================
def _grid_for(
    tables: dict[str, pd.DataFrame], basal: pd.DataFrame, deliveries: pd.DataFrame
) -> pd.DatetimeIndex:
    """The regular grid from the participant's first record to the last."""
    times = pd.concat(
        [
            tables["clarity"]["DeviceDtTm"],
            tables["other_cgm"]["DeviceDtTm"],
            tables["pump_cgm"]["DeviceDtTm"],
            basal["DeviceDtTm"],
            deliveries["start"],
            tables["bolus"]["DeviceDtTm"].dropna(),
        ]
    )
    steps = nearest_step(pd.DatetimeIndex(times), INTERVAL_MINS)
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
    basal = _worn_basal(tables)
    deliveries = bolus_deliveries(tables["bolus"])
    grid = _grid_for(tables, basal, deliveries)
    pump = pump_records_on_grid(basal, deliveries, grid)
    in_use = pump[ColumnNames.RATE.value].notna().to_numpy()

    # The dose already includes basal delivery, so the pipeline gets no ``rate``
    # to roll over
    model_inputs = pd.DataFrame(
        {
            ColumnNames.P_NUM.value: patient_id,
            ColumnNames.BG.value: glucose_on_grid(tables, grid, in_use),
            ColumnNames.DOSE_UNITS.value: pump[ColumnNames.DOSE_UNITS.value],
            ColumnNames.CARBOHYDRATE_G.value: pump[ColumnNames.CARBOHYDRATE_G.value],
        },
        index=grid,
    )
    processed = preprocessing_pipeline(
        patient_id, model_inputs, use_aggregation=True, freq_mins=INTERVAL_MINS
    )

    # The pipeline turns unknown amounts into zeros and rounds doses to 0.01 U.
    # Half of the basal deliveries here are below 0.016 U, so put the values back.
    processed = processed.assign(**{name: pump[name] for name in pump.columns})
    announced = pump[ColumnNames.CARBOHYDRATE_G.value] > 0
    processed[ColumnNames.MSG_TYPE.value] = np.where(announced, "ANNOUNCE_MEAL", "")
    for window_mins, on_board in (
        (
            INSULIN_ACTION_WINDOW_MIN,
            [ColumnNames.IOB.value, ColumnNames.INSULIN_AVAILABILITY.value],
        ),
        (
            CARB_ACTION_WINDOW_MIN,
            [ColumnNames.COB.value, ColumnNames.CARB_AVAILABILITY.value],
        ),
    ):
        is_known = has_full_history(in_use, kernel_length(window_mins, INTERVAL_MINS))
        processed.loc[~is_known, on_board] = np.nan

    return processed.assign(
        **{PERIOD: period_on_grid(tables, grid)},
        **static_attributes(tables),
        insulin_modality=insulin_modality_on_grid(tables["screening"], grid, in_use),
        hba1c_pct=hba1c_on_grid(tables, grid),
        bmi=bmi_on_grid(tables, grid),
    )
