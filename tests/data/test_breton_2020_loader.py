# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Breton 2020 (DCLP5) loader, using synthetic files shaped like the source."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.breton_2020 import breton_2020 as breton_module
from src.data.diabetes_datasets.breton_2020.breton_2020 import Breton2020DataLoader
from src.data.diabetes_datasets.breton_2020.data_cleaner import (
    TABLES,
    load_raw_tables,
    process_participant,
    split_by_participant,
)

MG_DL_PER_MMOL_L = 18.01559
RANDOMISED = pd.Timestamp("2018-09-01")
#: The study pump's first CGM reading, a day and 8 hours after randomisation
PUMP_START = pd.Timestamp("2018-09-02 08:00:10")
#: The grid step of ``PUMP_START``
FIRST_STEP = pd.Timestamp("2018-09-02 08:00")
UNKNOWN_WITHOUT_PUMP = [
    "rate",
    "dose_units",
    "bolus",
    "extendedBolus",
    "iob",
    "insulin_availability",
]


def _pump_stamp(time: "pd.Timestamp | str | None") -> str | None:
    """A time as the pump tables write it: midnight is the date alone."""
    if time is None:
        return None
    time = pd.Timestamp(time)
    date = f"{time.month}/{time.day}/{time.year}"
    if time == time.normalize():
        return date
    return f"{date} {time.hour % 12 or 12}:{time:%M:%S} {time:%p}"


def _stamp(time: "pd.Timestamp | str | None") -> str | None:
    """A time as every other table writes it."""
    return None if time is None else f"{pd.Timestamp(time):%Y-%m-%d %H:%M:%S}"


def _every_5_min(start: "pd.Timestamp | str", steps: int) -> list[pd.Timestamp]:
    return list(pd.date_range(start, periods=steps, freq="5min"))


class Release:
    """Collects rows for a made-up release and writes the source's text files."""

    def __init__(self) -> None:
        self.rows: dict[str, list[dict]] = {name: [] for name in TABLES}

    def add(self, table: str, **row) -> None:
        self.rows[table].append(row)

    def participant(self, number: int, **given) -> None:
        """Roster, screening, exam, visit and lab rows for one participant."""
        p = {
            "group": "CLC",
            "age": 9,
            "sex": "M",
            "race": "White",
            "ethnicity": "Not Hispanic or Latino",
            "diagnosed": "2014-08-20",
            "diagnosis_age": 5,
            "pump": None,
            "injections": 1,
            "hba1c": 7.6,
            "extension": None,
            **given,
        }
        self.add(
            "roster",
            PtID=number,
            EnrollDt=_stamp("2018-08-20"),
            RandDt=_stamp(RANDOMISED),
            Phase2StartDt=_stamp(p["extension"]),
            trtGroup=p["group"],
            AgeAtEnrollment=p["age"],
        )
        self.add(
            "screening",
            PtID=number,
            Gender=p["sex"],
            Ethnicity=p["ethnicity"],
            Race=p["race"],
            DiagDt=_stamp(p["diagnosed"]),
            DiagAge=p["diagnosis_age"],
            InsModPump=p["pump"],
            InsModInjections=p["injections"],
        )
        self.exam(number, "Screening", 32.0, "kg", 160.0, "cm")
        self.visit(number, "Screening", "2018-08-20")
        self.visit(number, "Randomization", RANDOMISED)
        if p["hba1c"] is not None:
            self.hba1c(number, "Baseline", p["hba1c"])

    def visit(self, number: int, visit: str, date: "pd.Timestamp | str") -> None:
        self.add("visits", PtID=number, Visit=visit, VisitDt=_stamp(date))

    def exam(
        self,
        number: int,
        visit: str,
        weight: float,
        weight_units: str,
        height: float,
        height_units: str,
    ) -> None:
        self.add(
            "exam",
            PtID=number,
            Visit=visit,
            Weight=weight,
            WeightUnits=weight_units,
            Height=height,
            HeightUnits=height_units,
        )

    def hba1c(self, number: int, visit: str, value: float) -> None:
        self.add("lab", PtID=number, Visit=visit, ResultName="GLYHB", Value=value)

    def clarity(self, number: int, times, values, corrected=None) -> None:
        for i, value in enumerate(np.broadcast_to(values, len(times))):
            self.add(
                "clarity",
                PtID=number,
                DataDtTm=_stamp(times[i]),
                CGM=int(value),
                DataDtTm_adj=_stamp(corrected[i]) if corrected else None,
            )

    def other_cgm(self, number: int, times, values) -> None:
        for time, value in zip(times, np.broadcast_to(values, len(times))):
            self.add("other_cgm", PtID=number, DataDtTm=_stamp(time), CGM=int(value))

    def pump_cgm(self, number: int, times, values, flag: int = 0) -> None:
        for time, value in zip(times, np.broadcast_to(values, len(times))):
            self.add(
                "pump_cgm",
                PtID=number,
                DataDtTm=_pump_stamp(time),
                CGMValue=int(value),
                HighLowIndicator=flag,
            )

    def basal(self, number: int, time, rate: float, corrected=None) -> None:
        self.add(
            "basal",
            PtID=number,
            DataDtTm=_pump_stamp(time),
            CommandedBasalRate=rate,
            DataDtTm_adjusted=_pump_stamp(corrected),
        )

    def bolus(
        self, number: int, time, units: float, kind: str = "Standard", corrected=None
    ) -> None:
        self.add(
            "bolus",
            PtID=number,
            DataDtTm=_pump_stamp(time),
            BolusAmount=units,
            BolusType=kind,
            DataDtTm_adjusted=_pump_stamp(corrected),
        )

    def write(self, raw: Path) -> Path:
        raw.mkdir(parents=True, exist_ok=True)
        for name, (filename, columns) in TABLES.items():
            table = pd.DataFrame(self.rows[name], columns=pd.Index(columns))
            table.insert(0, "RecID", range(1, len(table) + 1))
            table.to_csv(raw / filename, sep="|", index=False, lineterminator="\r\n")
        return raw


def _release_with_pump(steps: int = 20, **given) -> Release:
    """Participant 501: Clarity reads 100 mg/dL throughout, then a pump reads 200.

    Clarity starts an hour before randomisation. The pump logs one basal rate,
    0.6 U/h, at PUMP_START, and CGM readings for ``steps`` steps.
    """
    release = Release()
    release.participant(501, **given)
    start = RANDOMISED - pd.Timedelta("1h")
    end = PUMP_START + pd.Timedelta(minutes=5 * (steps - 1))
    release.clarity(501, pd.date_range(start, end, freq="5min"), 100)
    release.pump_cgm(501, _every_5_min(PUMP_START, steps), 200)
    release.basal(501, PUMP_START, 0.6)
    return release


def _process(release: Release, tmp_path: Path, number: int = 501) -> pd.DataFrame:
    tables = load_raw_tables(release.write(tmp_path))
    patient_id = f"bre_{number}"
    return process_participant(split_by_participant(tables)[patient_id], patient_id)


# ==================== Reading the release ====================
def test_corrected_times_replace_the_devices_own(tmp_path: Path):
    release = Release()
    release.participant(501)
    wrong, right = pd.Timestamp("2018-09-02 20:00"), pd.Timestamp("2018-09-02 08:00")
    release.clarity(501, [wrong], 100, corrected=[right])
    release.bolus(501, wrong, 1.0, corrected=right)
    release.bolus(501, wrong, 2.0)
    release.basal(501, wrong, 0.6, corrected=right)

    tables = load_raw_tables(release.write(tmp_path))

    assert tables["clarity"]["DeviceDtTm"].tolist() == [right]
    assert tables["basal"]["DeviceDtTm"].tolist() == [right]
    assert tables["bolus"]["DeviceDtTm"].tolist() == [right, wrong]


def test_everyone_in_the_roster_is_read(tmp_path: Path):
    release = Release()
    release.participant(502, group="SC")
    release.participant(501)
    release.clarity(502, _every_5_min(RANDOMISED, 3), 100)

    participants = split_by_participant(load_raw_tables(release.write(tmp_path)))

    assert list(participants) == ["bre_501", "bre_502"]
    assert len(participants["bre_502"]["clarity"]) == 3
    assert participants["bre_501"]["clarity"].empty


def test_missing_column_names_the_file(tmp_path: Path):
    raw = Release().write(tmp_path)
    (raw / TABLES["bolus"][0]).write_text("RecID|PtID|DataDtTm\r\n")

    with pytest.raises(ValueError, match="Bolus_Completed_Combined_b.txt.*BolusType"):
        load_raw_tables(raw)


def test_unknown_treatment_group_raises(tmp_path: Path):
    release = Release()
    release.participant(501, group="Other")

    with pytest.raises(ValueError, match="trtGroup.*Other"):
        load_raw_tables(release.write(tmp_path))


def test_study_pump_records_from_before_enrolment_are_left_out(tmp_path: Path):
    """A control participant's pump was their own already; a study pump was not."""
    release = Release()
    release.participant(501)
    release.participant(502, group="SC", pump=1, injections=None)
    before, after = "2018-08-01 12:00", "2018-08-21 12:00"
    for number in (501, 502):
        for time in (before, after):
            release.bolus(number, time, 1.0)
            release.pump_cgm(number, [pd.Timestamp(time)], 100)
            release.basal(number, time, 0.6)

    tables = load_raw_tables(release.write(tmp_path))

    for name in ("bolus", "pump_cgm", "basal"):
        assert tables[name].groupby("PtID").size().to_dict() == {501: 1, 502: 2}


def test_other_cgm_with_a_wrong_clock_is_left_out(tmp_path: Path):
    release = Release()
    release.participant(41)
    release.participant(501)
    for number in (41, 501):
        release.other_cgm(number, _every_5_min(RANDOMISED, 3), 100)

    other = load_raw_tables(release.write(tmp_path))["other_cgm"]

    assert set(other["PtID"]) == {501}


# ==================== Glucose ====================
def test_pump_readings_come_before_clarity(tmp_path: Path):
    out = _process(_release_with_pump(steps=20), tmp_path)

    assert out.index.name == "datetime"
    assert pd.infer_freq(pd.DatetimeIndex(out.index)) == "5min"
    assert out.index[0] == RANDOMISED - pd.Timedelta("1h")
    assert (out["patient_id"] == "bre_501").all()
    mg_dl = out["bg_mM"] * MG_DL_PER_MMOL_L
    assert mg_dl[FIRST_STEP:].to_numpy() == pytest.approx(200)
    assert len(mg_dl[FIRST_STEP:]) == 20
    # Clarity's last two readings before the pump may be the pump's first
    before = mg_dl[: FIRST_STEP - pd.Timedelta("5min")]
    assert before.iloc[:-2].to_numpy() == pytest.approx(100)
    assert before.iloc[-1:].isna().all()


def test_clarity_fills_a_hole_in_the_pumps_readings(tmp_path: Path):
    """Not within 10 minutes of a pump reading, as that may be the same reading."""
    release = _release_with_pump(steps=20)
    hole = {_pump_stamp(t) for t in _every_5_min(PUMP_START, 12)[4:]}
    release.rows["pump_cgm"] = [
        row for row in release.rows["pump_cgm"] if row["DataDtTm"] not in hole
    ]

    mg_dl = _process(release, tmp_path)["bg_mM"][FIRST_STEP:] * MG_DL_PER_MMOL_L

    # Pump readings at steps 0-3 and 12-19. Clarity reads 10 s before the pump, so
    # step 5 is within 10 minutes of step 3's reading and step 10 is not of step 12's
    expected = [200.0] * 4 + [np.nan] * 2 + [100.0] * 5 + [np.nan] + [200.0] * 8
    assert mg_dl.tolist() == pytest.approx(expected, nan_ok=True)


def test_out_of_range_readings_are_missing_and_not_filled(tmp_path: Path):
    release = _release_with_pump(steps=20)
    release.rows["pump_cgm"][5].update(CGMValue=0, HighLowIndicator=1)
    release.rows["clarity"][0]["CGM"] = 39
    release.rows["clarity"][1]["CGM"] = 401
    release.other_cgm(501, [RANDOMISED - pd.Timedelta("1h")], 150)
    lone = RANDOMISED - pd.Timedelta("2h")
    release.other_cgm(501, [lone, lone + pd.Timedelta("5min")], [40, 400])

    bg = _process(release, tmp_path)["bg_mM"]

    assert bg.iloc[:15].isna().tolist() == [True] * 14 + [False]
    assert pd.isna(bg[FIRST_STEP + pd.Timedelta("25min")])


def test_half_way_readings_each_get_their_own_step(tmp_path: Path):
    """Rounding half to even would put two readings in every second step."""
    release = Release()
    release.participant(501)
    times = _every_5_min("2018-09-01 10:02:30", 6)
    release.clarity(501, times, range(100, 106))

    mg_dl = _process(release, tmp_path)["bg_mM"] * MG_DL_PER_MMOL_L

    assert mg_dl.tolist() == pytest.approx(list(range(100, 106)))
    assert mg_dl.index[0] == pd.Timestamp("2018-09-01 10:05")


# ==================== Insulin ====================
def test_basal_rate_holds_until_the_next_record(tmp_path: Path):
    release = _release_with_pump(steps=40)
    change = FIRST_STEP + pd.Timedelta("1h 40min")
    release.basal(501, change + pd.Timedelta("30s"), 1.2)

    out = _process(release, tmp_path)

    assert (out.loc[FIRST_STEP : change - pd.Timedelta("5min"), "rate"] == 0.6).all()
    # The step runs from 2.5 minutes before its mark: 3 min at 0.6 and 2 at 1.2
    assert out.loc[change, "rate"] == pytest.approx(0.84)
    assert (out.loc[change + pd.Timedelta("5min") :, "rate"] == 1.2).all()


def test_a_suspended_pump_gives_zero_basal(tmp_path: Path):
    release = _release_with_pump(steps=20)
    release.basal(501, FIRST_STEP + pd.Timedelta("27min 30s"), 0.0)

    out = _process(release, tmp_path)

    suspended = out[FIRST_STEP + pd.Timedelta("30min") :]
    assert (suspended["rate"] == 0).all() and (suspended["dose_units"] == 0).all()


def test_dose_is_bolus_plus_basal_without_rounding(tmp_path: Path):
    release = _release_with_pump(steps=20)
    release.rows["basal"][0]["CommandedBasalRate"] = 0.25
    meal = FIRST_STEP + pd.Timedelta("30min")
    release.bolus(501, meal, 0.4)
    release.bolus(501, meal + pd.Timedelta("40s"), 0.123)

    out = _process(release, tmp_path)

    basal_per_step = 0.25 / 12  # 0.0208 U: rounding to 0.01 would lose 4%
    assert out.loc[meal, "bolus"] == pytest.approx(0.523)
    assert out.loc[meal, "dose_units"] == pytest.approx(0.523 + basal_per_step)
    following = out.loc[meal + pd.Timedelta("5min")]
    assert following["dose_units"] == pytest.approx(basal_per_step)
    assert following["bolus"] == 0 and following["extendedBolus"] == 0


def test_extended_bolus_counts_once_at_its_logged_time(tmp_path: Path):
    release = _release_with_pump(steps=40)
    start = FIRST_STEP + pd.Timedelta("30min")
    end = start + pd.Timedelta("1h")
    release.bolus(501, start, 1.0)
    release.bolus(501, end, 0.6, "Extended")

    out = _process(release, tmp_path)

    assert out["bolus"].dropna()[lambda b: b > 0].to_dict() == {start: 1.0, end: 0.6}
    extended = out["extendedBolus"].dropna()
    assert extended[extended > 0].to_dict() == {end: 0.6}
    delivered = 1.6 + (out["rate"] * 5 / 60).sum()
    assert out["dose_units"].sum() == pytest.approx(delivered)


def test_unknown_bolus_type_raises(tmp_path: Path):
    release = _release_with_pump()
    release.bolus(501, PUMP_START, 1.0, "Quick")

    with pytest.raises(ValueError, match="BolusType.*Quick"):
        _process(release, tmp_path)


def test_insulin_without_a_sensor_reading_is_kept(tmp_path: Path):
    release = _release_with_pump(steps=20)
    gap = FIRST_STEP + pd.Timedelta("50min")
    around = {_pump_stamp(gap + pd.Timedelta(f"{m}min 10s")) for m in (-5, 0, 5)}
    release.rows["pump_cgm"] = [
        row for row in release.rows["pump_cgm"] if row["DataDtTm"] not in around
    ]
    release.bolus(501, gap, 1.5)

    out = _process(release, tmp_path)

    assert pd.isna(out.loc[gap, "bg_mM"])
    assert out.loc[gap, "dose_units"] == pytest.approx(1.5 + 0.6 / 12)


def test_insulin_is_missing_not_zero_without_the_pump(tmp_path: Path):
    out = _process(_release_with_pump(steps=20), tmp_path)

    before = out[: FIRST_STEP - pd.Timedelta("5min")]
    assert before[UNKNOWN_WITHOUT_PUMP].isna().all().all()
    assert (out.loc[FIRST_STEP:, "rate"] == 0.6).all()


def test_basal_rate_is_not_held_while_the_pump_is_off_for_a_day(tmp_path: Path):
    release = _release_with_pump(steps=12)
    again = PUMP_START + pd.Timedelta("30h")
    release.pump_cgm(501, _every_5_min(again, 12), 200)
    release.basal(501, again, 0.9)
    release.basal(501, PUMP_START + pd.Timedelta("20h"), 5.0)  # off the body

    rate = _process(release, tmp_path)["rate"].dropna()

    assert set(rate.round(6)) == {0.6, 0.9}
    assert len(rate) == 24


def test_basal_rate_is_held_through_a_shorter_gap(tmp_path: Path):
    release = _release_with_pump(steps=12)
    release.pump_cgm(501, _every_5_min(PUMP_START + pd.Timedelta("20h"), 2), 200)

    rate = _process(release, tmp_path)["rate"][FIRST_STEP:]

    assert (rate == 0.6).all()
    assert len(rate) == 20 * 12 + 2


def test_rate_set_shortly_before_the_pump_is_put_on_counts(tmp_path: Path):
    """The pump logs no new record when it is put on, only when the rate changes."""
    release = _release_with_pump(steps=12)
    release.rows["basal"].clear()
    release.basal(501, PUMP_START - pd.Timedelta("2h"), 0.4)
    release.basal(501, PUMP_START + pd.Timedelta("30min"), 0.6)
    release.bolus(501, PUMP_START, 1.0)

    out = _process(release, tmp_path)

    assert out["rate"].first_valid_index() == FIRST_STEP
    assert out.loc[FIRST_STEP, "rate"] == 0.4
    assert out.loc[FIRST_STEP, "dose_units"] == pytest.approx(1.0 + 0.4 / 12)


def test_rate_from_days_before_the_pump_is_put_on_does_not_count(tmp_path: Path):
    release = _release_with_pump(steps=12)
    release.rows["basal"].clear()
    release.basal(501, PUMP_START - pd.Timedelta("25h"), 0.4)
    release.basal(501, FIRST_STEP + pd.Timedelta("27min 30s"), 0.6)

    rate = _process(release, tmp_path)["rate"]

    assert rate.first_valid_index() == FIRST_STEP + pd.Timedelta("30min")
    assert (rate.dropna() == 0.6).all()


def test_a_bolus_outside_pump_use_is_kept(tmp_path: Path):
    """Its amount is known although the basal rate, and so the total dose, is not."""
    release = _release_with_pump(steps=12)
    alone = FIRST_STEP + pd.Timedelta("3days")
    release.bolus(501, alone, 2.0)

    out = _process(release, tmp_path)

    assert out.loc[alone, "bolus"] == 2.0
    assert out.loc[alone, ["rate", "dose_units"]].isna().all()


def test_insulin_on_board_starts_after_a_whole_action_window(tmp_path: Path):
    release = _release_with_pump(steps=160)
    bolus_step = FIRST_STEP + pd.Timedelta("8h")
    release.bolus(501, bolus_step, 1.0)

    out = _process(release, tmp_path)

    # Insulin acts for 373 minutes in the model used
    assert out["iob"].first_valid_index() == FIRST_STEP + pd.Timedelta("370min")
    assert out.loc[bolus_step, "iob"] > 1.0  # the bolus and the basal before it


def test_carbohydrates_are_not_in_the_release(tmp_path: Path):
    """They are unknown, so nothing may look like zero carbohydrates."""
    out = _process(_release_with_pump(steps=160), tmp_path)

    present = out.columns.intersection(
        ["carbohydrate_g", "food_g", "cob", "carb_availability"]
    )
    assert out[present].isna().all().all()


# ==================== Attributes ====================
def test_period_boundaries(tmp_path: Path):
    period = _process(_release_with_pump(extension="2018-09-02"), tmp_path)["period"]

    assert period[pd.Timestamp("2018-08-31 23:55")] == "1. Baseline"
    assert period[pd.Timestamp("2018-09-01 00:00")] == "2. Post Randomization"
    assert period[pd.Timestamp("2018-09-01 23:55")] == "2. Post Randomization"
    assert period[pd.Timestamp("2018-09-02 00:00")] == "3. Extension"


def test_closed_loop_group_goes_from_injections_to_closed_loop(tmp_path: Path):
    """The pump they get for the run-in has no closed loop."""
    release = _release_with_pump(steps=20)
    run_in = RANDOMISED - pd.Timedelta("30min")
    release.pump_cgm(501, _every_5_min(run_in, 3), 200)
    release.basal(501, run_in, 0.6)

    modality = _process(release, tmp_path)["insulin_modality"]

    assert modality.iloc[0] == "MDI"
    assert modality[run_in] == "pump"
    assert modality[RANDOMISED - pd.Timedelta("5min")] == "pump"
    assert (modality[FIRST_STEP:] == "closed_loop").all()


def test_control_group_gets_closed_loop_in_the_extension(tmp_path: Path):
    release = Release()
    release.participant(
        501, group="SC", pump=1, injections=None, extension="2018-09-03"
    )
    release.pump_cgm(501, _every_5_min(PUMP_START, 12 * 30), 200)
    release.basal(501, PUMP_START, 0.6)

    modality = _process(release, tmp_path)["insulin_modality"]

    assert (modality[:"2018-09-02"] == "pump").all()
    assert (modality["2018-09-03":] == "closed_loop").all()


def test_modality_is_unknown_once_the_pump_is_off_for_a_day(tmp_path: Path):
    release = _release_with_pump(steps=12, injections=None, pump=1)
    second = PUMP_START + pd.Timedelta("6h")
    third = second + pd.Timedelta("30h")
    for start in (second, third):
        release.pump_cgm(501, _every_5_min(start, 3), 200)
        release.basal(501, start, 0.6)

    modality = _process(release, tmp_path)["insulin_modality"]

    assert modality.iloc[0] == "pump"
    assert modality[FIRST_STEP + pd.Timedelta("3h")] == "closed_loop"
    assert modality[FIRST_STEP + pd.Timedelta("21h")] == "unknown"
    assert modality[FIRST_STEP + pd.Timedelta("36h")] == "closed_loop"


def test_participant_without_pump_data(tmp_path: Path):
    release = Release()
    release.participant(502, group="SC", injections=None, pump=1)
    release.clarity(502, _every_5_min(RANDOMISED, 30), 120)

    out = _process(release, tmp_path, 502)

    assert (out["insulin_modality"] == "pump").all()
    assert out[UNKNOWN_WITHOUT_PUMP].isna().all().all()
    assert out["bg_mM"].notna().all()


def test_visit_measurements_apply_from_their_visit(tmp_path: Path):
    release = _release_with_pump(steps=20)
    release.visit(501, "16-Week", "2018-09-02")
    release.hba1c(501, "Baseline", 7.6)  # the source repeats most results
    release.hba1c(501, "16 Week", 7.0)
    release.exam(501, "16-Week", 80.0, "lbs", 50.0, "in")

    out = _process(release, tmp_path)

    last_before, visit_day = "2018-09-01 23:55", "2018-09-02 00:00"
    # The baseline values also cover the days before their visit
    assert out["hba1c_pct"].iloc[0] == 7.6
    assert out["bmi"].iloc[0] == pytest.approx(12.5)
    assert out.loc[last_before, "hba1c_pct"] == 7.6
    assert out.loc[visit_day, "hba1c_pct"] == 7.0
    assert out.loc[last_before, "bmi"] == pytest.approx(12.5)
    assert out.loc[visit_day, "bmi"] == pytest.approx(80 * 703.0696 / 50**2, rel=1e-6)


def test_unknown_laboratory_visit_raises(tmp_path: Path):
    release = _release_with_pump()
    release.hba1c(501, "Unscheduled", 7.0)

    with pytest.raises(ValueError, match="Unscheduled"):
        _process(release, tmp_path)


# ==================== The loader ====================
def _loader_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cm = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(breton_module, "get_cache_manager", lambda: cm)
    return cm.get_absolute_path_by_type("breton_2020", "raw")


def test_missing_raw_file_gives_download_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_cache(tmp_path, monkeypatch)
    _release_with_pump(steps=5).write(raw)
    (raw / TABLES["lab"][0]).unlink()

    with pytest.raises(RuntimeError, match="public.jaeb.org/dataset/535"):
        Breton2020DataLoader(use_cached=False)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_cache(tmp_path, monkeypatch)
    release = _release_with_pump(steps=100)
    release.bolus(501, PUMP_START + pd.Timedelta("1h"), 0.8)
    release.participant(
        502,
        group="SC",
        age=12,
        sex="F",
        race="More than one race",
        ethnicity="Hispanic or Latino",
        diagnosed=None,
        diagnosis_age=4,
        injections=None,
        pump=1,
    )
    release.clarity(502, _every_5_min(RANDOMISED, 48), range(90, 138))
    release.write(raw)

    loader = Breton2020DataLoader(use_cached=False)
    cached = Breton2020DataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"bre_501", "bre_502"}
        first, second = (
            source.processed_data["bre_501"],
            source.processed_data["bre_502"],
        )
        assert first["bolus"].sum() == pytest.approx(0.8)
        assert first["dose_units"].sum() == pytest.approx(0.8 + 100 * 0.6 / 12)
        assert second["bg_mM"].iloc[0] == pytest.approx(90 / MG_DL_PER_MMOL_L)
        assert second["bg_mM"].iloc[-1] == pytest.approx(137 / MG_DL_PER_MMOL_L)

        static = source.patient_demographics
        assert static["sex"].to_dict() == {"bre_501": "M", "bre_502": "F"}
        assert (static["diabetes_type"] == "t1d").all()
        assert static["ethnicity"].to_dict() == {
            "bre_501": "White, Not Hispanic or Latino",
            "bre_502": "More than one race, Hispanic or Latino",
        }
        assert static["age_at_diagnosis"].to_dict() == {"bre_501": 5, "bre_502": 4}
        table = source.patient_attributes
        attributes = {
            key: rows["value"].tolist()
            for key, rows in table.groupby(["patient_id", "field"])
        }
        assert attributes["bre_502", "age_years"] == [12]
        assert attributes["bre_502", "device"] == ["Dexcom G6"]
        assert attributes["bre_502", "insulin_modality"] == ["pump"]
        assert attributes["bre_501", "insulin_modality"] == ["MDI", "closed_loop"]
        # Diagnosed 4 years before enrolment; no date for the other participant
        assert attributes["bre_501", "diabetes_duration_years"] == [
            pytest.approx(1461 / 365.25)
        ]
        assert ("bre_502", "diabetes_duration_years") not in attributes
