# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Wadwa 2023 (PEDAP) loader, using synthetic files shaped like the source."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.wadwa_2023 import wadwa_2023 as wadwa_module
from src.data.diabetes_datasets.wadwa_2023.data_cleaner import (
    OLD_BASAL_FILE,
    TABLES,
    bolus_deliveries,
    load_raw_tables,
    process_participant,
    split_by_participant,
)
from src.data.diabetes_datasets.wadwa_2023.wadwa_2023 import Wadwa2023DataLoader

MG_DL_PER_MMOL_L = 18.01559
RANDOMISED = pd.Timestamp("2021-03-01 10:00:20")
#: The study pump's first CGM reading, two days after randomisation
PUMP_START = pd.Timestamp("2021-03-03 08:00:10")


def _stamp(time: pd.Timestamp) -> str:
    """A timestamp as the source writes it: midnight is the date alone."""
    date = f"{time.month}/{time.day}/{time.year}"
    if time == time.normalize():
        return date
    return f"{date} {time.hour % 12 or 12}:{time:%M:%S} {time:%p}"


def _every_5_min(start: "pd.Timestamp | str", steps: int) -> list[pd.Timestamp]:
    return list(pd.date_range(start, periods=steps, freq="5min"))


class Release:
    """Collects rows for a made-up release and writes the source's text files."""

    def __init__(self) -> None:
        self.rows: dict[str, list[dict]] = {name: [] for name in TABLES}

    def add(self, table: str, **row) -> None:
        self.rows[table].append(row)

    def participant(self, number: int, **given) -> None:
        """Roster, screening, exam and visit rows for one participant."""
        p = {
            "group": "CLC",
            "age": 3,
            "sex": "M",
            "race": "White",
            "ethnicity": "Not Hispanic or Latino",
            "diagnosed": "3/1/2020",
            "diagnosis_age": 2,
            "pump": None,
            "injections": 1,
            "hba1c": 7.6,
            "extension": None,
            **given,
        }
        is_randomised = p["group"] is not None
        self.add(
            "roster",
            PtID=number,
            SiteID=3,
            EnrollDt="2/20/2021",
            RandDt=_stamp(RANDOMISED) if is_randomised else None,
            PtStatus="Completed" if is_randomised else "Dropped",
            TrtGroup=p["group"],
            AgeAsofEnrollDt=p["age"],
        )
        self.add(
            "screening",
            PtID=number,
            Sex=p["sex"],
            Ethnicity=p["ethnicity"],
            Race=p["race"],
            DiagDt=p["diagnosed"],
            DiagAge=p["diagnosis_age"],
            InsModPump=p["pump"],
            InsModInjections=p["injections"],
        )
        self.add(
            "exam",
            PtID=number,
            Visit="Screening",
            Weight=16.0,
            WeightUnits="kg",
            Height=100.0,
            HeightUnits="cm",
        )
        self.visit(number, "Screening", "2/20/2021")
        self.visit(number, "Randomization", "3/1/2021")
        if p["hba1c"] is not None:
            self.hba1c(number, "Randomization", p["hba1c"])
        if p["extension"] is not None:
            self.visit(number, "Extension Training", p["extension"])

    def visit(self, number: int, visit: str, date: str) -> None:
        self.add("visits", PtID=number, Visit=visit, VisitDt=date)

    def hba1c(
        self, number: int, visit: str, value: float | None, status: str = "Complete"
    ) -> None:
        self.add(
            "lab",
            PtID=number,
            Visit=visit,
            AnalysisDt="3/9/2021",
            ResultName="GLYHB",
            Value=value,
            Units="%",
            STAResultStatus=status,
        )

    def clarity(self, number: int, times, values) -> None:
        for time, value in zip(times, np.broadcast_to(values, len(times))):
            self.add("clarity", PtID=number, DeviceDtTm=_stamp(time), CGM=int(value))

    def pump_cgm(self, number: int, times, values, flag: int = 0) -> None:
        for time, value in zip(times, np.broadcast_to(values, len(times))):
            self.add(
                "pump_cgm",
                PtID=number,
                DeviceDtTm=_stamp(time),
                CGMValue=int(value),
                HighLowIndicator=flag,
            )

    def basal(self, number: int, times, rates) -> None:
        for time, rate in zip(times, np.broadcast_to(rates, len(times))):
            self.add("basal", PtID=number, DeviceDtTm=_stamp(time), BasalRate=rate)

    def bolus(
        self,
        number: int,
        time: "pd.Timestamp | str | None",
        units: float | None,
        carbs: int = 0,
        kind: str = "Standard",
        portion: str | None = None,
        minutes: int = 0,
        bolus_id: int = 1,
    ) -> None:
        self.add(
            "bolus",
            PtID=number,
            BolusID=bolus_id,
            DeviceDtTm=None if time is None else _stamp(pd.Timestamp(time)),
            BolusAmount=units,
            CarbAmount=carbs,
            BolusType=kind,
            Duration=minutes,
            ExtendedBolusPortion=portion,
        )

    def write(self, raw: Path) -> Path:
        for name, (filename, columns) in TABLES.items():
            path = raw / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            table = pd.DataFrame(self.rows[name], columns=pd.Index(columns))
            table.insert(0, "RecID", range(1, len(table) + 1))
            table.to_csv(path, sep="|", index=False, lineterminator="\r\n")
        return raw


def _release_with_pump(steps: int = 160, **given) -> Release:
    """Participant 501: a phone reading 100 mg/dL throughout, then a pump reading 200.

    The phone's readings start an hour before randomisation. The pump logs a
    basal rate of 0.25 U/h for ``steps`` steps from PUMP_START.
    """
    release = Release()
    release.participant(501, **given)
    start = RANDOMISED - pd.Timedelta("1h")
    end = PUMP_START + pd.Timedelta(minutes=5 * steps)
    release.clarity(501, pd.date_range(start, end, freq="5min"), 100)
    pump_times = _every_5_min(PUMP_START, steps)
    release.pump_cgm(501, pump_times, 200)
    release.basal(501, pump_times, 0.25)
    return release


def _process(release: Release, tmp_path: Path, number: int = 501) -> pd.DataFrame:
    tables = load_raw_tables(release.write(tmp_path))
    patient_id = f"wad_{number}"
    return process_participant(split_by_participant(tables)[patient_id], patient_id)


# ==================== Reading the release ====================
def test_only_randomised_participants_are_read(tmp_path: Path):
    release = Release()
    release.participant(501)
    release.participant(503, group=None)
    release.clarity(501, _every_5_min(RANDOMISED, 3), 100)
    release.clarity(503, _every_5_min(RANDOMISED, 3), 100)

    participants = split_by_participant(load_raw_tables(release.write(tmp_path)))

    assert list(participants) == ["wad_501"]
    assert participants["wad_501"]["clarity"]["CGM"].tolist() == [100, 100, 100]
    assert participants["wad_501"]["basal"].empty


def test_missing_column_names_the_file(tmp_path: Path):
    raw = Release().write(tmp_path)
    (raw / TABLES["bolus"][0]).write_text("RecID|PtID|DeviceDtTm\r\n")

    with pytest.raises(ValueError, match="PEDAPTandemBolusDelivered.txt.*Duration"):
        load_raw_tables(raw)


# ==================== Boluses ====================
def _bolus_table(release: Release, tmp_path: Path) -> pd.DataFrame:
    return load_raw_tables(release.write(tmp_path))["bolus"]


def test_extended_part_starts_when_the_immediate_part_ends(tmp_path: Path):
    """The extended part is logged on completion, here cut short after 65 of 120 min."""
    release = Release()
    release.participant(501)
    release.bolus(501, "2021-03-03 12:00", 1.0, 20, "Extended", "Now", 120)
    release.bolus(501, "2021-03-03 13:05", 0.5, 20, "Extended", "Later", 120)

    out = bolus_deliveries(_bolus_table(release, tmp_path))

    assert out["start"].tolist() == [pd.Timestamp("2021-03-03 12:00")] * 2
    assert out["units"].tolist() == [1.0, 0.5]
    assert out["minutes"].tolist() == [0.0, 65.0]
    assert out["is_extended"].tolist() == [False, True]
    # Both rows repeat the carbohydrates of one meal
    assert out["carbohydrate_g"].tolist() == [20, 0]


def test_extended_part_alone_starts_its_duration_before_completion(tmp_path: Path):
    release = Release()
    release.participant(501)
    # Bolus IDs are reused: this immediate part belongs to another bolus
    release.bolus(501, "2021-03-02 09:00", 1.0, 20, "Extended", "Now", 60)
    release.bolus(501, "2021-03-03 13:00", 0.6, 15, "Extended", "Later", 60)

    later = bolus_deliveries(_bolus_table(release, tmp_path)).iloc[1]

    assert later["start"] == pd.Timestamp("2021-03-03 12:00")
    assert later["minutes"] == 60
    assert later["carbohydrate_g"] == 15


def test_undated_boluses_are_left_out(tmp_path: Path):
    release = Release()
    release.participant(501)
    release.bolus(501, "2021-03-03 12:00", 1.0)
    release.bolus(501, None, None, 18)

    assert len(bolus_deliveries(_bolus_table(release, tmp_path))) == 1


def test_unknown_bolus_portion_raises(tmp_path: Path):
    release = Release()
    release.participant(501)
    release.bolus(501, "2021-03-03 12:00", 1.0, 0, "Extended", "Middle", 60)

    with pytest.raises(ValueError, match="Middle"):
        bolus_deliveries(_bolus_table(release, tmp_path))


# ==================== Glucose ====================
def test_glucose_comes_from_the_pump_while_it_is_worn(tmp_path: Path):
    out = _process(_release_with_pump(steps=20), tmp_path)

    assert out.index.name == "datetime"
    assert pd.infer_freq(pd.DatetimeIndex(out.index)) == "5min"
    assert out.index[0] == pd.Timestamp("2021-03-01 09:00")
    assert (out["patient_id"] == "wad_501").all()
    pump_starts = PUMP_START.round("5min")
    before, after = out[out.index < pump_starts], out[out.index >= pump_starts]
    assert before["bg_mM"].to_numpy() == pytest.approx(100 / MG_DL_PER_MMOL_L)
    assert len(after) == 20
    assert after["bg_mM"].to_numpy() == pytest.approx(200 / MG_DL_PER_MMOL_L)


def test_out_of_range_readings_are_missing_and_not_filled_from_the_phone(
    tmp_path: Path,
):
    release = _release_with_pump(steps=20)
    high = PUMP_START + pd.Timedelta("20min")
    for row in release.rows["pump_cgm"]:
        if row["DeviceDtTm"] == _stamp(high):
            row.update(CGMValue=0, HighLowIndicator=1)
    release.rows["clarity"][0]["CGM"] = 39
    release.rows["clarity"][1]["CGM"] = 401

    out = _process(release, tmp_path)

    assert out["bg_mM"].iloc[:3].isna().tolist() == [True, True, False]
    assert pd.isna(out.loc[high.round("5min"), "bg_mM"])
    assert out["bg_mM"].isna().sum() == 3


def test_other_cgm_fills_in_only_where_clarity_has_no_reading(tmp_path: Path):
    release = Release()
    release.participant(501)
    times = _every_5_min(RANDOMISED, 4)
    release.clarity(501, times[:2], [100, 401])
    for time in times:
        release.add("other_cgm", PtID=501, DeviceDtTm=_stamp(time), CGM=150)

    bg = _process(release, tmp_path)["bg_mM"] * MG_DL_PER_MMOL_L

    assert bg.tolist() == pytest.approx([100, np.nan, 150, 150], nan_ok=True)


# ==================== Insulin and carbohydrates ====================
def test_dose_is_bolus_plus_basal_without_rounding(tmp_path: Path):
    release = _release_with_pump(steps=20)
    meal = PUMP_START + pd.Timedelta("30min")
    release.bolus(501, meal, 0.4, 12)
    release.bolus(501, meal + pd.Timedelta("40s"), 0.123, 0, "Automatic", bolus_id=2)

    out = _process(release, tmp_path)

    step = meal.round("5min")
    basal_per_step = 0.25 / 12  # 0.0208 U: rounding to 0.01 would lose 4%
    assert out.loc[step, "bolus"] == pytest.approx(0.523)
    assert out.loc[step, "dose_units"] == pytest.approx(0.523 + basal_per_step)
    assert out.loc[step, "carbohydrate_g"] == 12
    assert out.loc[step, "msg_type"] == "ANNOUNCE_MEAL"
    following = out.loc[step + pd.Timedelta("5min")]
    assert following["dose_units"] == pytest.approx(basal_per_step)
    assert following["bolus"] == 0 and following["carbohydrate_g"] == 0
    assert following["rate"] == 0.25 and following["msg_type"] == ""


def test_insulin_is_unknown_not_zero_without_the_study_pump(tmp_path: Path):
    out = _process(_release_with_pump(steps=20), tmp_path)

    before = out[out.index < PUMP_START.round("5min")]
    unknown = ["rate", "dose_units", "bolus", "extendedBolus", "carbohydrate_g"]
    on_board = ["iob", "insulin_availability", "cob", "carb_availability"]
    assert before[unknown + on_board].isna().all().all()


def test_on_board_columns_start_after_a_whole_action_window(tmp_path: Path):
    release = _release_with_pump(steps=160)
    release.bolus(501, PUMP_START + pd.Timedelta("8h"), 1.0, 30)

    out = _process(release, tmp_path)

    pump_starts = PUMP_START.round("5min")
    # Insulin acts for 373 minutes and carbohydrates for 266 in the models used
    assert out["iob"].first_valid_index() == pump_starts + pd.Timedelta("370min")
    assert out["cob"].first_valid_index() == pump_starts + pd.Timedelta("265min")
    bolus_step = pump_starts + pd.Timedelta("8h")
    assert out.loc[bolus_step, "iob"] > 1.0  # the bolus and the basal before it
    assert out.loc[bolus_step + pd.Timedelta("30min"), "cob"] > 0


def test_extended_bolus_is_spread_over_its_delivery(tmp_path: Path):
    release = _release_with_pump(steps=40)
    start = PUMP_START.round("5min") + pd.Timedelta("30min")
    release.bolus(501, start, 1.0, 20, "Extended", "Now", 60)
    end = start + pd.Timedelta("60min")
    release.bolus(501, end, 0.6, 20, "Extended", "Later", 60)

    out = _process(release, tmp_path)

    delivered = out.loc[start : end - pd.Timedelta("5min"), "bolus"]
    assert delivered.tolist() == pytest.approx([1.05] + [0.05] * 11)
    assert out["bolus"].sum() == pytest.approx(1.6)
    assert out.loc[start, "extendedBolus"] == pytest.approx(0.6)
    assert out["extendedBolus"].sum() == pytest.approx(0.6)
    assert out["carbohydrate_g"].sum() == 20


def test_basal_logged_before_the_pump_is_worn_is_not_insulin_given(tmp_path: Path):
    """The pump logs a rate from being switched on, and sometimes with a wrong date."""
    release = _release_with_pump(steps=20)
    release.basal(501, _every_5_min(PUMP_START - pd.Timedelta("8h"), 96), 0.0)
    release.basal(501, [pd.Timestamp("2007-01-01")], 0.3)

    out = _process(release, tmp_path)

    assert out.index[0] == pd.Timestamp("2021-03-01 09:00")
    assert out["rate"].first_valid_index() == PUMP_START.round("5min")


def test_basal_rate_is_held_for_one_step_only(tmp_path: Path):
    release = _release_with_pump(steps=20)
    missing = {_stamp(PUMP_START + pd.Timedelta(minutes=5 * i)) for i in (4, 9, 10, 11)}
    release.rows["basal"] = [
        row for row in release.rows["basal"] if row["DeviceDtTm"] not in missing
    ]

    known = _process(release, tmp_path).loc[PUMP_START.round("5min") :, "rate"].notna()

    assert known.iloc[:14].tolist() == [True] * 10 + [False] * 2 + [True] * 2


# ==================== Attributes ====================
def test_period_and_insulin_modality(tmp_path: Path):
    release = _release_with_pump(steps=20, extension="3/3/2021", pump=None)

    out = _process(release, tmp_path)

    period = out["period"]
    assert period[pd.Timestamp("2021-03-01 10:00")] == "1. Baseline"
    assert period[pd.Timestamp("2021-03-01 10:05")] == "2. Post Randomization"
    assert period[pd.Timestamp("2021-03-02 23:55")] == "2. Post Randomization"
    assert period[pd.Timestamp("2021-03-03 00:00")] == "3. Extension"
    modality = out["insulin_modality"]
    pump_starts = PUMP_START.round("5min")
    assert (modality[modality.index < pump_starts] == "MDI").all()
    assert (
        modality[pump_starts : pump_starts + pd.Timedelta("95min")] == "closed_loop"
    ).all()


def test_modality_is_unknown_once_the_study_pump_is_off_for_a_day(tmp_path: Path):
    release = _release_with_pump(steps=12, injections=None, pump=1)
    second = PUMP_START + pd.Timedelta("6h")
    third = second + pd.Timedelta("30h")
    for start in (second, third):
        release.pump_cgm(501, _every_5_min(start, 3), 200)
        release.basal(501, _every_5_min(start, 3), 0.25)

    modality = _process(release, tmp_path)["insulin_modality"]

    assert modality.iloc[0] == "pump"
    assert modality[PUMP_START.round("5min") + pd.Timedelta("3h")] == "closed_loop"
    assert modality[second.round("5min") + pd.Timedelta("15h")] == "unknown"
    assert modality[third.round("5min")] == "closed_loop"


def test_participant_who_never_uses_the_pump(tmp_path: Path):
    release = Release()
    release.participant(502, group="SC", injections=None, pump=1)
    release.clarity(502, _every_5_min(RANDOMISED, 30), 120)

    out = _process(release, tmp_path, 502)

    assert (out["insulin_modality"] == "pump").all()
    assert out[["dose_units", "iob", "carbohydrate_g", "cob"]].isna().all().all()
    assert out["bg_mM"].notna().all()


def test_visit_measurements_apply_from_their_visit(tmp_path: Path):
    release = _release_with_pump(steps=20)
    release.visit(501, "13 Week", "3/2/2021")
    release.hba1c(501, "Randomization", 7.8)  # a second sample of the same visit
    release.hba1c(501, "13 Week", None, status="Canceled")
    release.hba1c(501, "13 Week", 7.0)
    release.add(
        "follow_up",
        PtID=501,
        Visit="13 Week",
        Weight=40.0,
        WeightUnits="lbs",
        Height=40.0,
        HeightUnits="in",
    )
    release.add("follow_up", PtID=501, Visit="2 Week")

    out = _process(release, tmp_path)

    last_before, visit_day = "2021-03-01 23:55", "2021-03-02 00:00"
    # The baseline values also cover the days before their visit
    assert out["hba1c_pct"].iloc[0] == pytest.approx(7.7)
    assert out["bmi"].iloc[0] == pytest.approx(16.0)
    assert out.loc[last_before, "hba1c_pct"] == pytest.approx(7.7)
    assert out.loc[visit_day, "hba1c_pct"] == 7.0
    assert out.loc[last_before, "bmi"] == pytest.approx(16.0)
    assert out.loc[visit_day, "bmi"] == pytest.approx(40 * 703.0696 / 40**2, rel=1e-6)


def test_a_later_hba1c_is_not_carried_back_to_baseline(tmp_path: Path):
    release = _release_with_pump(steps=20, hba1c=None)
    release.visit(501, "13 Week", "3/2/2021")
    release.hba1c(501, "13 Week", 7.0)

    hba1c = _process(release, tmp_path)["hba1c_pct"]

    assert hba1c.loc[:"2021-03-01"].isna().all()
    assert (hba1c.loc["2021-03-02":] == 7.0).all()


# ==================== The loader ====================
def _loader_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cm = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(wadwa_module, "get_cache_manager", lambda: cm)
    return cm.get_absolute_path_by_type("wadwa_2023", "raw")


def test_missing_raw_file_gives_download_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_cache(tmp_path, monkeypatch)
    _release_with_pump(steps=5).write(raw)
    (raw / TABLES["lab"][0]).unlink()

    with pytest.raises(RuntimeError, match="public.jaeb.org/dataset/599"):
        Wadwa2023DataLoader(use_cached=False)


def test_release_without_full_basal_data_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_cache(tmp_path, monkeypatch)
    _release_with_pump(steps=5).write(raw)
    (raw / TABLES["basal"][0]).rename(raw / OLD_BASAL_FILE)

    with pytest.raises(ValueError, match="Release 3 or older"):
        Wadwa2023DataLoader(use_cached=False)


def test_loader_processes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _loader_cache(tmp_path, monkeypatch)
    release = _release_with_pump(steps=100)
    release.bolus(501, PUMP_START + pd.Timedelta("1h"), 0.8, 25)
    release.participant(
        502,
        group="SC",
        age=5,
        sex="F",
        race="More than one race",
        ethnicity="Hispanic or Latino",
        diagnosed=None,
        diagnosis_age=4,
        injections=None,
        pump=1,
    )
    release.clarity(502, _every_5_min(RANDOMISED, 48), range(90, 138))
    release.participant(503, group=None)
    release.write(raw)

    loader = Wadwa2023DataLoader(use_cached=False)
    cached = Wadwa2023DataLoader(use_cached=True)

    assert loader.processed_data is not None and cached.processed_data is not None
    for patient_id, df in loader.processed_data.items():
        pd.testing.assert_frame_equal(
            cached.processed_data[patient_id], df, check_freq=False
        )

    for source in (loader, cached):
        assert source.processed_data is not None
        assert set(source.processed_data) == {"wad_501", "wad_502"}
        first, second = (
            source.processed_data["wad_501"],
            source.processed_data["wad_502"],
        )
        assert first["bolus"].sum() == pytest.approx(0.8)
        assert first["dose_units"].sum() == pytest.approx(0.8 + 100 * 0.25 / 12)
        assert first["carbohydrate_g"].sum() == 25
        assert second["bg_mM"].iloc[0] == pytest.approx(90 / MG_DL_PER_MMOL_L)
        assert second["bg_mM"].iloc[-1] == pytest.approx(137 / MG_DL_PER_MMOL_L)

        static = source.patient_demographics
        assert static["sex"].to_dict() == {"wad_501": "M", "wad_502": "F"}
        assert (static["diabetes_type"] == "t1d").all()
        assert static["ethnicity"].to_dict() == {
            "wad_501": "White, Not Hispanic or Latino",
            "wad_502": "More than one race, Hispanic or Latino",
        }
        assert static["age_at_diagnosis"].to_dict() == {"wad_501": 2, "wad_502": 4}
        table = source.patient_attributes
        attributes = {
            key: rows["value"].tolist()
            for key, rows in table.groupby(["patient_id", "field"])
        }
        assert attributes["wad_502", "age_years"] == [5]
        assert attributes["wad_502", "device"] == ["Dexcom G6"]
        assert attributes["wad_502", "insulin_modality"] == ["pump"]
        assert attributes["wad_501", "insulin_modality"] == ["MDI", "closed_loop"]
        # Diagnosed 356 days before enrolment; no date for the other participant
        assert attributes["wad_501", "diabetes_duration_years"] == [
            pytest.approx(356 / 365.25)
        ]
        assert ("wad_502", "diabetes_duration_years") not in attributes
