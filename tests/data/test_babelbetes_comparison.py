"""Tests for the BabelBetes comparison, using made-up data only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.babelbetes_comparison import (
    Extract,
    compare_extracts,
    extract_from_processed,
    extract_from_reference,
    format_report,
    load_reference_tables,
    participant_key,
    spread_over_days,
    summarize,
)
from src.utils.unit import MGDL_PER_MMOL

DAY_1 = pd.Timestamp("2020-01-01")
DAY_2 = pd.Timestamp("2020-01-02")
DAY_3 = pd.Timestamp("2020-01-03")


def _processed_frame(
    start: pd.Timestamp, mg_dl: list[float], **columns: list[float]
) -> pd.DataFrame:
    """A processed patient frame on the 5-minute grid, glucose given in mg/dL."""
    index = pd.date_range(start, periods=len(mg_dl), freq="5min", name="datetime")
    frame = pd.DataFrame({"bg_mM": np.array(mg_dl) / MGDL_PER_MMOL}, index=index)
    for name, values in columns.items():
        frame[name] = values
    return frame


def _reference_table(rows: list[tuple], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["patient_id", *columns])


def _metric(comparison, participant: str, metric: str) -> pd.Series:
    rows = comparison.metrics
    row = rows[(rows["participant"] == participant) & (rows["metric"] == metric)]
    assert len(row) == 1, f"{participant}/{metric}: {len(row)} rows"
    return row.iloc[0]


def test_participant_key_matches_numeric_ids_written_differently():
    assert participant_key(229) == "229"
    assert participant_key("0229") == "229"
    assert participant_key("229.0") == "229"
    assert participant_key(" ab-12 ") == "ab-12"


def test_spread_over_days_splits_an_interval_at_midnight():
    out = spread_over_days(
        participant=pd.Series(["1", "1", "1"]),
        start=pd.Series(
            [
                DAY_1 + pd.Timedelta(hours=23),  # 1 h on day 1, 2 h on day 2
                DAY_1 + pd.Timedelta(hours=10),  # no duration: all on its day
                DAY_2 + pd.Timedelta(hours=22),  # ends exactly at midnight
            ]
        ),
        end=pd.Series(
            [
                DAY_2 + pd.Timedelta(hours=2),
                DAY_1 + pd.Timedelta(hours=10),
                DAY_3,
            ]
        ),
        amount=pd.Series([3.0, 5.0, 4.0]),
    )
    by_day = out.set_index("day")["amount"]
    assert by_day.loc[DAY_1] == pytest.approx(1.0 + 5.0)
    assert by_day.loc[DAY_2] == pytest.approx(2.0 + 4.0)
    assert DAY_3 not in by_day.index
    assert by_day.sum() == pytest.approx(12.0)


def test_spread_over_days_covers_whole_days_in_between():
    out = spread_over_days(
        participant=pd.Series(["1"]),
        start=pd.Series([DAY_1 + pd.Timedelta(hours=12)]),
        end=pd.Series([DAY_3 + pd.Timedelta(hours=12)]),
        amount=pd.Series([48.0]),  # 1 unit an hour for 48 hours
    )
    assert out["amount"].tolist() == pytest.approx([12.0, 24.0, 12.0])


def test_extract_from_processed_converts_units_and_sums_days():
    frames = {
        "abc_7": _processed_frame(
            DAY_1 + pd.Timedelta(hours=23, minutes=50),
            [100.0, np.nan, 120.0, 130.0],
            dose_units=[1.0, 0.5, 2.0, np.nan],
            bolus=[1.0, 0.0, 1.5, 0.0],
            carbohydrate_g=[0.0, 30.0, 0.0, 10.0],
            age_years=[41.0, 41.0, 41.0, 41.0],
        )
    }
    extract = extract_from_processed(frames, "abc")

    # The missing reading is left out; the others come back in mg/dL.
    assert extract.glucose["participant"].tolist() == ["7", "7", "7"]
    assert extract.glucose["glucose_mg_dl"].tolist() == pytest.approx(
        [100.0, 120.0, 130.0]
    )
    daily = extract.daily.set_index("day")
    assert daily.loc[DAY_1, "insulin_u"] == pytest.approx(1.5)
    assert daily.loc[DAY_2, "insulin_u"] == pytest.approx(2.0)
    assert daily.loc[DAY_1, "bolus_u"] == pytest.approx(1.0)
    # Basal is what dose_units holds beyond the bolus.
    assert daily.loc[DAY_1, "basal_u"] == pytest.approx(0.5)
    assert daily.loc[DAY_2, "basal_u"] == pytest.approx(0.5)
    assert daily.loc[DAY_2, "carbs_g"] == pytest.approx(10.0)
    assert extract.age_years.loc["7"] == 41.0


def test_extract_from_processed_without_bolus_column_gives_a_total_only():
    frames = {
        "abc_7": _processed_frame(DAY_1, [100.0, 110.0], dose_units=[1.0, 0.5]),
    }
    daily = extract_from_processed(frames, "abc").daily
    assert daily["insulin_u"].tolist() == pytest.approx([1.5])
    assert daily["bolus_u"].isna().all()
    assert daily["basal_u"].isna().all()
    assert daily["carbs_g"].isna().all()


def test_extract_from_processed_rejects_a_foreign_patient_id():
    frames = {"xyz_7": _processed_frame(DAY_1, [100.0])}
    with pytest.raises(ValueError, match="xyz_7"):
        extract_from_processed(frames, "abc")


def test_extract_from_reference_holds_basal_until_the_next_row():
    tables = {
        "cgm": _reference_table(
            [
                ("7", DAY_1 + pd.Timedelta(hours=1), 100.0),
                # The participant's last row of any kind: 04:00 on day 2.
                ("7", DAY_2 + pd.Timedelta(hours=4), 110.0),
            ],
            ["datetime", "cgm"],
        ),
        "basal": _reference_table(
            [
                ("7", DAY_1 + pd.Timedelta(hours=12), 1.0),  # 6 h at 1.0 U/h
                ("7", DAY_1 + pd.Timedelta(hours=18), 2.0),  # 6 h + 2 h at 2.0 U/h
                ("7", DAY_2 + pd.Timedelta(hours=2), 0.5),  # held 2 h to the last row
            ],
            ["datetime", "basal_rate"],
        ),
    }
    daily = extract_from_reference(tables).daily.set_index("day")
    assert daily.loc[DAY_1, "basal_u"] == pytest.approx(6 * 1.0 + 6 * 2.0)
    assert daily.loc[DAY_2, "basal_u"] == pytest.approx(2 * 2.0 + 2 * 0.5)
    # No bolus table: the total is the basal, and bolus and carbs are unknown.
    assert daily.loc[DAY_1, "insulin_u"] == pytest.approx(18.0)
    assert daily["bolus_u"].isna().all()
    assert daily["carbs_g"].isna().all()

    capped = extract_from_reference(
        tables, max_basal_hold=pd.Timedelta(hours=3)
    ).daily.set_index("day")
    # Each rate now stops after 3 h: 3 h at 1.0 and 3 h at 2.0 on day 1.
    assert capped.loc[DAY_1, "basal_u"] == pytest.approx(3 * 1.0 + 3 * 2.0)
    assert capped.loc[DAY_2, "basal_u"] == pytest.approx(2 * 0.5)


def test_extract_from_reference_spreads_extended_boluses_and_shifts_time():
    base = pd.Timestamp("2015-01-01")
    tables = {
        "cgm": _reference_table(
            [(7, base + pd.Timedelta(hours=1), 100.0)], ["datetime", "cgm"]
        ),
        "bolus": _reference_table(
            [
                (7, base + pd.Timedelta(hours=8), 2.0, pd.Timedelta(0)),
                # 4 U over 2 h from 23:00: half on each day.
                (7, base + pd.Timedelta(hours=23), 4.0, pd.Timedelta(hours=2)),
            ],
            ["datetime", "bolus", "delivery_duration"],
        ),
        "carbs": _reference_table(
            [(7, base + pd.Timedelta(hours=8), 45.0)], ["datetime", "carbs"]
        ),
        "age": _reference_table([(7, 33)], ["age"]),
    }
    extract = extract_from_reference(tables, time_shift=DAY_1 - base)

    assert extract.glucose["participant"].tolist() == ["7"]
    assert extract.glucose["datetime"].iloc[0] == DAY_1 + pd.Timedelta(hours=1)
    daily = extract.daily.set_index("day")
    assert daily.loc[DAY_1, "bolus_u"] == pytest.approx(4.0)
    assert daily.loc[DAY_2, "bolus_u"] == pytest.approx(2.0)
    assert daily.loc[DAY_1, "carbs_g"] == pytest.approx(45.0)
    assert daily.loc[DAY_1, "insulin_u"] == pytest.approx(4.0)
    assert extract.age_years.loc["7"] == 33.0


def test_extract_from_reference_needs_the_cgm_table():
    with pytest.raises(ValueError, match="cgm"):
        extract_from_reference({})


def _two_sided_case() -> tuple[Extract, Extract]:
    """Participant 1 on both sides, 2 only in ours, 3 only in the reference."""
    ours = extract_from_processed(
        {
            # Day 1 and day 2; the reference has day 2 and day 3.
            "abc_1": pd.concat(
                [
                    _processed_frame(
                        DAY_1,
                        [100.0, 110.0],
                        dose_units=[9.0, 9.0],
                        bolus=[9.0, 0.0],
                        carbohydrate_g=[50.0, 0.0],
                    ),
                    _processed_frame(
                        DAY_2,
                        [39.0, 100.0, 200.0, 401.0],
                        dose_units=[3.0, 1.0, 1.0, 1.0],
                        bolus=[2.0, 0.0, 0.0, 0.0],
                        carbohydrate_g=[20.0, 0.0, 0.0, 0.0],
                    ),
                ]
            ),
            "abc_2": _processed_frame(DAY_1, [150.0], dose_units=[1.0], bolus=[1.0]),
        },
        "abc",
    )
    reference = extract_from_reference(
        {
            "cgm": _reference_table(
                [
                    ("1", DAY_2 + pd.Timedelta(minutes=1), 40.0),
                    ("1", DAY_2 + pd.Timedelta(minutes=6), 100.0),
                    ("1", DAY_2 + pd.Timedelta(minutes=11), 200.0),
                    ("1", DAY_2 + pd.Timedelta(minutes=16), 400.0),
                    ("1", DAY_2 + pd.Timedelta(minutes=17), 400.0),
                    ("1", DAY_3 + pd.Timedelta(minutes=1), 90.0),
                    ("3", DAY_1 + pd.Timedelta(minutes=1), 120.0),
                ],
                ["datetime", "cgm"],
            ),
            "bolus": _reference_table(
                [
                    ("1", DAY_2 + pd.Timedelta(minutes=2), 1.5, pd.Timedelta(0)),
                    ("1", DAY_3 + pd.Timedelta(minutes=2), 7.0, pd.Timedelta(0)),
                ],
                ["datetime", "bolus", "delivery_duration"],
            ),
            "basal": _reference_table(
                [
                    ("1", DAY_2, 0.25),  # 6 U on day 2, then to the last row on day 3
                ],
                ["datetime", "basal_rate"],
            ),
        }
    )
    return ours, reference


def test_compare_extracts_reports_coverage_per_participant():
    comparison = compare_extracts(*_two_sided_case())
    participants = comparison.participants.set_index("participant")

    assert participants.index.tolist() == ["1", "2", "3"]
    assert participants["in_ours"].tolist() == [True, True, False]
    assert participants["in_reference"].tolist() == [True, False, True]
    assert participants["ours_days"].tolist() == [2, 1, 0]
    assert participants["reference_days"].tolist() == [2, 0, 1]
    assert participants["shared_days"].tolist() == [1, 0, 0]
    assert participants.loc["1", "ours_first_reading"] == DAY_1
    assert participants.loc["1", "reference_last_reading"] == DAY_3 + pd.Timedelta(
        minutes=1
    )


def test_compare_extracts_compares_on_the_shared_days_only():
    comparison = compare_extracts(*_two_sided_case())

    readings = _metric(comparison, "1", "readings")
    assert (readings["ours"], readings["reference"]) == (4.0, 5.0)
    assert readings["difference"] == -1.0
    everything = _metric(comparison, "1", "readings_all_days")
    assert (everything["ours"], everything["reference"]) == (6.0, 6.0)

    # 39 and 401 are outside the reportable range; 40 and 400 are not.
    low = _metric(comparison, "1", "readings_below_40_mg_dl")
    assert (low["ours"], low["reference"]) == (1.0, 0.0)
    high = _metric(comparison, "1", "readings_above_400_mg_dl")
    assert (high["ours"], high["reference"]) == (1.0, 0.0)

    mean = _metric(comparison, "1", "glucose_mean_mg_dl")
    assert mean["ours"] == pytest.approx((39 + 100 + 200 + 401) / 4)
    assert mean["reference"] == pytest.approx((40 + 100 + 200 + 400 + 400) / 5)
    in_range = _metric(comparison, "1", "pct_70_to_180_mg_dl")
    assert in_range["ours"] == pytest.approx(25.0)
    assert in_range["reference"] == pytest.approx(20.0)

    # Day 2 only: the 18 U of day 1 and the 7 U of day 3 are left out.
    insulin = _metric(comparison, "1", "insulin_u")
    assert insulin["ours"] == pytest.approx(6.0)
    assert insulin["reference"] == pytest.approx(1.5 + 0.25 * 24)
    bolus = _metric(comparison, "1", "bolus_u_per_day")
    assert (bolus["ours"], bolus["reference"]) == pytest.approx((2.0, 1.5))
    basal = _metric(comparison, "1", "basal_u_per_day")
    assert (basal["ours"], basal["reference"]) == pytest.approx((4.0, 6.0))
    assert basal["difference"] == pytest.approx(-2.0)
    # The reference has no carbohydrate table.
    carbs = _metric(comparison, "1", "carbs_g")
    assert carbs["ours"] == pytest.approx(20.0)
    assert np.isnan(carbs["reference"])
    assert np.isnan(carbs["difference"])

    # All days, each side on its own.
    insulin_all = _metric(comparison, "1", "insulin_u_all_days")
    assert insulin_all["ours"] == pytest.approx(24.0)


def test_compare_extracts_keeps_participants_one_side_has():
    comparison = compare_extracts(*_two_sided_case())

    ours_only = _metric(comparison, "2", "readings_all_days")
    assert ours_only["ours"] == 1.0
    assert np.isnan(ours_only["reference"])
    reference_only = _metric(comparison, "3", "days")
    assert np.isnan(reference_only["ours"])
    assert reference_only["reference"] == 1.0
    # No shared day, so nothing to compare.
    assert np.isnan(_metric(comparison, "2", "readings")["ours"])


def test_summarize_sums_amounts_and_takes_the_median_of_the_rest():
    comparison = compare_extracts(*_two_sided_case())
    summary = summarize(comparison).set_index("metric")

    days = summary.loc["days"]
    assert days["aggregate"] == "sum"
    assert (days["ours"], days["reference"]) == (3.0, 3.0)
    assert days["participants"] == 1

    readings = summary.loc["readings"]
    assert (readings["ours"], readings["reference"]) == (4.0, 5.0)
    assert readings["difference_pct"] == pytest.approx(-20.0)
    assert readings["largest_difference"] == -1.0
    assert readings["largest_difference_participant"] == "1"

    mean = summary.loc["glucose_mean_mg_dl"]
    assert mean["aggregate"] == "median"
    assert mean["ours"] == pytest.approx(185.0)
    assert mean["participant_difference_median"] == pytest.approx(185.0 - 228.0)

    report = format_report(comparison, summarize(comparison))
    assert "| GlucoFoundry only | 1 |" in report
    assert "| BabelBetes only | 1 |" in report
    assert "| Shared days | 1 |" in report
    assert "basal_u_per_day" in report


def test_summarize_compares_the_same_participants_on_both_sides():
    """A participant whose carbohydrates only one side has does not move the figures."""

    def _cgm(participant: str) -> tuple:
        return (participant, DAY_1 + pd.Timedelta(minutes=1), 100.0)

    ours = extract_from_processed(
        {
            "abc_1": _processed_frame(DAY_1, [100.0], carbohydrate_g=[40.0]),
            "abc_2": _processed_frame(DAY_1, [100.0], carbohydrate_g=[1000.0]),
        },
        "abc",
    )
    reference = extract_from_reference(
        {
            "cgm": _reference_table([_cgm("1"), _cgm("2")], ["datetime", "cgm"]),
            "carbs": _reference_table([("1", DAY_1, 50.0)], ["datetime", "carbs"]),
            "bolus": _reference_table(
                [("1", DAY_1, 3.0, pd.Timedelta(0))],
                ["datetime", "bolus", "delivery_duration"],
            ),
        }
    )
    summary = summarize(compare_extracts(ours, reference)).set_index("metric")

    carbs = summary.loc["carbs_g"]
    assert (carbs["ours"], carbs["reference"]) == (40.0, 50.0)
    assert carbs["difference"] == -10.0
    assert carbs["participants"] == 1
    per_day = summary.loc["carbs_g_per_day"]
    assert (per_day["ours"], per_day["reference"]) == (40.0, 50.0)
    # Coverage metrics describe each side with everyone it has.
    assert summary.loc["carbs_g_all_days", "ours"] == 1040.0
    # A quantity only one side has is still shown, without a difference.
    assert summary.loc["bolus_u", "reference"] == 3.0
    assert np.isnan(summary.loc["bolus_u", "ours"])
    assert np.isnan(summary.loc["bolus_u", "difference"])


def test_identical_sides_have_no_difference():
    times = pd.date_range(DAY_1, periods=288 * 2, freq="5min")
    mg_dl = 100.0 + 50.0 * np.sin(np.arange(len(times)) / 20.0)
    basal_per_step = 0.9 / 12
    ours = extract_from_processed(
        {
            "abc_5": pd.DataFrame(
                {
                    "bg_mM": mg_dl / MGDL_PER_MMOL,
                    "dose_units": basal_per_step,
                    "bolus": 0.0,
                    "carbohydrate_g": 0.0,
                },
                index=times.rename("datetime"),
            )
        },
        "abc",
    )
    reference = extract_from_reference(
        {
            "cgm": pd.DataFrame({"patient_id": "5", "datetime": times, "cgm": mg_dl}),
            "basal": _reference_table([("5", DAY_1, 0.9)], ["datetime", "basal_rate"]),
        }
    )
    metrics = compare_extracts(ours, reference).metrics.set_index("metric")

    for name in ("readings", "glucose_mean_mg_dl", "glucose_p95_mg_dl", "days"):
        assert metrics.loc[name, "difference"] == pytest.approx(0.0, abs=1e-9)
    # The last rate is held to the last reading, 5 minutes short of two days.
    assert metrics.loc["insulin_u", "ours"] == pytest.approx(0.9 * 48)
    assert metrics.loc["insulin_u", "reference"] == pytest.approx(0.9 * (48 - 1 / 12))


def _write_reference_store(root: Path) -> None:
    """Write tables the way BabelBetes' data_store.save does."""
    cgm = pd.DataFrame(
        {
            "patient_id": ["7", "7", "8"],
            "datetime": [DAY_1, DAY_1 + pd.Timedelta(minutes=5), DAY_1],
            "cgm": [100.0, 105.0, 90.0],
            "study_name": "StudyA",
        }
    )
    other = cgm.assign(study_name="StudyB", cgm=300.0)
    bolus = pd.DataFrame(
        {
            "patient_id": ["7"],
            "datetime": [DAY_1],
            "bolus": [2.0],
            "delivery_duration": [pd.Timedelta(0)],
            "study_name": "StudyA",
        }
    )
    for name, table in (("cgm", pd.concat([cgm, other])), ("bolus", bolus)):
        table.to_parquet(
            root / name, index=False, partition_cols=["study_name", "patient_id"]
        )


def test_load_reference_tables_reads_one_study(tmp_path: Path):
    _write_reference_store(tmp_path)

    tables = load_reference_tables(tmp_path, "StudyA")
    assert sorted(tables) == ["bolus", "cgm"]
    assert sorted(tables["cgm"]["cgm"]) == [90.0, 100.0, 105.0]
    assert "study_name" not in tables["cgm"].columns

    extract = extract_from_reference(tables)
    assert sorted(extract.glucose["participant"].unique()) == ["7", "8"]
    assert extract.daily["bolus_u"].tolist() == pytest.approx([2.0])


def test_load_reference_tables_names_the_studies_it_found(tmp_path: Path):
    _write_reference_store(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"StudyA.*StudyB"):
        load_reference_tables(tmp_path, "Missing")


def test_script_writes_the_report_and_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    from scripts.data_processing import compare_with_babelbetes as script

    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    _write_reference_store(reference_dir)

    class _Loader:
        processed_data = {
            # Our clock starts five years after the reference's.
            "bro_7": _processed_frame(
                pd.Timestamp("2025-01-01"), [100.0, 105.0], dose_units=[2.0, 0.0]
            )
        }

    monkeypatch.setattr(script, "get_loader", lambda name, use_cached: _Loader())
    output_dir = tmp_path / "out"
    code = script.main(
        [
            "--dataset",
            "brown_2019",
            "--study",
            "StudyA",
            "--reference-dir",
            str(reference_dir),
            "--ours-base-date",
            "2025-01-01",
            "--reference-base-date",
            "2020-01-01",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert code == 0
    printed = capsys.readouterr().out
    assert "`brown_2019` against BabelBetes `StudyA`" in printed
    assert "| Both | 1 |" in printed
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "metrics.csv",
        "participants.csv",
        "report.md",
        "summary.csv",
    ]
    summary = pd.read_csv(output_dir / "summary.csv").set_index("metric")
    assert summary.loc["readings", "difference"] == 0.0
    assert summary.loc["insulin_u", "ours"] == pytest.approx(2.0)
    assert summary.loc["insulin_u", "reference"] == pytest.approx(2.0)


def test_script_needs_both_base_dates(tmp_path: Path):
    from scripts.data_processing import compare_with_babelbetes as script

    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--dataset",
                "brown_2019",
                "--study",
                "StudyA",
                "--reference-dir",
                str(tmp_path),
                "--ours-base-date",
                "2025-01-01",
            ]
        )
