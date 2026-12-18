"""Regression tests for HoldoutManager split outputs."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data.versioning.holdout_config import (
    HoldoutConfig,
    HoldoutType,
    PatientHoldoutConfig,
    TemporalHoldoutConfig,
)
from src.data.versioning.holdout_manager import HoldoutManager


def _patient_frame(patient_id: str, values: list[int]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(values), freq="h", name="datetime")
    return pd.DataFrame(
        {"patient_id": patient_id, "bg": values},
        index=index,
    ).iloc[::-1]


def _expected_frame(
    rows: list[tuple[str, pd.Timestamp, int]],
) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["patient_id", "datetime", "bg"])[
        ["datetime", "patient_id", "bg"]
    ]


def test_temporal_split_preserves_rows_and_adjustment_metadata() -> None:
    data = {
        "p_skip": _patient_frame("p_skip", [10]),
        "p_too_short_after_adjustment": _patient_frame(
            "p_too_short_after_adjustment", [30, 31, 32]
        ),
        "p_adjust": _patient_frame("p_adjust", [60, 61, 62, 63, 64, 65]),
        "p_regular": _patient_frame("p_regular", [80, 81, 82, 83, 84, 85, 86, 87]),
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.TEMPORAL,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.25,
                min_train_samples=2,
                min_holdout_samples=2,
            ),
        )
    )

    train, holdout = manager.split_data(data, time_col="datetime")

    def rows(
        patient_id: str, values: list[int], start_hour: int = 0
    ) -> list[tuple[str, pd.Timestamp, int]]:
        return [
            (
                patient_id,
                pd.Timestamp("2024-01-01") + pd.Timedelta(hours=start_hour + i),
                value,
            )
            for i, value in enumerate(values)
        ]

    assert_frame_equal(
        train,
        _expected_frame(
            rows("p_adjust", [60, 61, 62, 63])
            + rows("p_regular", [80, 81, 82, 83, 84, 85])
        ),
    )
    assert_frame_equal(
        holdout,
        _expected_frame(
            rows("p_adjust", [64, 65], start_hour=4)
            + rows("p_regular", [86, 87], start_hour=6)
        ),
    )
    assert manager.get_split_metadata() == {
        "skipped_patients": {
            "p_skip": "Only 1 training samples (min: 2), total samples: 1",
            "p_too_short_after_adjustment": (
                "After holdout adjustment: only 1 training samples "
                "(min: 2), total samples: 3"
            ),
        },
        "adjusted_patients": {
            "p_adjust": (
                "Holdout adjusted from 1 to 2 samples (training reduced "
                "from 5 to 4), total samples: 6"
            )
        },
        "nan_patient_id_filled": 0,
    }


def test_patient_split_preserves_seeded_selection_and_order() -> None:
    data = {
        patient_id: _patient_frame(patient_id, [index, index + 10])
        for index, patient_id in enumerate(["p0", "p1", "p2", "p3", "p4"])
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.PATIENT_BASED,
            patient_config=PatientHoldoutConfig(
                holdout_percentage=0.4,
                min_train_patients=1,
                min_holdout_patients=1,
                random_seed=42,
            ),
        )
    )

    train, holdout = manager.split_data(data)

    assert manager.get_train_patients() == ["p0", "p2", "p3"]
    assert manager.get_holdout_patients() == ["p1", "p4"]
    assert_frame_equal(
        train,
        _expected_frame(
            [
                ("p0", pd.Timestamp("2024-01-01") + pd.Timedelta(hours=1 - i), value)
                for i, value in enumerate([10, 0])
            ]
            + [
                ("p2", pd.Timestamp("2024-01-01") + pd.Timedelta(hours=1 - i), value)
                for i, value in enumerate([12, 2])
            ]
            + [
                ("p3", pd.Timestamp("2024-01-01") + pd.Timedelta(hours=1 - i), value)
                for i, value in enumerate([13, 3])
            ]
        ),
    )
    assert_frame_equal(
        holdout,
        _expected_frame(
            [
                ("p1", pd.Timestamp("2024-01-01") + pd.Timedelta(hours=1 - i), value)
                for i, value in enumerate([11, 1])
            ]
            + [
                ("p4", pd.Timestamp("2024-01-01") + pd.Timedelta(hours=1 - i), value)
                for i, value in enumerate([14, 4])
            ]
        ),
    )


def test_hybrid_split_keeps_temporal_then_patient_holdout_order() -> None:
    data = {
        patient_id: _patient_frame(patient_id, list(range(index * 10, index * 10 + 4)))
        for index, patient_id in enumerate(["p0", "p1", "p2", "p3", "p4"])
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.HYBRID,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.25,
                min_train_samples=2,
                min_holdout_samples=1,
            ),
            patient_config=PatientHoldoutConfig(
                holdout_patients=["p4", "p1"],
                min_train_patients=1,
                min_holdout_patients=1,
            ),
        )
    )

    train, holdout = manager.split_data(data, time_col="datetime")

    assert manager.get_train_patients() == ["p0", "p2", "p3"]
    assert manager.get_holdout_patients() == ["p4", "p1"]
    assert_frame_equal(
        train,
        _expected_frame(
            [
                (patient_id, pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i), value)
                for patient_id, start in [("p0", 0), ("p2", 20), ("p3", 30)]
                for i, value in enumerate([start, start + 1, start + 2])
            ]
        ),
    )
    assert_frame_equal(
        holdout,
        _expected_frame(
            [
                (
                    patient_id,
                    pd.Timestamp("2024-01-01") + pd.Timedelta(hours=3),
                    start + 3,
                )
                for patient_id, start in [("p0", 0), ("p2", 20), ("p3", 30)]
            ]
            + [
                (
                    patient_id,
                    pd.Timestamp("2024-01-01") + pd.Timedelta(hours=3 - i),
                    value,
                )
                for patient_id, start in [("p4", 40), ("p1", 10)]
                for i, value in enumerate([start + 3, start + 2, start + 1, start])
            ]
        ),
    )


def test_hybrid_split_propagates_temporal_skip_metadata() -> None:
    data = {
        "p0": _patient_frame("p0", [0]),
        "p1": _patient_frame("p1", [10, 11, 12, 13]),
        "p2": _patient_frame("p2", [20, 21, 22, 23]),
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.HYBRID,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.25,
                min_train_samples=2,
                min_holdout_samples=1,
            ),
            patient_config=PatientHoldoutConfig(
                holdout_patients=["p2"],
                min_train_patients=1,
                min_holdout_patients=1,
            ),
        )
    )

    train, holdout = manager.split_data(data, time_col="datetime")

    assert manager.get_split_metadata()["skipped_patients"] == {
        "p0": "Only 1 training samples (min: 2), total samples: 1"
    }
    assert train["patient_id"].unique().tolist() == ["p1"]
    assert holdout["patient_id"].unique().tolist() == ["p1", "p2"]


def test_temporal_split_keeps_unnamed_datetime_index_column_name() -> None:
    data = {
        patient_id: pd.DataFrame(
            {"patient_id": patient_id, "bg": values},
            index=pd.date_range("2024-01-01", periods=2, freq="h")[::-1],
        )
        for patient_id, values in [("p0", [0, 1]), ("p1", [10, 11])]
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.TEMPORAL,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.5,
                min_train_samples=1,
                min_holdout_samples=1,
            ),
        )
    )

    train, holdout = manager.split_data(data, time_col="datetime")

    assert_frame_equal(
        train,
        pd.DataFrame(
            {
                "index": [pd.Timestamp("2024-01-01")] * 2,
                "patient_id": ["p0", "p1"],
                "bg": [1, 11],
            }
        ),
    )
    assert_frame_equal(
        holdout,
        pd.DataFrame(
            {
                "index": [pd.Timestamp("2024-01-01 01:00")] * 2,
                "patient_id": ["p0", "p1"],
                "bg": [0, 10],
            }
        ),
    )


def test_temporal_split_falls_back_for_mixed_schemas() -> None:
    data = {
        "p0": pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02", "2024-01-01"]),
                "bg": [20, 10],
            }
        ),
        "p1": pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "other": [30, 31],
            }
        ),
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.TEMPORAL,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.5,
                min_train_samples=1,
                min_holdout_samples=1,
            ),
        )
    )

    train, holdout = manager.split_data(data, time_col="datetime")

    assert list(train.columns) == ["index", "datetime", "bg", "other"]
    assert list(holdout.columns) == ["index", "datetime", "bg", "other"]
    assert train["bg"].iloc[0] == 10
    assert holdout["bg"].iloc[0] == 20
    assert train["other"].dropna().tolist() == [30]
    assert holdout["other"].dropna().tolist() == [31]


def test_temporal_split_falls_back_for_duplicate_sort_keys() -> None:
    data = {
        "p0": pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01"]),
                "bg": [20, 10, 11],
            }
        )
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.TEMPORAL,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.34,
                min_train_samples=1,
                min_holdout_samples=1,
            ),
        )
    )

    train, holdout = manager.split_data(data, time_col="datetime")

    assert train["bg"].tolist() == [10, 11]
    assert holdout["bg"].tolist() == [20]


@pytest.mark.parametrize("holdout_type", list(HoldoutType))
@pytest.mark.parametrize(
    "index_layout",
    [
        "multi",
        "index_column",
        "empty_name",
        "zero_name",
        "nullable",
        "categorical",
        "reserved_name",
    ],
)
def test_splits_preserve_index_schema(
    holdout_type: HoldoutType, index_layout: str
) -> None:
    data = {}
    for patient_id in ["p0", "p1"]:
        frame = pd.DataFrame(
            {
                "patient_id": [patient_id] * 4,
                "time": [3, 1, 4, 2],
                "bg": [30, 10, 40, 20],
            }
        )
        if index_layout == "multi":
            frame.index = pd.MultiIndex.from_tuples(
                [("a", 3), ("a", 1), ("b", 4), ("b", 2)],
                names=["visit", "sample"],
            )
        elif index_layout == "index_column":
            frame["index"] = [5, 6, 7, 8]
        elif index_layout == "empty_name":
            frame.index.name = ""
        elif index_layout == "zero_name":
            frame.index.name = 0
        elif index_layout == "nullable":
            frame.index = pd.Index([3, None, 4, 2], dtype="Int64")
        elif index_layout == "reserved_name":
            frame.index.name = "_holdout_patient_order"
        else:
            frame.index = pd.CategoricalIndex(["c", "a", "d", "b"])
        data[patient_id] = frame

    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=holdout_type,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.5,
                min_train_samples=1,
                min_holdout_samples=1,
            ),
            patient_config=PatientHoldoutConfig(
                holdout_patients=["p1"],
                min_train_patients=1,
                min_holdout_patients=1,
            ),
        )
    )
    temporal_patients = ["p0", "p1"] if holdout_type == HoldoutType.TEMPORAL else ["p0"]
    if holdout_type == HoldoutType.PATIENT_BASED:
        expected_train = data["p0"].reset_index()
        expected_holdout = data["p1"].reset_index()
    else:
        expected_train = pd.concat(
            [
                data[p].sort_values("time").iloc[:2].reset_index()
                for p in temporal_patients
            ],
            ignore_index=True,
        )
        holdout_frames = [
            data[p].sort_values("time").iloc[2:].reset_index()
            for p in temporal_patients
        ]
        if holdout_type == HoldoutType.HYBRID:
            holdout_frames.append(data["p1"].reset_index())
        expected_holdout = pd.concat(holdout_frames, ignore_index=True)

    train, holdout = manager.split_data(data)

    assert_frame_equal(train, expected_train)
    assert_frame_equal(holdout, expected_holdout)
    assert all(manager.validate_split(train, holdout).values())


def test_hybrid_custom_patient_column_preserves_default_id_fill_and_metadata() -> None:
    data = {
        p: pd.DataFrame(
            {
                "subject": [p, None, p, p],
                "patient_id": [p, p, None, p],
                "time": [0, 1, 2, 3],
            }
        )
        for p in ["p0", "p1"]
    }
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.HYBRID,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.5,
                min_train_samples=1,
                min_holdout_samples=1,
            ),
            patient_config=PatientHoldoutConfig(
                holdout_patients=["p1"],
                min_train_patients=1,
                min_holdout_patients=1,
            ),
        )
    )

    train, holdout = manager.split_data(data, patient_col="subject")

    assert manager.get_split_metadata()["nan_patient_id_filled"] == 2
    for p, frame in data.items():
        assert frame["subject"].tolist() == [p] * 4
        assert frame["patient_id"].tolist() == [p] * 4
    assert not train["patient_id"].isna().any()
    assert not holdout["patient_id"].isna().any()


def test_temporal_split_all_skipped_returns_schema_less_empty_frames() -> None:
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=HoldoutType.TEMPORAL,
            temporal_config=TemporalHoldoutConfig(
                holdout_percentage=0.5,
                min_train_samples=3,
                min_holdout_samples=1,
            ),
        )
    )

    train, holdout = manager.split_data(
        {"p0": _patient_frame("p0", [1]), "p1": _patient_frame("p1", [])}
    )

    assert_frame_equal(train, pd.DataFrame())
    assert_frame_equal(holdout, pd.DataFrame())
    assert list(manager.get_split_metadata()["skipped_patients"]) == ["p0", "p1"]


@pytest.mark.parametrize(
    "holdout_type", [HoldoutType.PATIENT_BASED, HoldoutType.HYBRID]
)
def test_patient_selection_still_rejects_insufficient_training_patients(
    holdout_type: HoldoutType,
) -> None:
    manager = HoldoutManager(
        HoldoutConfig(
            dataset_name="golden",
            holdout_type=holdout_type,
            temporal_config=TemporalHoldoutConfig(
                min_train_samples=1, min_holdout_samples=1
            ),
            patient_config=PatientHoldoutConfig(
                holdout_patients=["p0"],
                min_train_patients=1,
                min_holdout_patients=1,
            ),
        )
    )

    with pytest.raises(ValueError, match="Not enough training patients: 0"):
        manager.split_data({"p0": _patient_frame("p0", [1, 2])})


def _config_for(holdout_type: HoldoutType) -> HoldoutConfig:
    return HoldoutConfig(
        dataset_name="golden",
        holdout_type=holdout_type,
        temporal_config=TemporalHoldoutConfig(
            holdout_percentage=0.25, min_train_samples=2, min_holdout_samples=1
        ),
        patient_config=PatientHoldoutConfig(
            holdout_patients=["p4", "p1"],
            min_train_patients=1,
            min_holdout_patients=1,
        ),
    )


def _golden_data(*, homogeneous: bool = True) -> dict[str, pd.DataFrame]:
    data = {
        patient_id: _patient_frame(patient_id, list(range(index * 10, index * 10 + 4)))
        for index, patient_id in enumerate(["p0", "p1", "p2", "p3", "p4"])
    }
    if not homogeneous:  # forces the per-patient (non-vectorized) temporal path
        data["p3"] = data["p3"].assign(extra=1.0)
    return data


@pytest.mark.parametrize("homogeneous", [True, False])
@pytest.mark.parametrize(
    "holdout_type",
    [HoldoutType.TEMPORAL, HoldoutType.PATIENT_BASED, HoldoutType.HYBRID],
)
def test_train_only_split_matches_full_split_without_building_holdout(
    holdout_type: HoldoutType, homogeneous: bool
) -> None:
    full = HoldoutManager(_config_for(holdout_type))
    expected_train, expected_holdout = full.split_data(
        _golden_data(homogeneous=homogeneous), time_col="datetime"
    )
    assert len(expected_holdout) > 0

    manager = HoldoutManager(_config_for(holdout_type))
    concatenated: list[list[str]] = []
    original = manager._concat_patient_frames

    def spy(patient_data, patient_ids):
        concatenated.append(list(patient_ids))
        return original(patient_data, patient_ids)

    manager._concat_patient_frames = spy  # type: ignore[method-assign]
    train, holdout = manager.split_data(
        _golden_data(homogeneous=homogeneous),
        time_col="datetime",
        include_holdout=False,
    )

    assert_frame_equal(train, expected_train)
    assert holdout.empty
    assert all("p1" not in ids and "p4" not in ids for ids in concatenated)
    assert manager.get_split_metadata() == full.get_split_metadata()
    assert all(manager.validate_train_split(train).values())


def test_validate_train_split_flags_holdout_patients_in_training() -> None:
    manager = HoldoutManager(_config_for(HoldoutType.HYBRID))
    train, _ = manager.split_data(
        _golden_data(), time_col="datetime", include_holdout=False
    )
    leaked = pd.concat([train, train.assign(patient_id="p4")], ignore_index=True)
    assert manager.validate_train_split(leaked)["no_overlap"] is False
    assert manager.validate_train_split(train.iloc[0:0])["train_not_empty"] is False
