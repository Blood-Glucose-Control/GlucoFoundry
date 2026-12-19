from pathlib import Path

import pandas as pd
import pytest

from src.data.cache_manager import CacheManager
from src.data.diabetes_datasets.metabonet import metabonet as metabonet_module
from src.data.diabetes_datasets.metabonet.metabonet import MetabonetDataLoader


def _write_metabonet_split_files(raw_path: Path) -> None:
    raw_path.mkdir(parents=True, exist_ok=True)

    train_df = pd.DataFrame(
        {
            "id": [101, 101, 202],
            "date": [
                "2024-01-01 00:00:00",
                "2024-01-01 00:05:00",
                "2024-01-02 00:00:00",
            ],
            "CGM": [180, 181, 190],
            "carbs": [10, 0, 15],
            "age": [30, 30, 40],
            "age_of_diagnosis": [12, 12, 20],
            "source_file": ["cohort_a.csv", "cohort_a.csv", "cohort_b.csv"],
            "treatment_group": ["A", "A", "B"],
            "ethnicity": ["eth_a", "eth_a", "eth_b"],
            "is_test": [False, False, False],
            "cgm_device": ["dexcom_g6", "dexcom_g6", "libre_2"],
            "subject_split_across_traintest": [False, False, True],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [101, 202],
            "date": ["2024-02-01 00:00:00", "2024-02-02 00:00:00"],
            "CGM": [175, 188],
            "row_id": ["seg_a", "seg_b"],
            "source_file": ["cohort_a.csv", "cohort_b.csv"],
        }
    )

    train_df.to_parquet(raw_path / "train.parquet", index=False)
    test_df.to_parquet(raw_path / "test.parquet", index=False)


def test_metabonet_loader_processes_train_cache_without_load_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    raw_path = cache_manager.get_absolute_path_by_type("metabonet", "raw")
    policy_root = cache_manager.get_absolute_path_by_type("metabonet", "processed")
    policy_root.mkdir(parents=True, exist_ok=True)
    # A pre-snapshot cache is ignored, not read or deleted.
    pd.DataFrame({"patient_id": ["stale"]}).to_csv(
        policy_root / "540_static_covariates.csv", index=False
    )
    _write_metabonet_split_files(raw_path)

    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)

    loader = MetabonetDataLoader(
        use_cached=True,
        load_all=False,
        eager_load_test_data=False,
    )

    assert loader.processed_data == {}

    snapshot = cache_manager.current_snapshot("metabonet")
    assert snapshot is not None
    assert snapshot.layout == metabonet_module.METABONET_SNAPSHOT_LAYOUT
    assert snapshot.patient_count == 2
    assert snapshot.extra == {"split_static_covariates": True}
    assert "bg_mM" in snapshot.manifest["columns"]
    processed_path = snapshot.path
    partitions_path = processed_path / metabonet_module.PROCESSED_PATIENT_PARQUET_DIR
    cached_patient_partitions = sorted(
        path.name for path in partitions_path.iterdir() if path.is_dir()
    )
    assert len(cached_patient_partitions) == 2
    partition_patient_id_prefixes = sorted(
        partition_name[len("patient_id=") :].split("_", 1)[0]
        for partition_name in cached_patient_partitions
    )
    assert partition_patient_id_prefixes == ["101", "202"]
    for partition_name in cached_patient_partitions:
        partition_path = partitions_path / partition_name
        assert sorted(path.name for path in partition_path.glob("*.parquet"))
    static_covariates_df = pd.read_csv(
        processed_path / metabonet_module.STATIC_COVARIATES_FILE
    )
    piecewise_covariates_df = pd.read_parquet(
        processed_path / metabonet_module.PIECEWISE_STATIC_COVARIATES_FILE
    )
    assert (policy_root / "540_static_covariates.csv").exists()
    assert not (processed_path / "540_static_covariates.csv").exists()
    static_patient_id_prefixes = sorted(
        {
            patient_id.split("_", 1)[0]
            for patient_id in static_covariates_df["patient_id"].astype(str)
        }
    )
    assert static_patient_id_prefixes == ["101", "202"]
    assert "age" in static_covariates_df.columns
    assert "cgm_device" not in static_covariates_df.columns
    assert "treatment_group" in static_covariates_df.columns
    assert "ethnicity" in static_covariates_df.columns
    assert "is_test" in static_covariates_df.columns
    assert set(piecewise_covariates_df["covariate"]) == {
        "cgm_device",
        "subject_split_across_traintest",
    }
    assert "value_type" in piecewise_covariates_df.columns
    assert loader.piecewise_static_covariates is not None


def test_metabonet_loader_load_all_materializes_processed_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    raw_path = cache_manager.get_absolute_path_by_type("metabonet", "raw")
    _write_metabonet_split_files(raw_path)

    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)

    loader = MetabonetDataLoader(
        use_cached=False,
        load_all=True,
        eager_load_test_data=False,
    )

    assert loader.processed_data is not None
    assert len(loader.processed_data) == 2
    patient_id_prefixes = sorted(
        patient_id.split("_", 1)[0] for patient_id in loader.processed_data
    )
    assert patient_id_prefixes == ["101", "202"]
    patient_101_id = next(
        patient_id
        for patient_id in loader.processed_data
        if patient_id.split("_", 1)[0] == "101"
    )
    assert "bg_mM" in loader.processed_data[patient_101_id].columns
    assert "age" not in loader.processed_data[patient_101_id].columns
    assert "treatment_group" not in loader.processed_data[patient_101_id].columns
    assert "cgm_device" not in loader.processed_data[patient_101_id].columns


def test_metabonet_persists_patient_tables_on_cache_hit_and_drops_on_reprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    _write_metabonet_split_files(
        cache_manager.get_absolute_path_by_type("metabonet", "raw")
    )
    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)
    kwargs = {"load_all": True, "eager_load_test_data": False}

    MetabonetDataLoader(use_cached=False, **kwargs)
    cached = MetabonetDataLoader(use_cached=True, **kwargs)
    assert cached._cache_generation is not None
    _ = cached.patient_demographics
    key = cached._patient_tables_key()
    assert cache_manager.load_patient_tables("metabonet", key) is not None

    fresh = MetabonetDataLoader(use_cached=False, **kwargs)
    assert fresh._cache_generation is None
    assert cache_manager.load_patient_tables("metabonet", key) is None


def test_metabonet_skips_table_persistence_when_reprocessed_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    _write_metabonet_split_files(
        cache_manager.get_absolute_path_by_type("metabonet", "raw")
    )
    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)
    kwargs = {"load_all": True, "eager_load_test_data": False}
    MetabonetDataLoader(use_cached=False, **kwargs)

    read_cache = MetabonetDataLoader._load_cached_processed_data

    def _read_while_reprocessed(self, *args):
        cache_manager.invalidate_patient_tables("metabonet")
        return read_cache(self, *args)

    monkeypatch.setattr(
        MetabonetDataLoader, "_load_cached_processed_data", _read_while_reprocessed
    )
    loader = MetabonetDataLoader(use_cached=True, **kwargs)
    assert loader.processed_data
    assert loader._cache_generation is None


def test_metabonet_loader_load_test_data_returns_nested_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    raw_path = cache_manager.get_absolute_path_by_type("metabonet", "raw")
    _write_metabonet_split_files(raw_path)

    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)

    loader = MetabonetDataLoader(
        use_cached=True,
        load_all=False,
        eager_load_test_data=False,
    )

    nested_test_data = loader.load_test_data(use_cached=False)

    assert len(nested_test_data) == 2
    patient_id_prefixes = sorted(
        patient_id.split("_", 1)[0] for patient_id in nested_test_data
    )
    assert patient_id_prefixes == ["101", "202"]
    patient_101_id = next(
        patient_id
        for patient_id in nested_test_data
        if patient_id.split("_", 1)[0] == "101"
    )
    assert set(nested_test_data[patient_101_id]) == {"seg_a"}
    assert "bg_mM" in nested_test_data[patient_101_id]["seg_a"].columns


def test_metabonet_loader_uses_fixed_static_covariate_column_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    raw_path = cache_manager.get_absolute_path_by_type("metabonet", "raw")
    raw_path.mkdir(parents=True, exist_ok=True)

    train_df = pd.DataFrame(
        {
            "id": [101, 101, 202],
            "date": [
                "2024-01-01 00:00:00",
                "2024-01-01 00:05:00",
                "2024-01-02 00:00:00",
            ],
            "CGM": [180, 181, 190],
            "age": [30, 31, 40],
            "age_of_diagnosis": [12, 12, 20],
            "source_file": ["cohort_a.csv", "cohort_a.csv", "cohort_b.csv"],
            "treatment_group": ["A", "A", "B"],
            "cgm_device": ["dexcom_g6", "dexcom_g7", "libre_2"],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [101, 202],
            "date": ["2024-02-01 00:00:00", "2024-02-02 00:00:00"],
            "CGM": [175, 188],
            "row_id": ["seg_a", "seg_b"],
            "source_file": ["cohort_a.csv", "cohort_b.csv"],
        }
    )
    train_df.to_parquet(raw_path / "train.parquet", index=False)
    test_df.to_parquet(raw_path / "test.parquet", index=False)

    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)

    loader = MetabonetDataLoader(
        use_cached=False,
        load_all=True,
        eager_load_test_data=False,
    )

    patient_101_id = next(
        patient_id
        for patient_id in loader.processed_data
        if patient_id.split("_", 1)[0] == "101"
    )
    patient_df = loader.processed_data[patient_101_id]
    assert "age" not in patient_df.columns
    assert "age_of_diagnosis" not in patient_df.columns
    assert "treatment_group" not in patient_df.columns
    assert "cgm_device" not in patient_df.columns
    snapshot = cache_manager.current_snapshot("metabonet")
    assert snapshot is not None
    static_covariates_df = pd.read_csv(
        snapshot.path / metabonet_module.STATIC_COVARIATES_FILE
    )
    piecewise_covariates_df = pd.read_parquet(
        snapshot.path / metabonet_module.PIECEWISE_STATIC_COVARIATES_FILE
    )
    patient_101_static = static_covariates_df.loc[
        static_covariates_df["patient_id"].astype(str) == patient_101_id
    ]
    assert patient_101_static["age"].iloc[0] == 30
    assert patient_101_static["age_of_diagnosis"].iloc[0] == 12
    assert patient_101_static["treatment_group"].iloc[0] == "A"

    patient_101_piecewise = piecewise_covariates_df.loc[
        (piecewise_covariates_df["patient_id"].astype(str) == patient_101_id)
        & (piecewise_covariates_df["covariate"] == "cgm_device")
    ].sort_values("start_datetime")
    assert patient_101_piecewise["value"].tolist() == ["dexcom_g6", "dexcom_g7"]
    assert patient_101_piecewise["end_datetime"].isna().sum() == 1


def test_metabonet_loader_keep_columns_always_includes_required_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    raw_path = cache_manager.get_absolute_path_by_type("metabonet", "raw")
    _write_metabonet_split_files(raw_path)

    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)

    loader = MetabonetDataLoader(
        keep_columns=["carbs"],
        use_cached=False,
        load_all=True,
        eager_load_test_data=False,
    )

    patient_101_id = next(
        patient_id
        for patient_id in loader.processed_data
        if patient_id.split("_", 1)[0] == "101"
    )
    patient_df = loader.processed_data[patient_101_id]
    assert "carbs" in patient_df.columns
    assert "patient_id" in patient_df.columns
    assert "bg_mM" in patient_df.columns
    assert isinstance(patient_df.index, pd.DatetimeIndex)


def test_metabonet_loader_drops_all_null_static_columns_and_is_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    raw_path = cache_manager.get_absolute_path_by_type("metabonet", "raw")
    raw_path.mkdir(parents=True, exist_ok=True)

    train_df = pd.DataFrame(
        {
            "id": [101, 101, 202],
            "date": [
                "2024-01-01 00:00:00",
                "2024-01-01 00:05:00",
                "2024-01-02 00:00:00",
            ],
            "CGM": [180, 181, 190],
            "source_file": ["cohort_a.csv", "cohort_a.csv", "cohort_b.csv"],
            "is_test": [False, False, False],
            "ethnicity": [None, None, None],
            "treatment_group": [None, None, None],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [101, 202],
            "date": ["2024-02-01 00:00:00", "2024-02-02 00:00:00"],
            "CGM": [175, 188],
            "row_id": ["seg_a", "seg_b"],
            "source_file": ["cohort_a.csv", "cohort_b.csv"],
        }
    )
    train_df.to_parquet(raw_path / "train.parquet", index=False)
    test_df.to_parquet(raw_path / "test.parquet", index=False)

    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)
    loader = MetabonetDataLoader(
        use_cached=False,
        load_all=True,
        eager_load_test_data=False,
    )

    patient_101_id = next(
        patient_id
        for patient_id in loader.processed_data
        if patient_id.split("_", 1)[0] == "101"
    )
    patient_df = loader.processed_data[patient_101_id]
    assert "is_test" not in patient_df.columns
    assert "ethnicity" not in patient_df.columns
    assert "treatment_group" not in patient_df.columns

    snapshot = cache_manager.current_snapshot("metabonet")
    assert snapshot is not None
    static_covariates_df = pd.read_csv(
        snapshot.path / metabonet_module.STATIC_COVARIATES_FILE
    )
    patient_static = static_covariates_df.loc[
        static_covariates_df["patient_id"].astype(str) == patient_101_id
    ]
    assert str(patient_static["is_test"].iloc[0]).lower() in {"false", "0"}
    assert patient_static["ethnicity"].isna().all()
    assert patient_static["treatment_group"].isna().all()


def test_metabonet_loader_load_all_reprocesses_without_usable_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)

    checked_snapshot = {"called": False}
    processed_called = {"called": False}

    def _fake_usable_snapshot(self: MetabonetDataLoader):
        checked_snapshot["called"] = True
        return None

    def _fake_process(self: MetabonetDataLoader):
        processed_called["called"] = True
        return {
            "synthetic_1": pd.DataFrame(
                {
                    "patient_id": ["synthetic_1"],
                    "bg_mM": [6.1],
                },
                index=pd.DatetimeIndex(
                    pd.to_datetime(["2024-01-01 00:00:00"]),
                    name="datetime",
                ),
            )
        }

    monkeypatch.setattr(
        MetabonetDataLoader,
        "_usable_snapshot",
        _fake_usable_snapshot,
    )
    monkeypatch.setattr(
        MetabonetDataLoader,
        "_process_and_cache_data",
        _fake_process,
    )

    loader = MetabonetDataLoader(
        use_cached=True,
        load_all=True,
        eager_load_test_data=False,
    )

    assert checked_snapshot["called"] is True
    assert processed_called["called"] is True
    assert loader.processed_data is not None
    assert "synthetic_1" in loader.processed_data


def test_interrupted_processing_keeps_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    _write_metabonet_split_files(
        cache_manager.get_absolute_path_by_type("metabonet", "raw")
    )
    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)
    kwargs = {"load_all": True, "eager_load_test_data": False}
    MetabonetDataLoader(use_cached=False, **kwargs)
    before = cache_manager.current_snapshot("metabonet")
    assert before is not None

    def _fail(self, *args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(MetabonetDataLoader, "_save_piecewise_static_covariates", _fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            MetabonetDataLoader(use_cached=False, **kwargs)

    after = cache_manager.current_snapshot("metabonet")
    assert after is not None and after.snapshot_id == before.snapshot_id
    leftovers = [p.name for p in before.path.parent.iterdir()]
    assert leftovers == [before.snapshot_id]  # no temporary directory left behind
    reloaded = MetabonetDataLoader(use_cached=True, **kwargs)
    assert len(reloaded.processed_data) == 2


def test_snapshot_built_with_other_static_split_is_reprocessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    _write_metabonet_split_files(
        cache_manager.get_absolute_path_by_type("metabonet", "raw")
    )
    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)
    kwargs = {"load_all": True, "eager_load_test_data": False}
    MetabonetDataLoader(use_cached=False, **kwargs)
    first = cache_manager.current_snapshot("metabonet")
    assert first is not None

    unsplit = MetabonetDataLoader(
        use_cached=True, split_static_covariates=False, **kwargs
    )
    second = cache_manager.current_snapshot("metabonet")
    assert second is not None and second.snapshot_id != first.snapshot_id
    assert second.extra == {"split_static_covariates": False}
    patient_df = next(iter(unsplit.processed_data.values()))
    assert "age" in patient_df.columns


def _build_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs):
    cache_manager = CacheManager(cache_root=str(tmp_path))
    _write_metabonet_split_files(
        cache_manager.get_absolute_path_by_type("metabonet", "raw")
    )
    monkeypatch.setattr(metabonet_module, "get_cache_manager", lambda: cache_manager)
    MetabonetDataLoader(
        use_cached=False, load_all=True, eager_load_test_data=False, **kwargs
    )
    snapshot = cache_manager.current_snapshot("metabonet")
    assert snapshot is not None
    return cache_manager, snapshot


def _remove_one_partition(path: Path) -> None:
    import shutil

    partitions = path / metabonet_module.PROCESSED_PATIENT_PARQUET_DIR
    shutil.rmtree(next(partitions.glob("patient_id=*")))


def _empty_one_partition(path: Path) -> None:
    partitions = path / metabonet_module.PROCESSED_PATIENT_PARQUET_DIR
    for fragment in next(partitions.glob("patient_id=*")).glob("*.parquet"):
        fragment.unlink()


@pytest.mark.parametrize(
    "damage",
    [
        _remove_one_partition,
        _empty_one_partition,
        lambda path: (path / metabonet_module.STATIC_COVARIATES_FILE).unlink(),
        lambda path: (
            path / metabonet_module.PIECEWISE_STATIC_COVARIATES_FILE
        ).unlink(),
    ],
    ids=["partition", "empty-partition", "static-covariates", "piecewise-covariates"],
)
def test_incomplete_snapshot_is_reprocessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage
):
    cache_manager, snapshot = _build_snapshot(tmp_path, monkeypatch)
    assert metabonet_module.metabonet_snapshot_problem(snapshot) is None
    damage(snapshot.path)
    assert metabonet_module.metabonet_snapshot_problem(snapshot) is not None

    reloaded = MetabonetDataLoader(
        use_cached=True, load_all=True, eager_load_test_data=False
    )
    rebuilt = cache_manager.current_snapshot("metabonet")
    assert rebuilt is not None and rebuilt.snapshot_id != snapshot.snapshot_id
    assert len(reloaded.processed_data) == snapshot.patient_count


def test_hpo_reader_requires_a_complete_split_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from experiments.metabonet_2026.hpo._shared.data import (
        resolve_processed_snapshot,
    )

    cache_manager, snapshot = _build_snapshot(tmp_path, monkeypatch)
    processed = cache_manager.get_absolute_path_by_type("metabonet", "processed")
    assert resolve_processed_snapshot(processed.parent) == snapshot

    _remove_one_partition(snapshot.path)
    with pytest.raises(ValueError, match="not a complete MetaboNet cache"):
        resolve_processed_snapshot(processed.parent)

    _build_snapshot(tmp_path, monkeypatch, split_static_covariates=False)
    with pytest.raises(ValueError, match="split_static_covariates=False"):
        resolve_processed_snapshot(processed.parent)


def test_save_piecewise_static_covariates_empty_keeps_value_type_column(
    tmp_path: Path,
):
    loader = object.__new__(MetabonetDataLoader)
    loader.cache_manager = CacheManager(cache_root=str(tmp_path))

    loader._save_piecewise_static_covariates([], tmp_path)

    assert loader.piecewise_static_covariates is not None
    assert "value_type" in loader.piecewise_static_covariates.columns

    piecewise_path = tmp_path / metabonet_module.PIECEWISE_STATIC_COVARIATES_FILE
    saved_piecewise = pd.read_parquet(piecewise_path)
    assert "value_type" in saved_piecewise.columns
    assert saved_piecewise.empty


def test_finalize_piecewise_segments_handles_out_of_order_batch_arrival():
    loader = object.__new__(MetabonetDataLoader)
    loader.split_static_covariates = True

    observation_map: dict[tuple[str, str], list[tuple[pd.Timestamp, object]]] = {}
    completed_rows: list[dict[str, object]] = []

    patient_id = "4_ctr3-98898d528d"
    later_chunk = pd.DataFrame(
        {"weight": [71.0]},
        index=pd.DatetimeIndex(
            pd.to_datetime(["2024-01-03 00:00:00"]), name="datetime"
        ),
    )
    earlier_chunk = pd.DataFrame(
        {"weight": [69.0, 70.0]},
        index=pd.DatetimeIndex(
            pd.to_datetime(["2024-01-01 00:00:00", "2024-01-02 00:00:00"]),
            name="datetime",
        ),
    )

    loader._update_piecewise_covariate_segments(
        patient_df=later_chunk,
        patient_id=patient_id,
        observation_map=observation_map,
    )
    loader._update_piecewise_covariate_segments(
        patient_df=earlier_chunk,
        patient_id=patient_id,
        observation_map=observation_map,
    )
    loader._finalize_piecewise_covariate_segments(
        observation_map=observation_map,
        completed_rows=completed_rows,
    )

    weight_segments = [
        row
        for row in completed_rows
        if row["patient_id"] == patient_id and row["covariate"] == "weight"
    ]
    assert len(weight_segments) == 3
    assert [row["value"] for row in weight_segments] == [69.0, 70.0, 71.0]
    assert weight_segments[-1]["end_datetime"] is None


def test_finalize_piecewise_segments_preserves_chunk_spanning_reversion():
    loader = object.__new__(MetabonetDataLoader)
    loader.split_static_covariates = True

    observation_map: dict[tuple[str, str], list[tuple[pd.Timestamp, object]]] = {}
    completed_rows: list[dict[str, object]] = []

    patient_id = "77_ctr1-1f7f7f7f7f"
    first_chunk = pd.DataFrame(
        {"cgm_device": ["dexcom_g6", "dexcom_g6"]},
        index=pd.DatetimeIndex(
            pd.to_datetime(["2024-01-01 00:00:00", "2024-01-03 00:00:00"]),
            name="datetime",
        ),
    )
    second_chunk = pd.DataFrame(
        {"cgm_device": ["dexcom_g7"]},
        index=pd.DatetimeIndex(
            pd.to_datetime(["2024-01-02 00:00:00"]),
            name="datetime",
        ),
    )

    loader._update_piecewise_covariate_segments(
        patient_df=first_chunk,
        patient_id=patient_id,
        observation_map=observation_map,
    )
    loader._update_piecewise_covariate_segments(
        patient_df=second_chunk,
        patient_id=patient_id,
        observation_map=observation_map,
    )
    loader._finalize_piecewise_covariate_segments(
        observation_map=observation_map,
        completed_rows=completed_rows,
    )

    cgm_segments = [
        row
        for row in completed_rows
        if row["patient_id"] == patient_id and row["covariate"] == "cgm_device"
    ]
    assert len(cgm_segments) == 3
    assert [row["value"] for row in cgm_segments] == [
        "dexcom_g6",
        "dexcom_g7",
        "dexcom_g6",
    ]
    assert cgm_segments[-1]["end_datetime"] is None


def test_finalize_piecewise_segments_captures_end_of_chunk_and_next_chunk_change():
    loader = object.__new__(MetabonetDataLoader)
    loader.split_static_covariates = True

    observation_map: dict[tuple[str, str], list[tuple[pd.Timestamp, object]]] = {}
    completed_rows: list[dict[str, object]] = []

    patient_id = "88_ctr2-abcd123456"
    first_chunk = pd.DataFrame(
        {"cgm_device": ["dexcom_g6", "dexcom_g6", "dexcom_g7", "libre_2"]},
        index=pd.DatetimeIndex(
            pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-01 00:05:00",
                    "2024-01-01 00:10:00",
                    "2024-01-01 00:15:00",
                ]
            ),
            name="datetime",
        ),
    )
    second_chunk = pd.DataFrame(
        {"cgm_device": ["medtronic_guardian", "medtronic_guardian"]},
        index=pd.DatetimeIndex(
            pd.to_datetime(["2024-01-01 00:20:00", "2024-01-01 00:25:00"]),
            name="datetime",
        ),
    )

    loader._update_piecewise_covariate_segments(
        patient_df=first_chunk,
        patient_id=patient_id,
        observation_map=observation_map,
    )
    loader._update_piecewise_covariate_segments(
        patient_df=second_chunk,
        patient_id=patient_id,
        observation_map=observation_map,
    )
    loader._finalize_piecewise_covariate_segments(
        observation_map=observation_map,
        completed_rows=completed_rows,
    )

    cgm_segments = [
        row
        for row in completed_rows
        if row["patient_id"] == patient_id and row["covariate"] == "cgm_device"
    ]
    assert len(cgm_segments) == 4
    assert [row["value"] for row in cgm_segments] == [
        "dexcom_g6",
        "dexcom_g7",
        "libre_2",
        "medtronic_guardian",
    ]
    assert cgm_segments[0]["start_datetime"] == pd.Timestamp("2024-01-01 00:00:00")
    assert cgm_segments[0]["end_datetime"] == pd.Timestamp("2024-01-01 00:10:00")
    assert cgm_segments[1]["start_datetime"] == pd.Timestamp("2024-01-01 00:10:00")
    assert cgm_segments[1]["end_datetime"] == pd.Timestamp("2024-01-01 00:15:00")
    assert cgm_segments[2]["start_datetime"] == pd.Timestamp("2024-01-01 00:15:00")
    assert cgm_segments[2]["end_datetime"] == pd.Timestamp("2024-01-01 00:20:00")
    assert cgm_segments[3]["start_datetime"] == pd.Timestamp("2024-01-01 00:20:00")
    assert cgm_segments[3]["end_datetime"] is None
