# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for DatasetBase.patient_demographics (static demographics table)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.diabetes_datasets.dataset_base import DatasetBase
from src.data.diabetes_datasets.lynch_2022.lynch_2022 import Lynch2022DataLoader


def _loader(
    processed_data,
    demographic_map=None,
    value_map=None,
    cache_manager=None,
    from_cache=False,
    dataset_name="dummy",
):
    class _DummyLoader(DatasetBase):
        DEMOGRAPHIC_COLUMN_MAP = demographic_map or {}
        DEMOGRAPHIC_VALUE_MAP = value_map or {}

        @property
        def dataset_name(self):
            return dataset_name

        @property
        def description(self):
            return "dummy"

        def load_raw(self):
            return None

        def _process_and_cache_data(self):
            raise AssertionError("should not process in these tests")

    loader = _DummyLoader()
    loader.processed_data = processed_data
    if cache_manager is not None:
        loader.cache_manager = cache_manager
    loader._cache_generation = (
        loader._current_cache_generation() if from_cache else None
    )
    return loader


def _patient_frame(**const_cols) -> pd.DataFrame:
    n = 4
    data = {"bg_mM": [6.1, 6.0, 5.9, 6.2]}
    for col, val in const_cols.items():
        data[col] = [val] * n
    df = pd.DataFrame(data, index=pd.date_range("2024-01-01", periods=n, freq="5min"))
    df.index.name = "datetime"
    return df


def test_extracts_canonical_static_fields() -> None:
    pd_in = {
        "p1": _patient_frame(sex="F", age_at_diagnosis=12.0),
        "p2": _patient_frame(sex="M", age_at_diagnosis=30.0),
    }
    demo = _loader(pd_in).patient_demographics
    assert list(demo.index) == ["p1", "p2"]
    assert demo.index.name == "patient_id"
    assert set(demo.columns) == {"sex", "age_at_diagnosis"}
    assert demo.loc["p1", "sex"] == "F"
    assert demo.loc["p2", "age_at_diagnosis"] == 30.0


T1D_VALUE_MAP = {"diabetes_type": {"1": "t1d"}}


def test_raw_column_mapped_to_canonical() -> None:
    pd_in = {"p1": _patient_frame(type="t1d", sex="F")}
    demo = _loader(
        pd_in, demographic_map={"type": "diabetes_type"}
    ).patient_demographics
    assert "diabetes_type" in demo.columns
    assert demo.loc["p1", "diabetes_type"] == "t1d"
    assert "type" not in demo.columns


def test_numeric_codes_translated_through_value_map() -> None:
    # Integer and whole-float codes both match the "1" key (not "1.0").
    for code in (1, 1.0):
        demo = _loader(
            {"p1": _patient_frame(type=code)},
            demographic_map={"type": "diabetes_type"},
            value_map=T1D_VALUE_MAP,
        ).patient_demographics
        assert demo.loc["p1", "diabetes_type"] == "t1d"


def test_unmapped_categorical_code_is_rejected() -> None:
    loader = _loader(
        {"p1": _patient_frame(type=1)}, demographic_map={"type": "diabetes_type"}
    )
    with pytest.raises(ValueError, match="not a canonical 'diabetes_type' value"):
        loader.patient_demographics


def test_mode_is_taken_after_value_mapping() -> None:
    # "Female" maps to F, so F (2 + 2) outnumbers M (3); the raw mode would be M.
    sexes = ["Female", "Female", "F", "F", "M", "M", "M"]
    df = pd.DataFrame(
        {"bg_mM": 6.0, "sex": sexes},
        index=pd.date_range("2024-01-01", periods=len(sexes), freq="5min"),
    )
    demo = _loader({"p1": df}, value_map={"sex": {"Female": "F"}}).patient_demographics
    assert demo.loc["p1", "sex"] == "F"


def test_non_modal_invalid_value_is_rejected() -> None:
    df = _patient_frame(diabetes_type="t1d")
    df.loc[df.index[0], "diabetes_type"] = "bogus"
    with pytest.raises(ValueError, match="'bogus' is not a canonical"):
        _loader({"p1": df}).patient_demographics


def test_open_vocabulary_field_accepts_any_value() -> None:
    attrs = _loader({"p1": _patient_frame(device="iLet CGM")}).patient_attributes
    assert attrs["value"].tolist() == ["iLet CGM"]


def test_not_cached_until_processed_data_present() -> None:
    loader = _loader(None)
    assert loader.patient_demographics.empty
    # Data arrives after the first access -> a fresh read must reflect it.
    loader.processed_data = {"p1": _patient_frame(sex="F")}
    demo = loader.patient_demographics
    assert "sex" in demo.columns and demo.loc["p1", "sex"] == "F"


def test_time_varying_fields_excluded() -> None:
    # device / insulin_modality are time-varying -> not in the static table.
    pd_in = {"p1": _patient_frame(sex="F", device="iLet CGM")}
    demo = _loader(pd_in).patient_demographics
    assert "sex" in demo.columns
    assert "device" not in demo.columns


def test_uses_modal_value_per_patient() -> None:
    df = _patient_frame(sex="F")
    df.loc[df.index[0], "sex"] = "M"  # a single stray value
    demo = _loader({"p1": df}).patient_demographics
    assert demo.loc["p1", "sex"] == "F"  # mode, not the outlier


def test_no_demographics_returns_empty_columns() -> None:
    demo = _loader(
        {"p1": _patient_frame(), "p2": _patient_frame()}
    ).patient_demographics
    assert demo.empty
    assert list(demo.columns) == []
    assert list(demo.index) == ["p1", "p2"]


def test_no_processed_data_returns_empty_frame() -> None:
    demo = _loader(None).patient_demographics
    assert demo.empty
    assert demo.index.name == "patient_id"


def test_result_is_cached() -> None:
    loader = _loader({"p1": _patient_frame(sex="F")})
    first = loader.patient_demographics
    assert loader.patient_demographics is first  # same object, not recomputed


def test_all_nan_field_is_dropped() -> None:
    df = _patient_frame(sex="F")
    df["age_at_diagnosis"] = np.nan  # present but entirely missing
    demo = _loader({"p1": df}).patient_demographics
    assert "age_at_diagnosis" not in demo.columns
    assert "sex" in demo.columns


def test_mapped_raw_absent_falls_back_to_canonical_column() -> None:
    # Map a differently-named raw column, but the data uses the canonical name:
    # the canonical column must still be picked up (not suppressed by the map).
    pd_in = {"p1": _patient_frame(sex="F")}
    demo = _loader(pd_in, demographic_map={"Sex": "sex"}).patient_demographics
    assert demo.loc["p1", "sex"] == "F"


def test_mapped_raw_takes_precedence_over_canonical() -> None:
    pd_in = {"p1": _patient_frame(Sex="M", sex="F")}  # both present
    demo = _loader(pd_in, demographic_map={"Sex": "sex"}).patient_demographics
    assert demo.loc["p1", "sex"] == "M"  # the mapped raw column wins


def test_lynch_mapping_declares_diabetes_type() -> None:
    # The lynch loader maps its raw 'type' column onto the canonical field. The
    # mapping *behaviour* is covered by test_raw_column_mapped_to_canonical; here we
    # just assert lynch declares it (instantiating the loader would load raw data).
    assert Lynch2022DataLoader.DEMOGRAPHIC_COLUMN_MAP == {"type": "diabetes_type"}
    assert Lynch2022DataLoader.DEMOGRAPHIC_VALUE_MAP == {
        "diabetes_type": {"1": "t1d", "2": "t1d"}
    }


def _persisted_loader(cache_manager, processed_data, **loader_kwargs):
    # aleppo_2017 is a registered dataset, so CacheManager can resolve its cache path.
    return _loader(
        processed_data,
        **loader_kwargs,
        cache_manager=cache_manager,
        from_cache=True,
        dataset_name="aleppo_2017",
    )


def test_persisted_patient_tables_skip_rebuild_on_cache_hit(
    tmp_path, monkeypatch
) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {
        "p1": _patient_frame(sex="F", device="Dexcom"),
        "p2": _patient_frame(sex="M", device="Libre"),
    }
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)

    first = _persisted_loader(cache_manager, pd_in)
    expected_demo = first.patient_demographics
    expected_attrs = first.patient_attributes

    second = _persisted_loader(cache_manager, pd_in)

    def _fail_build(self):
        raise AssertionError("persisted tables should be read, not rebuilt")

    monkeypatch.setattr(DatasetBase, "_build_patient_demographics", _fail_build)
    monkeypatch.setattr(DatasetBase, "_build_patient_attributes", _fail_build)
    pd.testing.assert_frame_equal(second.patient_demographics, expected_demo)
    pd.testing.assert_frame_equal(second.patient_attributes, expected_attrs)


def test_resaving_processed_data_invalidates_persisted_patient_tables(tmp_path) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {"p1": _patient_frame(sex="F")}
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)
    _ = _persisted_loader(cache_manager, pd_in).patient_demographics
    key = _persisted_loader(cache_manager, pd_in)._patient_tables_key()
    assert cache_manager.load_patient_tables("aleppo_2017", key) is not None

    cache_manager.save_full_processed_data("aleppo_2017", pd_in)
    assert cache_manager.load_patient_tables("aleppo_2017", key) is None


def test_changed_value_map_rebuilds_persisted_tables(tmp_path) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {"p1": _patient_frame(type=1)}
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)

    def _diabetes_type(label: str) -> str:
        loader = _persisted_loader(
            cache_manager,
            pd_in,
            demographic_map={"type": "diabetes_type"},
            value_map={"diabetes_type": {"1": label}},
        )
        return loader.patient_demographics.loc["p1", "diabetes_type"]

    assert _diabetes_type("t2d") == "t2d"  # persisted under the first map
    assert _diabetes_type("t1d") == "t1d"  # a corrected map is not served stale


def test_vocabulary_change_changes_patient_tables_key(monkeypatch) -> None:
    from dataclasses import replace

    from src.data.diabetes_datasets import dataset_base

    loader = _loader({"p1": _patient_frame(sex="F")})
    before = loader._patient_tables_key()
    fields = dict(dataset_base.CANONICAL_DEMOGRAPHICS)
    fields["sex"] = replace(fields["sex"], categories=("F", "M"))
    monkeypatch.setattr(dataset_base, "CANONICAL_DEMOGRAPHICS", fields)
    assert loader._patient_tables_key() != before


def test_persisted_empty_attributes_keep_built_schema(tmp_path) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {"p1": _patient_frame(sex="F")}  # static only: no time-varying attributes
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)
    built = _persisted_loader(cache_manager, pd_in).patient_attributes
    assert built.empty

    reloaded = _persisted_loader(cache_manager, pd_in).patient_attributes
    pd.testing.assert_frame_equal(reloaded, built)


def test_fresh_processing_invalidates_tables_written_outside_cache_manager(
    tmp_path,
) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {"p1": _patient_frame(sex="F")}
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)
    persisted = _persisted_loader(cache_manager, pd_in)
    _ = persisted.patient_demographics
    key = persisted._patient_tables_key()
    assert cache_manager.load_patient_tables("aleppo_2017", key) is not None

    # Like Aleppo, this loader writes its processed files without save_full_processed_data.
    class _DirectWriter(type(persisted)):
        def _process_and_cache_data(self):
            return {"p1": _patient_frame(sex="M")}

    loader = _DirectWriter()
    loader.cache_manager = cache_manager
    loader.use_cached = False
    loader.load_data()
    assert cache_manager.load_patient_tables("aleppo_2017", key) is None
    assert loader.patient_demographics.loc["p1", "sex"] == "M"


def test_failed_patient_table_write_is_not_fatal(tmp_path, monkeypatch) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {"p1": _patient_frame(sex="F")}
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)

    def _disk_full(self, path, **kwargs):
        open(path, "wb").close()
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _disk_full)
    loader = _persisted_loader(cache_manager, pd_in)
    assert loader.patient_demographics.loc["p1", "sex"] == "F"
    tables_dir = cache_manager._patient_tables_dir("aleppo_2017")
    assert not list(tables_dir.glob("*/*"))  # no partial table files left behind


def test_mixed_type_attribute_values_round_trip(tmp_path, monkeypatch) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {"p1": _patient_frame(hba1c_pct=7, device="Dexcom", bmi=24.5)}
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)
    built = _persisted_loader(cache_manager, pd_in).patient_attributes

    def _fail_build(self):
        raise AssertionError("persisted tables should be read, not rebuilt")

    monkeypatch.setattr(DatasetBase, "_build_patient_attributes", _fail_build)
    reloaded = _persisted_loader(cache_manager, pd_in).patient_attributes
    pd.testing.assert_frame_equal(reloaded, built)
    values = dict(zip(reloaded["field"], reloaded["value"]))
    assert values == {"bmi": 24.5, "device": "Dexcom", "hba1c_pct": 7}
    assert type(values["hba1c_pct"]) is int


def test_unserializable_patient_tables_are_not_fatal(tmp_path) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    # A continuous column mixing numbers and strings cannot be written as Parquet.
    pd_in = {
        "p1": _patient_frame(age_at_diagnosis=12.0),
        "p2": _patient_frame(age_at_diagnosis="unknown"),
    }
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)
    loader = _persisted_loader(cache_manager, pd_in)
    assert loader.patient_demographics.loc["p2", "age_at_diagnosis"] == "unknown"
    key = loader._patient_tables_key()
    assert cache_manager.load_patient_tables("aleppo_2017", key) is None


def test_superseded_loader_cannot_publish_stale_tables(tmp_path) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    old_data = {"p1": _patient_frame(sex="F")}
    new_data = {"p1": _patient_frame(sex="M")}
    cache_manager.save_full_processed_data("aleppo_2017", old_data)
    superseded = _persisted_loader(cache_manager, old_data)

    cache_manager.save_full_processed_data("aleppo_2017", new_data)  # reprocessed
    assert superseded.patient_demographics.loc["p1", "sex"] == "F"  # persists late

    current = _persisted_loader(cache_manager, new_data)
    assert current.patient_demographics.loc["p1", "sex"] == "M"


def test_reordered_column_map_does_not_reuse_tables(tmp_path) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    pd_in = {"p1": _patient_frame(Sex="F", gender="M")}
    cache_manager.save_full_processed_data("aleppo_2017", pd_in)

    def _mapped_loader(column_map):
        return _loader(
            pd_in,
            demographic_map=column_map,
            cache_manager=cache_manager,
            from_cache=True,
            dataset_name="aleppo_2017",
        )

    sex_first = _mapped_loader({"Sex": "sex", "gender": "sex"})
    assert sex_first.patient_demographics.loc["p1", "sex"] == "F"
    gender_first = _mapped_loader({"gender": "sex", "Sex": "sex"})
    assert gender_first.patient_demographics.loc["p1", "sex"] == "M"


def test_saving_processed_data_advances_generation_after_writing(
    tmp_path, monkeypatch
) -> None:
    import pyarrow.parquet as pq

    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    seen_while_writing: list[str] = []
    write_table = pq.write_table

    def _record_generation(*args, **kwargs):
        seen_while_writing.append(
            cache_manager.patient_tables_generation("aleppo_2017")
        )
        return write_table(*args, **kwargs)

    monkeypatch.setattr(pq, "write_table", _record_generation)
    cache_manager.save_full_processed_data("aleppo_2017", {"p1": _patient_frame()})
    current = cache_manager.patient_tables_generation("aleppo_2017")
    assert seen_while_writing and current not in seen_while_writing


def test_reprocessing_during_cache_read_does_not_reuse_stale_tables(tmp_path) -> None:
    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    old_data = {"p1": _patient_frame(sex="F")}
    new_data = {"p1": _patient_frame(sex="M")}
    cache_manager.save_full_processed_data("aleppo_2017", old_data)
    superseded = _persisted_loader(cache_manager, old_data)
    reader = _loader(None, cache_manager=cache_manager, dataset_name="aleppo_2017")

    def _read_while_reprocessed():
        cache_manager.save_full_processed_data("aleppo_2017", new_data)
        _ = superseded.patient_demographics  # publishes under the old generation
        return new_data

    reader._load_cached_processed_data = _read_while_reprocessed
    reader.use_cached = True
    reader.load_data()
    assert reader._cache_generation is None
    assert reader.patient_demographics.loc["p1", "sex"] == "M"


def test_interrupted_processed_writes_still_advance_generation(
    tmp_path, monkeypatch
) -> None:
    import pyarrow.parquet as pq
    import pytest

    from src.data.cache_manager import CacheManager

    cache_manager = CacheManager(cache_root=str(tmp_path))
    seen_while_writing: list[str] = []

    def _fail_write(*args, **kwargs):
        seen_while_writing.append(
            cache_manager.patient_tables_generation("aleppo_2017")
        )
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", _fail_write)
    with pytest.raises(OSError):
        cache_manager.save_full_processed_data("aleppo_2017", {"p1": _patient_frame()})
    assert (
        cache_manager.patient_tables_generation("aleppo_2017") not in seen_while_writing
    )

    # A loader whose own processing (e.g. direct CSV writes) fails part-way.
    loader = _loader(None, cache_manager=cache_manager, dataset_name="aleppo_2017")

    def _fail_processing():
        seen_while_writing.append(
            cache_manager.patient_tables_generation("aleppo_2017")
        )
        raise RuntimeError("processing failed")

    loader._process_and_cache_data = _fail_processing
    loader.use_cached = False
    with pytest.raises(RuntimeError):
        loader.load_data()
    assert (
        cache_manager.patient_tables_generation("aleppo_2017") not in seen_while_writing
    )
