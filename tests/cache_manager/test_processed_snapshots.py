"""Processed-cache snapshots: atomic publication, reader isolation, writer routing."""

from __future__ import annotations

import ast
import fcntl
import json
import logging
import multiprocessing
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import cache_manager as cache_module
from src.data.cache_manager import (
    CURRENT_SNAPSHOT_FILE,
    PATIENT_BATCHES_DIRNAME,
    PATIENT_CSV_LAYOUT,
    PATIENT_LAYOUTS,
    PATIENT_PARQUET_LAYOUT,
    SNAPSHOT_FORMAT_VERSION,
    SNAPSHOT_MANIFEST_FILE,
    SNAPSHOTS_DIRNAME,
    CacheManager,
)
from src.data.diabetes_datasets.dataset_base import DatasetBase

DATASET = "aleppo_2017"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _frame(bg: float, patient_id: str = "p1", periods: int = 3) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=periods, freq="5min", name="datetime")
    return pd.DataFrame(
        {
            "patient_id": patient_id,
            "bg_mM": [bg + i for i in range(periods)],
            "bolus_type": [None] * periods,
        },
        index=index,
    )


@pytest.fixture
def manager(tmp_path: Path) -> CacheManager:
    return CacheManager(cache_root=str(tmp_path))


def _root(manager: CacheManager) -> Path:
    return manager.get_absolute_path_by_type(DATASET, "processed")


def test_save_publishes_a_snapshot_with_manifest(manager: CacheManager) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0), "p2": _frame(6.0)})

    root = _root(manager)
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
    assert (root / CURRENT_SNAPSHOT_FILE).read_text() == snapshot.snapshot_id
    assert snapshot.path == root / SNAPSHOTS_DIRNAME / snapshot.snapshot_id
    manifest = json.loads((snapshot.path / SNAPSHOT_MANIFEST_FILE).read_text())
    assert manifest["format_version"] == SNAPSHOT_FORMAT_VERSION
    assert manifest["layout"] == PATIENT_PARQUET_LAYOUT
    assert manifest["patient_count"] == 2
    assert manifest["dataset"] == DATASET
    assert manifest["glucose_policy"] == root.name
    assert manifest["columns"]["bg_mM"] == "float64"
    assert manifest["created_at"] and manifest["git_commit"]
    batches = snapshot.path / PATIENT_BATCHES_DIRNAME
    assert [p.name for p in batches.iterdir()] == ["batch-00000.parquet"]
    assert not list(snapshot.path.glob("*.csv"))
    # Nothing is written directly into the policy directory any more.
    assert not list(root.glob("*.csv"))


def test_snapshot_round_trip_matches_direct_csv_writes(
    manager: CacheManager, tmp_path: Path
) -> None:
    """Snapshot files are byte-identical to the former direct writes and load the same."""
    data = {"p1": _frame(5.0), "p2": _frame(7.5, "p2", periods=4)}
    direct_dir = tmp_path / "direct"
    direct_dir.mkdir()
    for patient_id, frame in data.items():
        frame.to_csv(direct_dir / f"{patient_id}_full.csv", index=True)

    manager.save_full_processed_data(DATASET, data, layout=PATIENT_CSV_LAYOUT)
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None and snapshot.layout == PATIENT_CSV_LAYOUT
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None and sorted(loaded) == ["p1", "p2"]
    for patient_id in data:
        name = f"{patient_id}_full.csv"
        assert (snapshot.path / name).read_bytes() == (direct_dir / name).read_bytes()
        expected = manager._load_cached_patient_csv(direct_dir / name)
        pd.testing.assert_frame_equal(loaded[patient_id], expected)

    subset = manager.load_processed_data(DATASET, keep_columns=["bg_mM"])
    assert subset is not None and list(subset["p1"].columns) == ["bg_mM"]
    assert manager.load_full_processed_data(DATASET) is not None


def _save_in_batches_of_one(
    manager: CacheManager,
    data: dict[str, pd.DataFrame],
    layout: str,
    after_each=lambda patient_id: None,
) -> None:
    """Save patient by patient (one Parquet file each), calling ``after_each``."""
    with manager.write_snapshot(DATASET, layout=layout) as writer:
        writer.batch_rows = 1
        for patient_id, frame in data.items():
            writer.write_patient(patient_id, frame)
            after_each(patient_id)


@pytest.mark.parametrize("layout", PATIENT_LAYOUTS)
def test_failed_write_keeps_previous_snapshot(
    manager: CacheManager, layout: str
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)}, layout=layout)
    before = manager.current_snapshot(DATASET)
    assert before is not None

    def _fail_after_p1(patient_id: str) -> None:
        if patient_id == "p1":
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        _save_in_batches_of_one(
            manager,
            {"p1": _frame(9.0), "p2": _frame(9.0, "p2")},
            layout,
            _fail_after_p1,
        )

    after = manager.current_snapshot(DATASET)
    assert after is not None and after.snapshot_id == before.snapshot_id
    snapshots_dir = _root(manager) / SNAPSHOTS_DIRNAME
    assert [p.name for p in snapshots_dir.iterdir()] == [before.snapshot_id]
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None and loaded["p1"]["bg_mM"].iloc[0] == 5.0


@pytest.mark.parametrize("layout", PATIENT_LAYOUTS)
def test_reader_during_rewrite_sees_the_complete_previous_snapshot(
    manager: CacheManager, layout: str
) -> None:
    manager.save_full_processed_data(
        DATASET, {"p1": _frame(5.0), "p2": _frame(6.0)}, layout=layout
    )
    seen: list[dict[str, pd.DataFrame] | None] = []

    _save_in_batches_of_one(
        manager,
        {"p1": _frame(9.0), "p2": _frame(9.0, "p2"), "p3": _frame(9.0, "p3")},
        layout,
        lambda _: seen.append(manager.load_processed_data(DATASET)),
    )

    assert len(seen) == 3
    for data in seen:
        assert data is not None and sorted(data) == ["p1", "p2"]
        assert data["p1"]["bg_mM"].iloc[0] == 5.0
    final = manager.load_processed_data(DATASET)
    assert final is not None and sorted(final) == ["p1", "p2", "p3"]


def test_successive_saves_publish_new_snapshots(manager: CacheManager) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    first = manager.current_snapshot(DATASET)
    manager.save_full_processed_data(DATASET, {"p9": _frame(6.0, "p9")})
    second = manager.current_snapshot(DATASET)
    assert first is not None and second is not None
    assert second.snapshot_id > first.snapshot_id  # ids sort by creation time
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None and sorted(loaded) == ["p9"]
    assert first.path.is_dir()  # superseded snapshots stay until garbage collection


def test_pre_snapshot_cache_reads_as_missing(
    manager: CacheManager, caplog: pytest.LogCaptureFixture
) -> None:
    root = _root(manager)
    root.mkdir(parents=True)
    _frame(5.0).to_csv(root / "p1_full.csv")
    cache_module._warned_legacy_roots.discard(root)

    with caplog.at_level(logging.WARNING, logger=cache_module.__name__):
        assert manager.load_processed_data(DATASET) is None
        assert manager.load_processed_data(DATASET) is None
    warnings = [r for r in caplog.records if "before processed snapshots" in r.message]
    assert len(warnings) == 1  # warned once per directory
    assert (root / "p1_full.csv").exists()  # ignored, never deleted


def test_empty_data_is_an_error_and_keeps_the_previous_snapshot(
    manager: CacheManager,
) -> None:
    with pytest.raises(ValueError, match="empty processed snapshot"):
        manager.save_full_processed_data(DATASET, {})
    assert manager.current_snapshot(DATASET) is None
    assert not list((_root(manager) / SNAPSHOTS_DIRNAME).iterdir())

    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    previous = manager.current_snapshot(DATASET)
    with pytest.raises(ValueError, match="empty processed snapshot"):
        manager.save_full_processed_data(DATASET, {})
    assert manager.current_snapshot(DATASET) == previous


@pytest.mark.parametrize("patient_id", ["", ".", "..", "a/b", "a\\b"])
def test_unsafe_patient_ids_are_rejected(
    manager: CacheManager, patient_id: str
) -> None:
    with pytest.raises(ValueError, match="cannot be used as a file name"):
        manager.save_full_processed_data(DATASET, {patient_id: _frame(5.0)})
    assert manager.current_snapshot(DATASET) is None


def test_duplicate_patient_in_one_snapshot_is_rejected(manager: CacheManager) -> None:
    with pytest.raises(ValueError, match="written twice"):
        with manager.write_snapshot(DATASET) as writer:
            writer.write_patient("p1", _frame(5.0))
            writer.write_patient("p1", _frame(6.0))
    assert manager.current_snapshot(DATASET) is None


def test_custom_layout_requires_patient_count_and_rejects_csv_reads(
    manager: CacheManager,
) -> None:
    with pytest.raises(ValueError, match="empty processed snapshot"):
        with manager.write_snapshot(DATASET, layout="custom") as writer:
            (writer.path / "data.bin").write_bytes(b"x")

    with manager.write_snapshot(DATASET, layout="custom") as writer:
        (writer.path / "data.bin").write_bytes(b"x")
        writer.patient_count = 1
        writer.extra["option"] = True
        with pytest.raises(ValueError, match="write_patient writes"):
            writer.write_patient("p1", _frame(5.0))
    snapshot = writer.snapshot
    assert snapshot is not None and snapshot == manager.current_snapshot(DATASET)
    assert snapshot.extra == {"option": True}
    assert (snapshot.path / "data.bin").read_bytes() == b"x"
    with pytest.raises(ValueError, match="'custom' layout"):
        manager.load_processed_data(DATASET)


@pytest.mark.parametrize(
    ("layout", "damage"),
    [
        (PATIENT_CSV_LAYOUT, lambda path: (path / "p2_full.csv").unlink()),
        (
            PATIENT_PARQUET_LAYOUT,
            lambda path: (
                path / PATIENT_BATCHES_DIRNAME / "batch-00001.parquet"
            ).unlink(),
        ),
        (
            PATIENT_PARQUET_LAYOUT,
            lambda path: (
                path / PATIENT_BATCHES_DIRNAME / "batch-00001.parquet"
            ).write_bytes(b"not parquet"),
        ),
    ],
    ids=["csv-file-removed", "batch-removed", "batch-corrupt"],
)
def test_damaged_snapshot_reads_as_missing(
    manager: CacheManager, layout: str, damage
) -> None:
    """A file removed or corrupted by hand: reprocess rather than load a partial dataset."""
    _save_in_batches_of_one(manager, {"p1": _frame(5.0), "p2": _frame(6.0)}, layout)
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
    assert manager.load_processed_data(DATASET) is not None
    damage(snapshot.path)
    assert manager.load_processed_data(DATASET) is None


def _rewrite_batch_metadata(path: Path, change) -> None:
    import pyarrow.parquet as pq

    batch = path / PATIENT_BATCHES_DIRNAME / "batch-00001.parquet"
    table = pq.read_table(batch)
    key = b"glucofoundry.patients"
    metadata = dict(table.schema.metadata or {})
    value = json.loads(metadata.pop(key))
    value = change(value)
    if value is not None:
        metadata[key] = json.dumps(value).encode()
    pq.write_table(table.replace_schema_metadata(metadata), batch)


def _set_patient(field: int, value):
    def change(meta):
        meta["patients"][0][field] = value
        return meta

    return change


@pytest.mark.parametrize(
    "change",
    [
        lambda meta: None,  # metadata removed
        lambda meta: {"patients": meta["patients"]},  # no schemas
        _set_patient(1, 1),  # fewer rows than the file holds
        _set_patient(1, "3"),  # row count not an integer
        _set_patient(2, 7),  # schema index out of range
        lambda meta: {**meta, "patients": [meta["patients"][0][:2]]},
    ],
    ids=[
        "no-metadata",
        "no-schemas",
        "row-total",
        "row-type",
        "schema-index",
        "short-entry",
    ],
)
def test_batch_metadata_that_does_not_describe_the_file_reads_as_missing(
    manager: CacheManager, change
) -> None:
    _save_in_batches_of_one(
        manager, {"p1": _frame(5.0), "p2": _frame(6.0)}, PATIENT_PARQUET_LAYOUT
    )
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
    _rewrite_batch_metadata(snapshot.path, change)
    assert manager.load_processed_data(DATASET) is None


def test_unusable_snapshots_read_as_missing(manager: CacheManager) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0), "p2": _frame(6.0)})
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
    manifest_path = snapshot.path / SNAPSHOT_MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())

    # Written by code with another snapshot format.
    manifest_path.write_text(json.dumps({**manifest, "format_version": 0}))
    assert manager.current_snapshot(DATASET) is None

    # CURRENT naming a missing or malformed snapshot.
    root = _root(manager)
    (root / CURRENT_SNAPSHOT_FILE).write_text("missing-id")
    assert manager.current_snapshot(DATASET) is None
    (root / CURRENT_SNAPSHOT_FILE).write_text("../escape")
    assert manager.current_snapshot(DATASET) is None


def test_interrupted_nested_test_data_write_keeps_the_previous_file(
    manager: CacheManager,
) -> None:
    class Unpicklable:
        def __reduce__(self):
            raise RuntimeError("interrupted")

    manager.save_nested_test_data(DATASET, {"p1": {"full": _frame(5.0)}})
    with pytest.raises(RuntimeError, match="interrupted"):
        manager.save_nested_test_data(
            DATASET,
            {"p1": {"full": _frame(9.0), "bad": Unpicklable()}},  # type: ignore[dict-item]
        )

    loaded = manager.load_nested_test_data(DATASET, "test")
    assert loaded is not None
    pd.testing.assert_frame_equal(loaded["p1"]["full"], _frame(5.0))
    assert [p.name for p in _root(manager).iterdir()] == ["nested_test_data.pkl.gz"]


# ---------------------------------------------------------------------------
# Processing lock and snapshot garbage collection.
# ---------------------------------------------------------------------------


def _hold_lock_then_record(cache_root: str, log: str, name: str, hold: float) -> None:
    manager = CacheManager(cache_root=cache_root)
    with manager.processing_lock(DATASET):
        with open(log, "a") as handle:
            handle.write(f"{name}-in {time.time()}\n")
        time.sleep(hold)
        with open(log, "a") as handle:
            handle.write(f"{name}-out {time.time()}\n")


def test_processing_lock_serialises_processes(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    log = tmp_path / "log.txt"
    first = ctx.Process(
        target=_hold_lock_then_record, args=(str(tmp_path), str(log), "a", 1.0)
    )
    first.start()
    deadline = time.time() + 10
    while not log.exists() and time.time() < deadline:
        time.sleep(0.01)
    second = ctx.Process(
        target=_hold_lock_then_record, args=(str(tmp_path), str(log), "b", 0.0)
    )
    second.start()
    first.join(20)
    second.join(20)
    events = dict(line.split() for line in log.read_text().splitlines())
    assert float(events["b-in"]) >= float(events["a-out"])


def test_processing_lock_is_reentrant_and_released(manager: CacheManager) -> None:
    with manager.processing_lock(DATASET):
        with manager.processing_lock(DATASET):  # e.g. a loader calling write_snapshot
            manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    assert not cache_module._held_flocks
    lock_file = _root(manager) / cache_module.PROCESSING_LOCK_FILE
    with open(lock_file) as handle:  # released: another descriptor can take it
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock_is_free(lock_path: Path) -> bool:
    with open(lock_path) as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def test_forked_workers_take_no_part_in_the_parents_lock(
    manager: CacheManager,
) -> None:
    """A worker must neither outlive a killed parent's lock nor think it holds it."""
    ctx = multiprocessing.get_context("fork")
    forked, finish = ctx.Event(), ctx.Event()
    inherited = ctx.Value("i", -1)

    def _worker() -> None:
        inherited.value = len(cache_module._held_flocks)
        forked.set()
        finish.wait(30)

    worker = ctx.Process(target=_worker)
    with manager.processing_lock(DATASET):
        lock_path, (fd, _depth) = next(iter(cache_module._held_flocks.items()))
        worker.start()
        assert forked.wait(30)
        assert inherited.value == 0
        assert not _lock_is_free(lock_path)  # the parent still holds it
        # Close without unlocking, as the kernel does when the parent is killed.
        os.close(fd)
        freed = _lock_is_free(lock_path)
        cache_module._held_flocks[lock_path][0] = os.open(lock_path, os.O_RDWR)
    finish.set()
    worker.join(30)
    assert freed and worker.exitcode == 0


class _CountingLoader(DatasetBase):
    """Counts processing runs in a file, so separate processes can be compared."""

    def __init__(self, cache_root: str, counter: str) -> None:
        super().__init__()
        self.cache_manager = CacheManager(cache_root=cache_root)
        self.counter = Path(counter)
        self.use_cached = True

    @property
    def dataset_name(self) -> str:
        return DATASET

    @property
    def description(self) -> str:
        return "counting"

    def load_raw(self):
        return None

    def _process_and_cache_data(self):
        with open(self.counter, "a") as handle:
            handle.write("processed\n")
        time.sleep(0.5)
        data = {"p1": _frame(5.0)}
        self.cache_manager.save_full_processed_data(DATASET, data)
        return data


def _cold_start(cache_root: str, counter: str) -> None:
    loader = _CountingLoader(cache_root, counter)
    loader.load_data()
    assert loader.processed_data and "p1" in loader.processed_data


def test_concurrent_cold_starts_process_once(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    counter = tmp_path / "counter.txt"
    workers = [
        ctx.Process(target=_cold_start, args=(str(tmp_path), str(counter)))
        for _ in range(3)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)
    assert [worker.exitcode for worker in workers] == [0, 0, 0]
    assert counter.read_text().splitlines() == ["processed"]


def _damage_batches(manager: CacheManager) -> None:
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
    for batch in (snapshot.path / PATIENT_BATCHES_DIRNAME).iterdir():
        batch.write_bytes(b"not parquet")


class _PublishedWhileWaiting(CacheManager):
    """Publishes a snapshot the first ``damaged + 1`` times the lock is taken,
    as concurrent writers that finish while this process waits would; all but
    the last are unreadable. Records whether the lock was held during cached
    reads."""

    def __init__(self, cache_root: str, damaged: int = 0) -> None:
        super().__init__(cache_root=cache_root)
        self.to_publish = damaged + 1
        self.reads_under_lock: list[bool] = []

    @contextmanager
    def processing_lock(self, dataset_name: str):
        with super().processing_lock(dataset_name):
            # Saving takes the lock again, so count down first.
            publish, self.to_publish = self.to_publish, 0
            if publish:
                self.save_full_processed_data(DATASET, {"p1": _frame(7.0)})
                self.to_publish = publish - 1
                if self.to_publish:
                    _damage_batches(self)
            yield

    def load_processed_data(self, *args, **kwargs):
        self.reads_under_lock.append(bool(cache_module._held_flocks))
        return super().load_processed_data(*args, **kwargs)


@pytest.mark.parametrize("damaged", [0, 1])
def test_waiters_read_a_published_snapshot_after_releasing_the_lock(
    tmp_path: Path, damaged: int
) -> None:
    counter = tmp_path / "counter.txt"
    loader = _CountingLoader(str(tmp_path), str(counter))
    manager = _PublishedWhileWaiting(str(tmp_path), damaged=damaged)
    loader.cache_manager = manager
    loader.load_data()
    assert not counter.exists()  # it did not process
    assert loader.processed_data["p1"]["bg_mM"].iloc[0] == 7.0
    assert manager.reads_under_lock == [False] * (damaged + 1)


def test_a_damaged_snapshot_seen_before_waiting_is_reprocessed(
    tmp_path: Path,
) -> None:
    counter = tmp_path / "counter.txt"
    manager = CacheManager(cache_root=str(tmp_path))
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    snapshot = manager.current_snapshot(DATASET)
    _damage_batches(manager)
    loader = _CountingLoader(str(tmp_path), str(counter))
    loader.load_data()
    assert counter.read_text().splitlines() == ["processed"]
    assert manager.current_snapshot(DATASET) != snapshot


def test_use_cached_false_still_reprocesses(tmp_path: Path) -> None:
    counter = tmp_path / "counter.txt"
    _CountingLoader(str(tmp_path), str(counter)).load_data()
    loader = _CountingLoader(str(tmp_path), str(counter))
    loader.use_cached = False
    loader.load_data()
    assert counter.read_text().splitlines() == ["processed", "processed"]


def _snapshot_dirs(manager: CacheManager) -> list[str]:
    return sorted(p.name for p in (_root(manager) / SNAPSHOTS_DIRNAME).iterdir())


def test_superseded_snapshots_are_kept_for_the_retention_period(
    manager: CacheManager,
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    first = manager.current_snapshot(DATASET)
    manager.save_full_processed_data(DATASET, {"p1": _frame(6.0)})
    second = manager.current_snapshot(DATASET)
    assert (first.path / cache_module.SUPERSEDED_MARKER).exists()
    assert _snapshot_dirs(manager) == [first.snapshot_id, second.snapshot_id]

    # A reader that resolved the first snapshot can still read it.
    assert (
        manager.load_processed_data(DATASET, snapshot=first)["p1"]["bg_mM"].iloc[0]
        == 5.0
    )
    assert manager.collect_snapshots(DATASET) == []
    assert manager.collect_snapshots(DATASET, retention_seconds=0) == [first.path]
    assert _snapshot_dirs(manager) == [second.snapshot_id]


def test_publishing_collects_expired_snapshots(
    manager: CacheManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    manager.save_full_processed_data(DATASET, {"p1": _frame(6.0)})
    second = manager.current_snapshot(DATASET)
    monkeypatch.setattr(cache_module, "SNAPSHOT_RETENTION_SECONDS", 0)
    manager.save_full_processed_data(DATASET, {"p1": _frame(7.0)})
    third = manager.current_snapshot(DATASET)
    # The first expired; the second was superseded just now and is cleared
    # because retention is zero; the current one always stays.
    assert _snapshot_dirs(manager) == [third.snapshot_id]
    assert second.snapshot_id != third.snapshot_id


@pytest.mark.parametrize("marker", ["", "2024-01-0"], ids=["empty", "truncated"])
def test_gc_repairs_an_unreadable_superseded_marker(
    manager: CacheManager, marker: str
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    first = manager.current_snapshot(DATASET)
    manager.save_full_processed_data(DATASET, {"p1": _frame(6.0)})
    path = first.path / cache_module.SUPERSEDED_MARKER
    path.write_text(marker)  # as left by a process killed mid-write

    assert manager.collect_snapshots(DATASET) == []
    assert cache_module._superseded_at(first.path) is not None
    assert manager.collect_snapshots(DATASET, retention_seconds=0) == [first.path]


def test_gc_removes_abandoned_tmp_dirs_and_marks_unmarked_snapshots(
    manager: CacheManager,
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    current = manager.current_snapshot(DATASET)
    snapshots_dir = _root(manager) / SNAPSHOTS_DIRNAME
    abandoned = snapshots_dir / "20200101T000000000000Z-deadbeef.tmp"
    (abandoned / "patients").mkdir(parents=True)
    unmarked = snapshots_dir / "20200101T000000000000Z-cafef00d"
    unmarked.mkdir()
    legacy = _root(manager) / "p1_full.csv"
    legacy.write_text("x")

    removed = manager.collect_snapshots(DATASET)
    assert removed == [abandoned]
    # A snapshot that was never marked starts its retention period now.
    assert (unmarked / cache_module.SUPERSEDED_MARKER).exists()
    assert current.path.is_dir() and legacy.exists()
    assert manager.collect_snapshots(DATASET, retention_seconds=0) == [unmarked]
    assert manager.current_snapshot(DATASET) == current


# ---------------------------------------------------------------------------
# Batched Parquet layout.
# ---------------------------------------------------------------------------


def _mixed_patients() -> dict[str, pd.DataFrame]:
    """Patients whose columns differ in presence, order and dtype."""
    index = pd.date_range("2024-01-01", periods=4, freq="5min", name="datetime")
    return {
        "p1": pd.DataFrame(
            {
                "patient_id": "p1",
                "bg_mM": [5.0, 6.0, 7.0, 8.0],
                "steps": [1, 2, 3, 4],  # int64, widened to float beside p10
                "bolus_type": [np.nan] * 4,  # all-missing float beside p10's text
                "exercising": [True, False, True, True],  # absent for p10
            },
            index=index,
        ),
        "p10": pd.DataFrame(
            {
                "bolus_type": ["normal", None, "square", "normal"],
                "patient_id": "p10",
                "steps": [1.5, np.nan, 3.0, 4.0],
                "bg_mM": [5.0, np.nan, 7.0, 8.0],
            },
            index=index,
        ),
        "p2": pd.DataFrame(
            {"patient_id": "p2", "bg_mM": [1.0, 2.0], "steps": [7, 8]},
            index=pd.DatetimeIndex(["2024-02-01 00:00", "2024-02-01 00:05"]),
        ),
    }


@pytest.mark.parametrize(
    "batch_rows", [1, 1_000_000], ids=["file-per-patient", "one-file"]
)
def test_parquet_round_trip_is_exact(manager: CacheManager, batch_rows: int) -> None:
    """Each patient comes back with its own columns, order, dtypes and index."""
    data = _mixed_patients()
    with manager.write_snapshot(DATASET) as writer:
        writer.batch_rows = batch_rows
        writer.write_patients(data)
    snapshot = writer.snapshot
    assert snapshot is not None
    files = list((snapshot.path / PATIENT_BATCHES_DIRNAME).iterdir())
    assert len(files) == (3 if batch_rows == 1 else 1)

    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None
    for patient_id, frame in data.items():
        expected = frame.rename_axis("datetime")  # the index is always named datetime
        pd.testing.assert_frame_equal(loaded[patient_id], expected, check_freq=False)


def test_parquet_keeps_integers_float64_cannot_represent(
    manager: CacheManager,
) -> None:
    """Gaps must not route large integers (e.g. nanosecond times) through float64."""
    index = pd.date_range("2024-01-01", periods=2, freq="5min", name="datetime")
    big = 2**53 + 1
    data = {
        "p1": pd.DataFrame(
            {"bg_mM": [5.0, 6.0], "t": np.array([big, -big], dtype="int64")},
            index=index,
        ),
        "p2": pd.DataFrame({"bg_mM": [5.0, 6.0]}, index=index),
        "p3": pd.DataFrame({"bg_mM": [5.0, 6.0], "t": [np.nan, np.nan]}, index=index),
        "p4": pd.DataFrame(
            {"bg_mM": [5.0, 6.0], "t": pd.array([big, None], dtype="Int64")},
            index=index,
        ),
    }
    manager.save_full_processed_data(DATASET, data)
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None
    for patient_id, frame in data.items():
        pd.testing.assert_frame_equal(loaded[patient_id], frame, check_freq=False)


@pytest.mark.parametrize(
    "batch_rows", [1, 1_000_000], ids=["file-per-patient", "one-file"]
)
def test_parquet_restores_nullable_dtypes(
    manager: CacheManager, batch_rows: int
) -> None:
    """Nullable pandas dtypes (e.g. Tamborlane's Int8 flags) come back as written."""
    index = pd.date_range("2024-01-01", periods=3, freq="5min", name="datetime")
    data = {
        "p1": pd.DataFrame(
            {
                "flag": pd.array([1, None, 0], dtype="Int8"),
                "ok": pd.array([True, None, False], dtype="boolean"),
                "dose": pd.array([1.5, None, 2.0], dtype="Float64"),
            },
            index=index,
        ),
        "p2": pd.DataFrame(
            {
                "flag": pd.array([1, 1, 0], dtype="Int8"),
                "ok": pd.array([True, True, False], dtype="boolean"),
                "dose": [1.0, 2.0, np.nan],  # plain float beside p1's Float64
            },
            index=index,
        ),
    }
    with manager.write_snapshot(DATASET) as writer:
        writer.batch_rows = batch_rows
        writer.write_patients(data)
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None
    for patient_id, frame in data.items():
        pd.testing.assert_frame_equal(loaded[patient_id], frame, check_freq=False)


def test_parquet_returns_patients_in_the_csv_cache_order(manager: CacheManager) -> None:
    """Holdout selection samples from key order, so it must not change with the layout."""
    data = {pid: _frame(5.0, pid) for pid in ["p2", "p1", "p10", "p1_a", "a"]}
    manager.save_full_processed_data(DATASET, data, layout=PATIENT_CSV_LAYOUT)
    csv_order = list(manager.load_processed_data(DATASET) or {})
    manager.save_full_processed_data(DATASET, data)
    parquet_order = list(manager.load_processed_data(DATASET) or {})
    assert parquet_order == csv_order == ["a", "p10", "p1_a", "p1", "p2"]


def test_parquet_keep_columns_reads_only_those_columns(manager: CacheManager) -> None:
    manager.save_full_processed_data(DATASET, _mixed_patients())
    loaded = manager.load_processed_data(DATASET, keep_columns=["bg_mM", "exercising"])
    assert loaded is not None
    assert list(loaded["p1"].columns) == ["bg_mM", "exercising"]
    assert list(loaded["p10"].columns) == ["bg_mM"]
    assert loaded["p1"]["exercising"].dtype == bool
    assert loaded["p1"].index.name == "datetime"


def test_parquet_patients_with_incompatible_columns_go_to_separate_files(
    manager: CacheManager,
) -> None:
    index = pd.date_range("2024-01-01", periods=2, freq="5min", name="datetime")
    data = {
        "p1": pd.DataFrame({"bg_mM": [5.0, 6.0], "device": [1.0, 2.0]}, index=index),
        "p2": pd.DataFrame({"bg_mM": [5.0, 6.0], "device": ["a", "b"]}, index=index),
    }
    manager.save_full_processed_data(DATASET, data)
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
    assert len(list((snapshot.path / PATIENT_BATCHES_DIRNAME).iterdir())) == 2
    assert snapshot.manifest["columns"]["device"] == "mixed"
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None
    for patient_id, frame in data.items():
        pd.testing.assert_frame_equal(loaded[patient_id], frame, check_freq=False)


@pytest.mark.parametrize("name", [None, ("a", "b"), pd.Timestamp("2024-01-01")])
def test_parquet_accepts_any_index_name(manager: CacheManager, name: object) -> None:
    frame = _frame(5.0)
    frame.index.name = name
    manager.save_full_processed_data(DATASET, {"p1": frame})
    loaded = manager.load_full_processed_data(DATASET)
    assert loaded is not None
    pd.testing.assert_frame_equal(
        loaded["p1"], _frame(5.0), check_dtype=False, check_freq=False
    )


def test_parquet_index_is_normalised_like_the_csv_cache(manager: CacheManager) -> None:
    times = pd.date_range("2024-01-01", periods=2, freq="5min")
    data = {
        # datetime as a column beside a default index
        "p1": pd.DataFrame({"datetime": times, "bg_mM": [5.0, 6.0]}),
        # datetime both as the index and as a column
        "p2": pd.DataFrame(
            {"datetime": times, "bg_mM": [5.0, 6.0]},
            index=pd.DatetimeIndex(times, name="datetime"),
        ),
        # unnamed DatetimeIndex
        "p3": pd.DataFrame({"bg_mM": [5.0, 6.0]}, index=pd.DatetimeIndex(times)),
    }
    manager.save_full_processed_data(DATASET, data)
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None
    for patient_id in data:
        frame = loaded[patient_id]
        assert list(frame.columns) == ["bg_mM"], patient_id
        assert (
            isinstance(frame.index, pd.DatetimeIndex) and frame.index.name == "datetime"
        )
        assert list(frame.index) == list(times)


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({0: [1.0]}),
        pd.DataFrame({"__index__": [1.0]}),
        pd.DataFrame([[1.0, 2.0]], columns=["a", "a"]),
        pd.DataFrame(
            {"a": [1.0]},
            index=pd.MultiIndex.from_tuples([("x", 1)]),
        ),
        pd.DataFrame({"mixed": pd.Series([1, "a"], dtype=object)}),
    ],
    ids=[
        "non-string-column",
        "reserved-column",
        "duplicate-columns",
        "multiindex",
        "mixed-object",
    ],
)
def test_parquet_rejects_frames_it_cannot_store_faithfully(
    manager: CacheManager, frame: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="Cannot cache"):
        manager.save_full_processed_data(DATASET, {"p1": frame})
    assert manager.current_snapshot(DATASET) is None


# ---------------------------------------------------------------------------
# Every processed-cache writer goes through CacheManager.
# ---------------------------------------------------------------------------

_SCANNED_ROOTS = ("src", "experiments", "scripts")
_ALLOWED = {"src/data/cache_manager.py"}


def _processed_path_uses(tree: ast.AST) -> list[int]:
    """Lines building a processed-cache path without going through a snapshot."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "attr", getattr(func, "id", None))
            if name == "get_absolute_path_by_type":
                args = [*node.args[1:2]]
                args += [kw.value for kw in node.keywords if kw.arg == "data_type"]
                if any(
                    isinstance(a, ast.Constant) and a.value == "processed" for a in args
                ):
                    lines.append(node.lineno)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if any(
                isinstance(side, ast.Constant) and side.value == "processed"
                for side in (node.left, node.right)
            ):
                lines.append(node.lineno)
    return lines


def test_processed_paths_are_only_built_by_the_cache_manager() -> None:
    offenders: list[str] = []
    for root in _SCANNED_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            relative = path.relative_to(REPO_ROOT).as_posix()
            if relative in _ALLOWED:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            offenders += [f"{relative}:{line}" for line in _processed_path_uses(tree)]
    assert not offenders, (
        "Processed data must be written and read through CacheManager snapshots "
        "(write_snapshot / save_full_processed_data / current_snapshot); found "
        f"direct processed paths at: {offenders}"
    )


def test_scan_detects_direct_processed_paths() -> None:
    source = (
        "cm.get_absolute_path_by_type(name, 'processed')\n"
        "cm.get_absolute_path_by_type(name, data_type='processed')\n"
        "root / 'cache' / name / 'processed'\n"
        "cm.get_absolute_path_by_type(name, 'raw')\n"
    )
    assert _processed_path_uses(ast.parse(source)) == [1, 2, 3]
