"""Processed-cache snapshots: atomic publication, reader isolation, writer routing."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from src.data import cache_manager as cache_module
from src.data.cache_manager import (
    CURRENT_SNAPSHOT_FILE,
    PATIENT_CSV_LAYOUT,
    SNAPSHOT_FORMAT_VERSION,
    SNAPSHOT_MANIFEST_FILE,
    SNAPSHOTS_DIRNAME,
    CacheManager,
)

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
    assert manifest["layout"] == PATIENT_CSV_LAYOUT
    assert manifest["patient_count"] == 2
    assert manifest["dataset"] == DATASET
    assert manifest["glucose_policy"] == root.name
    assert manifest["columns"]["bg_mM"] == "float64"
    assert manifest["created_at"] and manifest["git_commit"]
    assert sorted(p.name for p in snapshot.path.glob("*.csv")) == [
        "p1_full.csv",
        "p2_full.csv",
    ]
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

    manager.save_full_processed_data(DATASET, data)
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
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


def test_failed_write_keeps_previous_snapshot(
    manager: CacheManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    before = manager.current_snapshot(DATASET)
    assert before is not None

    write_csv = pd.DataFrame.to_csv
    calls = {"n": 0}

    def _fail_second(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return write_csv(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", _fail_second)
    with pytest.raises(OSError, match="disk full"):
        manager.save_full_processed_data(
            DATASET, {"p1": _frame(9.0), "p2": _frame(9.0, "p2")}
        )

    after = manager.current_snapshot(DATASET)
    assert after is not None and after.snapshot_id == before.snapshot_id
    snapshots_dir = _root(manager) / SNAPSHOTS_DIRNAME
    assert [p.name for p in snapshots_dir.iterdir()] == [before.snapshot_id]
    loaded = manager.load_processed_data(DATASET)
    assert loaded is not None and loaded["p1"]["bg_mM"].iloc[0] == 5.0


def test_failed_table_invalidation_leaves_no_temporary_directory(
    manager: CacheManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    before = manager.current_snapshot(DATASET)
    assert before is not None

    def _fail(dataset_name: str) -> None:
        raise OSError("read-only tables")

    monkeypatch.setattr(manager, "invalidate_patient_tables", _fail)
    with pytest.raises(OSError, match="read-only tables"):
        manager.save_full_processed_data(DATASET, {"p1": _frame(9.0)})

    assert manager.current_snapshot(DATASET) == before
    snapshots_dir = _root(manager) / SNAPSHOTS_DIRNAME
    assert [p.name for p in snapshots_dir.iterdir()] == [before.snapshot_id]


def test_reader_during_rewrite_sees_the_complete_previous_snapshot(
    manager: CacheManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0), "p2": _frame(6.0)})
    seen: list[dict[str, pd.DataFrame] | None] = []
    write_csv = pd.DataFrame.to_csv

    def _read_mid_write(self, *args, **kwargs):
        seen.append(manager.load_processed_data(DATASET))
        return write_csv(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", _read_mid_write)
    manager.save_full_processed_data(
        DATASET, {"p1": _frame(9.0), "p2": _frame(9.0, "p2"), "p3": _frame(9.0, "p3")}
    )
    monkeypatch.undo()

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


def test_unusable_snapshots_read_as_missing(manager: CacheManager) -> None:
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0), "p2": _frame(6.0)})
    snapshot = manager.current_snapshot(DATASET)
    assert snapshot is not None
    manifest_path = snapshot.path / SNAPSHOT_MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())

    # A patient file removed by hand: reprocess rather than load a partial dataset.
    (snapshot.path / "p2_full.csv").unlink()
    assert manager.load_processed_data(DATASET) is None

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


def test_saving_advances_patient_table_generation(manager: CacheManager) -> None:
    before = manager.patient_tables_generation(DATASET)
    manager.save_full_processed_data(DATASET, {"p1": _frame(5.0)})
    assert manager.patient_tables_generation(DATASET) != before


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
