# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The stage framework: what counts as finished, and what a stage runs."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from src.workflows.study import cli
from src.workflows.study.runner import run_tasks
from src.workflows.study.state import (
    LOG,
    RECORD,
    Inspector,
    Record,
    State,
    changed_keys,
    task_lock,
)
from src.workflows.study.tasks import Result, Stage, Study, Task, TaskError


class Bench:
    """Two stages, ``bake`` and ``eat``, whose work writes down what it did."""

    def __init__(self, root: Path):
        self.root = root
        self.did: list[str] = []
        self.sugar = 1
        self.version: str | None = None
        self.broken: set[str] = set()
        self.redo = True

    def _work(self, attempt) -> Result:
        name = str(attempt.task)
        self.did.append(name)
        if name in self.broken:
            raise TaskError("the oven is cold")
        out = attempt.folder / "out.txt"
        out.write_text(name)
        for needed in attempt.task.needs:
            assert attempt.values(needed) == {"from": str(needed)}
            assert attempt.output(needed, "file").read_text() == str(needed)
        return Result({"from": name}, {"file": out}, version=self.version)

    def study(self, _config: Path | None = None) -> Study:
        bake = [
            Task(
                "bake",
                name,
                self.root / "bake" / name,
                self._work,
                settings={"sugar": self.sugar, "tin": {"size": (1, 2)}},
                labels={"cake": name},
                redo_when_outdated=self.redo,
            )
            for name in ("plum", "nut")
        ]
        eat = [
            Task("eat", t.name, self.root / "eat" / t.name, self._work, needs=(t,))
            for t in bake
        ]
        return Study("tea", [Stage("bake", "", bake), Stage("eat", "", eat)])

    def run(self, stage: str) -> bool:
        self.did.clear()
        return run_tasks(self.study().stage(stage).tasks, [0], say=lambda _: None)

    def states(self) -> dict[str, State]:
        inspect = Inspector()
        study = self.study()
        return {str(t): inspect(t).state for s in study.stages for t in s.tasks}

    def reason(self, name: str) -> str:
        inspect = Inspector()
        tasks = [t for s in self.study().stages for t in s.tasks]
        return next(inspect(t).reason for t in tasks if str(t) == name)


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


def test_a_stage_runs_once(bench: Bench) -> None:
    assert bench.run("bake")
    assert bench.did == ["bake plum", "bake nut"]
    assert bench.run("bake")
    assert bench.did == []


def test_a_task_waits_for_what_it_needs(bench: Bench) -> None:
    assert not bench.run("eat")
    assert bench.did == []
    assert bench.states()["eat plum"] is State.NOT_STARTED
    bench.run("bake")
    assert bench.run("eat")


def test_a_failure_is_recorded_and_the_next_task_goes_on(bench: Bench) -> None:
    bench.broken = {"bake plum"}
    assert not bench.run("bake")
    assert bench.did == ["bake plum", "bake nut"]
    assert bench.states()["bake plum"] is State.FAILED
    assert bench.reason("bake plum") == "the oven is cold"
    assert "TaskError" in (bench.root / "bake" / "plum" / LOG).read_text()
    # Only the cake that exists can be eaten.
    assert not bench.run("eat")
    assert bench.did == ["eat nut"]
    bench.broken = set()
    assert bench.run("bake")
    assert bench.did == ["bake plum"]


def test_work_without_its_output_fails(bench: Bench, tmp_path: Path) -> None:
    lost = Task(
        "s", "t", tmp_path / "t", lambda _: Result(outputs={"file": tmp_path / "no"})
    )
    assert not run_tasks([lost], [0], say=lambda _: None)
    assert "it left no file at" in Inspector()(lost).reason


def test_deleting_a_folder_undoes_the_task(bench: Bench) -> None:
    bench.run("bake")
    folder = bench.root / "bake" / "nut"
    for file in folder.iterdir():
        file.unlink()
    folder.rmdir()
    assert bench.states()["bake nut"] is State.NOT_STARTED


def test_a_missing_output_makes_the_work_outdated(bench: Bench) -> None:
    bench.run("bake")
    (bench.root / "bake" / "nut" / "out.txt").unlink()
    assert bench.states()["bake nut"] is State.OUTDATED
    assert "out.txt is missing" in bench.reason("bake nut")
    assert bench.run("bake")
    assert bench.did == ["bake nut"]


def test_changed_settings_make_the_work_and_what_follows_outdated(
    bench: Bench,
) -> None:
    bench.run("bake")
    bench.run("eat")
    bench.sugar = 2
    assert set(bench.states().values()) == {State.OUTDATED}
    assert bench.reason("bake nut") == "settings changed: sugar"
    assert bench.reason("eat nut") == "bake nut is outdated"
    bench.run("bake")
    assert bench.reason("eat nut") == "bake nut has changed"
    assert bench.run("eat")
    assert set(bench.states().values()) == {State.FINISHED}


def test_the_same_content_leaves_what_follows_finished(bench: Bench) -> None:
    bench.version = "same"
    bench.run("bake")
    bench.run("eat")
    (bench.root / "bake" / "nut" / RECORD).unlink()
    bench.run("bake")
    assert bench.states()["eat nut"] is State.FINISHED


def test_something_outside_the_study_can_make_work_outdated(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_text("1")
    task = Task(
        "s",
        "t",
        tmp_path / "t",
        lambda _: Result({"read": source.read_text()}),
        outdated_by=lambda values: (
            "" if values["read"] == source.read_text() else "the source has changed"
        ),
    )
    assert run_tasks([task], [0], say=lambda _: None)
    assert Inspector()(task).state is State.FINISHED
    source.write_text("2")
    assert Inspector()(task).reason == "the source has changed"
    assert run_tasks([task], [0], say=lambda _: None)
    assert Inspector()(task).state is State.FINISHED


def test_work_that_cannot_be_redone_is_left_alone(bench: Bench) -> None:
    bench.redo = False
    bench.broken = {"bake plum"}
    bench.run("bake")
    bench.sugar = 2
    bench.broken = set()
    # Neither the finished nor the half-done work is touched.
    assert not bench.run("bake")
    assert bench.did == []
    bench.sugar = 1
    assert bench.run("bake")
    assert bench.did == ["bake plum"]


def test_the_study_can_be_moved(bench: Bench, tmp_path: Path) -> None:
    bench.root = tmp_path / "before"
    bench.run("bake")
    (tmp_path / "before").rename(tmp_path / "after")
    bench.root = tmp_path / "after"
    assert bench.states()["bake nut"] is State.FINISHED


def test_a_task_somebody_else_works_on_is_skipped(bench: Bench) -> None:
    folder = bench.root / "bake" / "plum"
    with task_lock(folder):
        assert bench.states()["bake plum"] is State.RUNNING
        assert not bench.run("bake")
        assert bench.did == ["bake nut"]
    assert bench.states()["bake plum"] is State.NOT_STARTED


def test_changed_keys_names_nested_settings() -> None:
    old = {"a": 1, "b": {"c": 1, "d": 2}, "e": [1]}
    new = {"a": 1, "b": {"c": 1, "d": 3}, "f": None}
    assert changed_keys(old, new) == ["b.d", "e"]


_PROGRAM = textwrap.dedent(
    """
    import signal
    import sys
    from pathlib import Path
    from src.workflows.study import cli
    from src.workflows.study.tasks import Result, Stage, Study, Task

    # A shell starts its background jobs, and so perhaps these tests, with
    # Ctrl-C ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    root = Path(sys.argv[1])
    child = "import os, sys, time; from pathlib import Path; "
    child += "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"

    def work(attempt):
        if not (root / "quick").exists():
            attempt.run([sys.executable, "-c", child, root / "child"])
        return Result()

    study = Study("s", [Stage("nap", "", [Task("nap", "one", root / "nap", work)])])
    sys.exit(cli.main(["nap", "--config", "x"], load=lambda _: study, prog="",
                      description="", stages={"nap": ""}, filters={}))
    """
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] != "Z"


def _wait_for(condition, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited too long"
        time.sleep(0.05)


@pytest.mark.parametrize("how", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
def test_a_stopped_stage_goes_on_where_it_was(tmp_path: Path, how, request) -> None:
    script = tmp_path / "program.py"
    script.write_text(_PROGRAM)
    command = [sys.executable, str(script), str(tmp_path)]
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    nap = Task("nap", "one", tmp_path / "nap", lambda _: Result())
    program = subprocess.Popen(command, env=env)
    request.addfinalizer(program.kill)
    child = tmp_path / "child"
    _wait_for(lambda: child.exists() and child.read_text())
    pid = int(child.read_text())
    assert Inspector()(nap).state is State.RUNNING

    program.send_signal(how)
    assert program.wait(timeout=40) != 0
    if how == signal.SIGKILL:
        # The program it started still works, so nobody else may start.
        assert _alive(pid)
        assert Inspector()(nap).state is State.RUNNING
        os.kill(pid, signal.SIGKILL)
    _wait_for(lambda: not _alive(pid))
    _wait_for(lambda: Inspector()(nap).state is State.INTERRUPTED)

    (tmp_path / "quick").touch()
    assert subprocess.run(command, env=env).returncode == 0
    assert Inspector()(nap).state is State.FINISHED


def test_programs_run_side_by_side_on_the_given_gpus(tmp_path: Path) -> None:
    code = "import os, sys; open(sys.argv[1], 'w').write(os.environ['CUDA_VISIBLE_DEVICES'])"

    def work(attempt):
        attempt.run(
            *([sys.executable, "-c", code, tmp_path / str(i)] for i in range(3))
        )
        return Result()

    assert run_tasks([Task("s", "t", tmp_path / "t", work)], [4, 6], say=lambda _: None)
    assert [(tmp_path / str(i)).read_text() for i in range(3)] == ["4", "6", "4"]


def test_a_program_that_fails_fails_the_task(tmp_path: Path) -> None:
    def work(attempt):
        attempt.run([sys.executable, "-c", "print('oh no'); raise SystemExit(3)"])
        return Result()

    task = Task("s", "t", tmp_path / "t", work)
    assert not run_tasks([task], [0], say=lambda _: None)
    assert Inspector()(task).reason == "exit code 3, after: oh no"
    assert "oh no" in (task.folder / LOG).read_text()


def test_what_the_work_prints_and_logs_goes_to_its_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def work(_attempt) -> Result:
        print("printed")
        logging.getLogger("some.library").warning("logged")
        return Result()

    task = Task("bake", "plum", tmp_path / "plum", work)
    console = logging.StreamHandler()
    logging.getLogger().addHandler(console)
    try:
        assert run_tasks([task], [0])
        assert console in logging.getLogger().handlers
    finally:
        logging.getLogger().removeHandler(console)

    log = (tmp_path / "plum" / LOG).read_text()
    assert "printed" in log and "logged" in log
    shown = capsys.readouterr()
    assert "bake plum: finished" in shown.out
    assert "printed" not in shown.out and "logged" not in shown.err


class TestCommandLine:
    def _main(self, bench: Bench, *argv: str) -> int:
        return cli.main(
            [*argv, "--config", "tea.yaml"],
            load=bench.study,
            prog="tea",
            description="",
            stages={"bake": "Bake.", "eat": "Eat."},
            filters={"cake": "which cake"},
        )

    def test_a_stage_can_be_limited(self, bench: Bench) -> None:
        assert self._main(bench, "bake", "--cake", "nut") == 0
        assert bench.did == ["bake nut"]

    def test_the_exit_code_says_whether_all_is_finished(self, bench: Bench) -> None:
        bench.broken = {"bake nut"}
        assert self._main(bench, "bake") == 1
        bench.broken = set()
        assert self._main(bench, "bake") == 0

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (("bake", "--cake", "mud"), "no cake ['mud']"),
            (("eat", "--cake", "nut"), "--cake does not apply here"),
        ],
    )
    def test_a_wrong_selection(self, bench: Bench, capsys, argv, message) -> None:
        assert self._main(bench, *argv) == 2
        assert message in capsys.readouterr().err

    def test_a_dry_run_only_talks(self, bench: Bench, capsys) -> None:
        assert self._main(bench, "bake", "--dry-run") == 0
        assert self._main(bench, "eat", "--dry-run") == 0
        assert bench.did == []
        out = capsys.readouterr().out
        assert "bake nut: would run (not started)" in out
        assert "eat nut: cannot start yet: bake nut is not started" in out

    def test_status(self, bench: Bench, capsys) -> None:
        bench.broken = {"bake nut"}
        self._main(bench, "bake")
        capsys.readouterr()
        assert self._main(bench, "status") == 0
        out = capsys.readouterr().out
        rows = {line.split()[0]: line.split() for line in out.splitlines() if line}
        # tasks, finished, running, failed, interrupted, outdated, not started
        assert rows["bake"][1:] == ["2", "1", "-", "1", "-", "-", "-"]
        assert rows["eat"][1:] == ["2", "-", "-", "-", "-", "-", "2"]
        assert "failed: bake nut (the oven is cold)" in out
        assert "next stage: bake" in out

    def test_status_explains_the_cause_of_outdated_work_once(
        self, bench: Bench, capsys
    ) -> None:
        self._main(bench, "bake")
        self._main(bench, "eat")
        bench.sugar = 2
        capsys.readouterr()
        self._main(bench, "status")
        out = capsys.readouterr().out
        assert "outdated: bake nut (settings changed: sugar)" in out
        assert "outdated: eat" not in out
        assert "2 more are outdated because they are built on these" in out


def test_the_record_is_plain_json(bench: Bench) -> None:
    bench.run("bake")
    folder = bench.root / "bake" / "nut"
    record = json.loads((folder / RECORD).read_text())
    assert record["state"] == "finished"
    assert record["outputs"] == {"file": "out.txt"}
    assert Record.read(folder) == Record(**record)
