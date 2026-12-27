# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Runs the tasks of a stage that are not finished, one after the other."""

from __future__ import annotations

import logging
import os
import subprocess
import time
import traceback
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import IO, Any, Optional

from .state import LOG, Busy, Inspector, Record, State, as_json, task_lock
from .tasks import Task, TaskError

#: The programs a task starts run from here.
_REPOSITORY = str(Path(__file__).resolve().parents[3])
#: Seconds a stopped program gets to finish what it is writing.
_GRACE_SECONDS = 30


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Attempt:
    """What a task's work gets to do its work with."""

    task: Task
    #: The devices the work may use, as CUDA numbers them. ``-1`` is the CPU.
    gpus: Sequence[int]
    #: When the attempt started, in a form that can name a folder.
    stamp: str
    log: IO[str]
    _lock_fd: int
    _inputs: Mapping[Task, Record]

    @property
    def folder(self) -> Path:
        return self.task.folder

    def values(self, needed: Task) -> Mapping[str, Any]:
        """What *needed* returned as ``Result.values``."""
        return self._inputs[needed].values

    def output(self, needed: Task, name: str) -> Path:
        """Where *needed* left its output *name*."""
        return self._inputs[needed].output(needed.folder, name)

    def run(
        self, *commands: Sequence[object], env: Optional[Mapping[str, str]] = None
    ) -> None:
        """Run programs side by side, from the repository root, into the log.

        With several, each gets one of the attempt's devices in turn.

        Raises:
            TaskError: When one ends with an error.
        """
        running: list[subprocess.Popen[bytes]] = []
        try:
            for number, command in enumerate(commands):
                gpu = self.gpus[number % len(self.gpus)]
                argv = [str(part) for part in command]
                self.log.write(f"$ CUDA_VISIBLE_DEVICES={gpu} {' '.join(argv)}\n")
                self.log.flush()
                running.append(
                    subprocess.Popen(
                        argv,
                        cwd=_REPOSITORY,
                        env={
                            **os.environ,
                            "PYTHONPATH": _REPOSITORY,
                            "CUDA_VISIBLE_DEVICES": str(gpu),
                            **(env or {}),
                        },
                        stdin=subprocess.DEVNULL,
                        stdout=self.log,
                        stderr=subprocess.STDOUT,
                        # The lock stays held for as long as the program runs,
                        # even if this process is killed.
                        pass_fds=(self._lock_fd,),
                    )
                )
            codes = [program.wait() for program in running]
        except BaseException:
            _stop(running)
            raise
        failed = [code for code in codes if code != 0]
        if failed:
            self.log.flush()
            raise TaskError(
                f"exit code {failed[0]}, after: {_last_line(self.folder / LOG)}"
            )


def _last_line(path: Path) -> str:
    """What a program said last: for a Python error, the error itself."""
    with open(path, "rb") as log:
        log.seek(max(0, path.stat().st_size - 4096))
        lines = log.read().decode("utf-8", errors="replace").split("\n")
    return next((line.strip()[:300] for line in reversed(lines) if line.strip()), "")


def _stop(programs: Sequence[subprocess.Popen[bytes]]) -> None:
    for program in programs:
        if program.poll() is None:
            program.terminate()
    for program in programs:
        try:
            program.wait(timeout=_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            program.kill()
            program.wait()


@contextmanager
def _open_log(folder: Path, title: str) -> Iterator[IO[str]]:
    """The task's log, which also gets what this process prints and logs."""
    root = logging.getLogger()
    with open(folder / LOG, "a", encoding="utf-8") as log:
        log.write(f"\n===== {_now()} {title} =====\n")
        log.flush()
        handlers = root.handlers
        root.handlers = list[logging.Handler]([logging.StreamHandler(log)])
        try:
            with redirect_stdout(log), redirect_stderr(log):
                yield log
        finally:
            root.handlers = handlers


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min"
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def run_task(task: Task, gpus: Sequence[int]) -> tuple[State, str]:
    """Do *task*'s work unless it is finished. Returns the state and a remark."""
    try:
        with task_lock(task.folder) as lock_fd:
            return _run_locked(task, gpus, lock_fd)
    except Busy:
        return State.RUNNING, "another process is working on it"


def _run_locked(task: Task, gpus: Sequence[int], lock_fd: int) -> tuple[State, str]:
    inspect = Inspector()
    missing = inspect.missing_needs(task)
    if missing:
        listed = ", ".join(
            f"{needed} is {st.state.value}" for needed, st in missing[:3]
        )
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        return State.NOT_STARTED, f"cannot start: {listed}{more}"

    # The lock is ours, so look at the record alone: another process may have
    # finished the work while this one waited.
    previous = Record.read(task.folder)
    if previous is not None:
        outdated = inspect.outdated_reason(task, previous)
        if previous.state == "finished" and not outdated:
            return State.FINISHED, "already finished"
        if outdated and not task.redo_when_outdated:
            return State.OUTDATED, (
                f"{outdated}. It cannot go on from the work done so far. Undo the "
                f"change, give the study another name, or delete {task.folder}"
            )

    inputs = {needed: Record.read(needed.folder) for needed in task.needs}
    known = {needed: record for needed, record in inputs.items() if record}
    record = Record(
        state="running",
        settings=as_json(task.settings),
        inputs={str(needed): r.version or "" for needed, r in known.items()},
        started_at=_now(),
    )
    record.write(task.folder)
    started = time.monotonic()
    with _open_log(task.folder, str(task)) as log:
        attempt = Attempt(
            task=task,
            gpus=gpus,
            stamp=datetime.now().strftime("%Y%m%d_%H%M%S"),
            log=log,
            _lock_fd=lock_fd,
            _inputs=known,
        )
        try:
            result = task.work(attempt)
            for name, path in result.outputs.items():
                if not path.exists():
                    raise TaskError(f"it left no {name} at {path}")
        except Exception as exc:  # noqa: BLE001 - recorded; the next task goes on
            log.write(traceback.format_exc())
            message = str(exc) if isinstance(exc, TaskError) else repr(exc)
            record.state, record.error = "failed", message
        else:
            record.state = "finished"
            record.values = as_json(result.values)
            record.outputs = {
                name: os.path.relpath(path, task.folder)
                for name, path in result.outputs.items()
            }
            record.version = result.version or uuid.uuid4().hex
    record.ended_at = _now()
    record.seconds = round(time.monotonic() - started, 1)
    record.write(task.folder)
    took = _duration(record.seconds)
    if record.state == "failed":
        return State.FAILED, (
            f"after {took}: {record.error}\n      log: {task.folder / LOG}"
        )
    return State.FINISHED, f"in {took}"


def run_tasks(
    tasks: Sequence[Task],
    gpus: Sequence[int],
    say: Callable[[str], None] = partial(print, flush=True),
) -> bool:
    """Go through *tasks* in order; a failure does not stop the ones after it.

    Returns:
        Whether every one of them is finished.
    """
    ends: dict[State, int] = {}
    for number, task in enumerate(tasks, start=1):
        place = f"[{number}/{len(tasks)}] {task}"
        if Inspector()(task).finished:
            say(f"{place}: already finished")
            state = State.FINISHED
        else:
            say(f"{place}: starting")
            state, remark = run_task(task, gpus)
            say(f"{place}: {state.value} {remark}".rstrip())
        ends[state] = ends.get(state, 0) + 1
    say(", ".join(f"{count} {state.value}" for state, count in ends.items()))
    return set(ends) <= {State.FINISHED}
