# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""A task's record on disk, its lock, and the state they add up to.

The record (``record.json`` in the task's folder) is written when the work
starts and again when it ends. The lock (``lock``) is held by the process that
does the work and by the programs it starts, so a record that says "running"
while nobody holds the lock belongs to work that was stopped.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from .tasks import Task

RECORD = "record.json"
LOCK = "lock"
LOG = "log.txt"


class State(str, Enum):
    """Where a task stands."""

    FINISHED = "finished"
    RUNNING = "running"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    OUTDATED = "outdated"
    NOT_STARTED = "not started"


@dataclass
class Record:
    """What is written about the last time a task ran."""

    #: ``running``, ``finished`` or ``failed``.
    state: str
    settings: dict[str, Any]
    #: The version each needed task had, by the task's full name.
    inputs: dict[str, str]
    started_at: str
    ended_at: Optional[str] = None
    seconds: Optional[float] = None
    error: Optional[str] = None
    version: Optional[str] = None
    values: dict[str, Any] = field(default_factory=dict)
    #: Relative to the task's folder, so that a study's folders can be moved.
    outputs: dict[str, str] = field(default_factory=dict)

    def write(self, folder: Path) -> None:
        """Replace the record in one step, so a reader never sees half of it."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / RECORD
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        partial.replace(path)

    @classmethod
    def read(cls, folder: Path) -> Optional[Record]:
        path = folder / RECORD
        if not path.is_file():
            return None
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def output(self, folder: Path, name: str) -> Path:
        return Path(os.path.normpath(folder / self.outputs[name]))


def as_json(settings: Mapping[str, Any]) -> dict[str, Any]:
    """*settings* as they read back from a record, so the two compare equal."""
    return json.loads(json.dumps(settings))


class Busy(RuntimeError):
    """Another process is doing the task's work."""


@contextmanager
def task_lock(folder: Path, patience: float = 1.0) -> Iterator[int]:
    """Hold the task's lock; yields its file descriptor.

    Waits up to *patience* seconds, because ``status`` takes the lock for a
    moment to see whether anybody holds it.

    Raises:
        Busy: When another process keeps it.
    """
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder / LOCK, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        deadline = time.monotonic() + patience
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise Busy(str(folder)) from None
                time.sleep(0.05)
        yield fd
    finally:
        os.close(fd)


def is_locked(folder: Path) -> bool:
    """Whether some process is doing the task's work now."""
    path = folder / LOCK
    if not path.is_file():
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


@dataclass(frozen=True)
class Standing:
    """A task's state, and why."""

    state: State
    #: One line; empty when there is nothing to add to the state.
    reason: str = ""
    record: Optional[Record] = None

    @property
    def finished(self) -> bool:
        return self.state is State.FINISHED


class Inspector:
    """Works out the standing of tasks, reading each record once.

    Make a new one to see changes on disk.
    """

    def __init__(self) -> None:
        self._known: dict[Task, Standing] = {}

    def __call__(self, task: Task) -> Standing:
        if task not in self._known:
            self._known[task] = self._inspect(task)
        return self._known[task]

    def _inspect(self, task: Task) -> Standing:
        record = Record.read(task.folder)
        if is_locked(task.folder):
            since = f"since {record.started_at}" if record else ""
            return Standing(State.RUNNING, since, record)
        if record is None:
            return Standing(State.NOT_STARTED)
        if record.state == "running":
            reason = f"started {record.started_at} and was stopped"
            return Standing(State.INTERRUPTED, reason, record)
        if record.state == "failed":
            return Standing(State.FAILED, record.error or "", record)
        reason = self.outdated_reason(task, record)
        if reason:
            return Standing(State.OUTDATED, reason, record)
        return Standing(State.FINISHED, "", record)

    def outdated_reason(self, task: Task, record: Record) -> str:
        """Why *record* is not the work *task* asks for now; empty if it is."""
        changed = changed_keys(record.settings, as_json(task.settings))
        if changed:
            return f"settings changed: {', '.join(changed)}"
        for needed in task.needs:
            standing = self(needed)
            if not standing.finished:
                return f"{needed} is {standing.state.value}"
            assert standing.record is not None
            if record.inputs.get(str(needed)) != standing.record.version:
                return f"{needed} has changed"
        if record.state == "finished":
            for name in record.outputs:
                path = record.output(task.folder, name)
                if not path.exists():
                    return f"{path} is missing"
            if task.outdated_by is not None:
                return task.outdated_by(record.values)
        return ""

    def missing_needs(self, task: Task) -> list[tuple[Task, Standing]]:
        """The needed tasks that are not finished."""
        standings = [(needed, self(needed)) for needed in task.needs]
        return [(needed, st) for needed, st in standings if not st.finished]


def changed_keys(
    old: Mapping[str, Any], new: Mapping[str, Any], prefix: str = ""
) -> list[str]:
    """The dotted names of the settings that differ."""
    changed: list[str] = []
    for key in sorted(set(old) | set(new)):
        before, after = old.get(key), new.get(key)
        if before == after:
            continue
        if isinstance(before, dict) and isinstance(after, dict):
            changed += changed_keys(before, after, f"{prefix}{key}.")
        else:
            changed.append(f"{prefix}{key}")
    return changed
