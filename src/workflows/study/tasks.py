# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""What a study is made of: stages, their tasks, and what a task leaves behind."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .runner import Attempt


class TaskError(RuntimeError):
    """A task's work failed, and the message says all there is to say."""


@dataclass(frozen=True)
class Result:
    """What a task hands on to the tasks that need it."""

    #: JSON values.
    values: Mapping[str, Any] = field(default_factory=dict)
    #: Files and folders by name. The task counts as finished only while all of
    #: them exist.
    outputs: Mapping[str, Path] = field(default_factory=dict)
    #: Identifies the content. A task that ran again and got the same version
    #: leaves the work built on it finished. Default: new for every run.
    version: Optional[str] = None


@dataclass(frozen=True, eq=False)
class Task:
    """One piece of work that is finished, failed or left as a whole."""

    stage: str
    #: Unique in its stage, such as ``tft/iob``.
    name: str
    #: Holds the task's record, log and outputs. Belongs to this task alone.
    folder: Path
    #: Does the work. Raises to fail.
    work: Callable[[Attempt], Result]
    #: JSON settings the work depends on. Finished work with other settings is
    #: outdated.
    settings: Mapping[str, Any] = field(default_factory=dict)
    #: Tasks that must be finished first, and whose results the work reads.
    needs: Sequence[Task] = ()
    #: What the command line can select the task by, such as ``model``.
    labels: Mapping[str, str] = field(default_factory=dict)
    #: ``False``: work that was started is continued, never redone with other
    #: settings or inputs, because it mixes old and new. A sweep is like that.
    redo_when_outdated: bool = True
    #: Looks at the values of finished work and says why it is outdated, or
    #: nothing. For inputs from outside the study, such as a data cache.
    outdated_by: Optional[Callable[[Mapping[str, Any]], str]] = None

    def __str__(self) -> str:
        return f"{self.stage} {self.name}"


@dataclass(frozen=True)
class Stage:
    """Tasks that one command runs."""

    name: str
    #: One line for ``--help``.
    summary: str
    tasks: Sequence[Task]


@dataclass(frozen=True)
class Study:
    """A study: its stages in the order they are run."""

    name: str
    stages: Sequence[Stage]

    def stage(self, name: str) -> Stage:
        return next(stage for stage in self.stages if stage.name == name)
