# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""The command line of a study: one command per stage, and ``status``."""

from __future__ import annotations

import argparse
import signal
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Optional

from .runner import run_tasks
from .state import LOG, Inspector, Standing, State
from .tasks import Stage, Study, Task

#: States ``status`` explains one by one.
_NOTEWORTHY = (State.RUNNING, State.FAILED, State.INTERRUPTED, State.OUTDATED)


def select(
    tasks: Sequence[Task], wanted: Mapping[str, Sequence[str]]
) -> Sequence[Task]:
    """The tasks whose labels match every filter in *wanted*.

    A task without a label is not limited by it: preparing the data belongs to
    every model.

    Raises:
        ValueError: When no task has the label, or none has the wanted value.
    """
    for label, values in wanted.items():
        known = {task.labels[label] for task in tasks if label in task.labels}
        if not known:
            raise ValueError(f"--{label.replace('_', '-')} does not apply here")
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"no {label} {unknown}; choose from {sorted(known)}")
    selected = [
        task
        for task in tasks
        if all(task.labels.get(k, v[0]) in v for k, v in wanted.items())
    ]
    if not selected:
        raise ValueError("no task matches all of the filters")
    return selected


def print_status(study: Study, wanted: Mapping[str, Sequence[str]]) -> None:
    """A line per stage, then every task that is not simply finished or left.

    Work that is outdated only because what it needs is outdated is counted.
    """
    inspect = Inspector()
    states = list(State)
    print(f"study {study.name}\n")
    header = "".join(state.value.rjust(13) for state in states)
    print("stage".ljust(12) + "tasks".rjust(7) + header)
    noteworthy: list[tuple[Task, Standing]] = []
    built_on_outdated = 0
    following: Optional[str] = None
    for stage in study.stages:
        applicable = {
            label: values
            for label, values in wanted.items()
            if any(label in task.labels for task in stage.tasks)
        }
        tasks = select(stage.tasks, applicable)
        standings = [(task, inspect(task)) for task in tasks]
        counts = Counter(standing.state for _, standing in standings)
        print(
            stage.name.ljust(12)
            + str(len(tasks)).rjust(7)
            + "".join(str(counts[s] or "-").rjust(13) for s in states)
        )
        for task, standing in standings:
            if standing.state is State.OUTDATED and any(
                inspect(needed).state is State.OUTDATED for needed in task.needs
            ):
                built_on_outdated += 1
            elif standing.state in _NOTEWORTHY:
                noteworthy.append((task, standing))
        if following is None and counts[State.FINISHED] < len(tasks):
            following = stage.name
    if noteworthy:
        print()
    for task, standing in noteworthy:
        reason = f" ({standing.reason})" if standing.reason else ""
        print(f"{standing.state.value}: {task}{reason}")
        if standing.state is not State.OUTDATED:
            print(f"    log: {task.folder / LOG}")
    if built_on_outdated:
        print(f"{built_on_outdated} more are outdated because they are built on these")
    print(f"\nnext stage: {following}" if following else "\nevery stage is finished")


def _dry_run(tasks: Sequence[Task]) -> None:
    inspect = Inspector()
    for task in tasks:
        standing = inspect(task)
        missing = inspect.missing_needs(task)
        if standing.finished:
            plan = "nothing to do"
        elif missing:
            needed, its = missing[0]
            plan = f"cannot start yet: {needed} is {its.state.value}"
        elif standing.state is State.RUNNING:
            plan = "running in another process"
        else:
            plan = f"would run ({standing.state.value})"
        print(f"{task}: {plan}")


def build_parser(
    prog: str, description: str, stages: Mapping[str, str], filters: Mapping[str, str]
) -> argparse.ArgumentParser:
    """One subcommand per stage, in order, and ``status``."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    commands = parser.add_subparsers(dest="command", required=True, metavar="STAGE")
    for name, summary in {**stages, "status": "show what is finished and left"}.items():
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument(
            "--config", type=Path, required=True, help="the study config"
        )
        for label, text in filters.items():
            # Every stage takes every filter; one that it has no use for is an
            # error that says so (see select).
            command.add_argument(
                f"--{label.replace('_', '-')}", nargs="+", default=None, help=text
            )
        if name == "status":
            continue
        command.add_argument(
            "--gpu",
            type=int,
            nargs="+",
            default=[0],
            help="GPU to use (default: 0; -1 is the CPU). A stage that can use "
            "several takes them all; repeat a number to run two workers on it",
        )
        command.add_argument(
            "--dry-run", action="store_true", help="only say what would run"
        )
    return parser


def _stop_on_sigterm() -> None:
    """End on SIGTERM as on Ctrl-C, stopping the programs a task started."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def main(
    argv: Optional[Sequence[str]],
    *,
    load: Callable[[Path], Study],
    prog: str,
    description: str,
    stages: Mapping[str, str],
    filters: Mapping[str, str],
) -> int:
    """Run one command of a study.

    Args:
        argv: The arguments, or ``None`` for the program's own.
        load: Builds the study from its config file.
        prog: How the command is called, for the help text.
        description: What the study is, for the help text.
        stages: The stages' names and summaries, in order.
        filters: The labels tasks can be selected by, with their help texts.

    Returns:
        0 when every selected task is finished, 1 when some are not, 2 when the
        config or the selection is wrong.
    """
    parser = build_parser(prog, description, stages, filters)
    args = parser.parse_args(argv)
    wanted = {name: getattr(args, name) for name in filters if getattr(args, name)}
    try:
        study = load(args.config)
        if args.command == "status":
            print_status(study, wanted)
            return 0
        stage: Stage = study.stage(args.command)
        tasks = select(stage.tasks, wanted)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        _dry_run(tasks)
        return 0
    _stop_on_sigterm()
    try:
        return 0 if run_tasks(tasks, args.gpu) else 1
    except KeyboardInterrupt:
        print("\nstopped; start the same command again to continue", file=sys.stderr)
        return 130
