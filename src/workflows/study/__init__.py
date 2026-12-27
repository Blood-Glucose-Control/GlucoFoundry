# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Run a study as a series of stages, each started on its own.

An experiment describes its study as tasks grouped into stages
(:mod:`~src.workflows.study.tasks`). This package does the rest for any
experiment: it records what each task did, works out what is finished, failed
or left (:mod:`~src.workflows.study.state`), runs what is left
(:mod:`~src.workflows.study.runner`) and provides the command line
(:mod:`~src.workflows.study.cli`).
"""
