# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Run the nocturnal study, one stage at a time.

    python -m experiments.nocturnal.study <stage> --config <study config>
    python -m experiments.nocturnal.study status --config <study config>

``experiments/nocturnal/README.md`` goes through the stages in order.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from experiments.nocturnal.study.config import load_study_config
from experiments.nocturnal.study.stages import STAGES, NocturnalStages
from src.workflows.study import cli
from src.workflows.study.tasks import Study


def load(path: Path) -> Study:
    return NocturnalStages(load_study_config(path)).study()


def main(argv: Optional[Sequence[str]] = None) -> int:
    return cli.main(
        argv,
        load=load,
        prog="python -m experiments.nocturnal.study",
        description="Run the nocturnal study, one stage at a time.",
        stages=STAGES,
        filters={
            "model": "only these models",
            "input_set": "only these input sets, such as glucose or iob",
            "dataset": "only these datasets",
            "anchor": "only these anchors, such as 0000 or meal",
            "analysis": "only these analyses, such as models or figures",
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())
