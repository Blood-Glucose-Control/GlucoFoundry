# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Registration hook for the ``example`` experiment recipe.

Auto-discovered by the experiment registry (``src/experiments/registry.py``). The
core resolves this experiment by name and never imports the recipe directly, so
the ``experiments/example/`` directory can be dropped cleanly.
"""

from experiments.example.episodes import build_episodes
from experiments.example.eval import evaluate
from experiments.example.summarize import ExampleSummarizer
from src.experiments.registry import ExperimentSpec, register_experiment

register_experiment(
    ExperimentSpec(
        name="example",
        build_episodes=build_episodes,
        summarizer=ExampleSummarizer,
        evaluate=evaluate,
        description="Self-contained reproducibility smoke (synthetic CGM, "
        "carry-forward baseline vs. a trained linear model).",
    )
)
